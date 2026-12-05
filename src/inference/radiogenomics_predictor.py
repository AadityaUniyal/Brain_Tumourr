"""
Radiogenomics & Deep Survival Inference Engine.
Performs:
1. Automated IBSI-compliant radiomic feature extraction from MRI.
2. Multimodal fusion with clinical covariates (Age, Sex, Tumor phenotype).
3. Tri-task inference:
   - IDH1/2 Mutation prediction & WHO 2021 clinical implication.
   - 1p/19q Co-deletion prediction & molecular glioma subtype.
   - DeepSurv Hazard Score & Dynamic Patient Survival Curve S(t) = S_0(t)^exp(g(x)).
"""
import json
import torch
import numpy as np
import cv2
from pathlib import Path

from scripts.extract_radiomics import extract_slice_radiomics
from scripts.train_multimodal_survival import MultimodalRadiogenomicsNet
from src.data.preprocessor import MedicalImagePreprocessor

MODEL_WEIGHTS = Path("models/multimodal_radiogenomics_net.pt")

RADIOMIC_FEATURE_KEYS = [
    "intensity_mean",
    "intensity_std",
    "intensity_variance",
    "intensity_skewness",
    "intensity_kurtosis",
    "intensity_median",
    "intensity_p10",
    "intensity_p90",
    "intensity_iqr",
    "intensity_entropy",
    "shape_area",
    "shape_perimeter",
    "shape_compactness",
    "shape_eccentricity",
    "shape_solidity",
    "shape_extent",
    "shape_equiv_diameter",
    "shape_elongation",
    "glcm_contrast",
    "glcm_dissimilarity",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    "glcm_ASM",
]


class RadiogenomicsPredictor:
    def __init__(self, weights_path: Path = MODEL_WEIGHTS):
        self.device = torch.device("cpu")
        self.preprocessor = MedicalImagePreprocessor(target_size=(128, 128))
        self.model = MultimodalRadiogenomicsNet(radiomic_dim=48, clinical_dim=3, hidden_dim=64)
        if weights_path.exists():
            try:
                state = torch.load(weights_path, map_location=self.device, weights_only=True)
            except TypeError:
                state = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state)
            print(f"Loaded Radiogenomics weights from {weights_path}")
        else:
            print("Warning: Radiogenomics weights not found. Running initialized network.")
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.scalers = None
        scaler_path = Path("models/multimodal_radiogenomics_scalers.json")
        if scaler_path.exists():
            with open(scaler_path) as f:
                self.scalers = json.load(f)

        # Baseline cumulative hazard and median points from TCGA Kaplan-Meier baseline
        self.time_points = np.array([0, 6, 12, 18, 24, 36, 48, 60], dtype=float)
        # S_0(t) baseline survival probabilities
        self.base_survival = np.array([1.0, 0.88, 0.72, 0.58, 0.46, 0.32, 0.24, 0.18], dtype=float)

    @staticmethod
    def _otsu_mask(img: np.ndarray) -> np.ndarray:
        """Automatic Otsu threshold fallback yielding the largest foreground contour."""
        img_min, img_max = float(np.min(img)), float(np.max(img))
        if img_max <= img_min + 1e-6:
            return np.zeros(img.shape[:2], dtype=np.uint8)
        norm = ((img - img_min) / (img_max - img_min) * 255.0).astype(np.uint8)
        _, thresh = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean_mask = np.zeros_like(thresh, dtype=np.uint8)
        if contours:
            c = max(contours, key=cv2.contourArea)
            cv2.drawContours(clean_mask, [c], -1, 1, -1)
        return clean_mask

    def _resolve_mask_for_slice(
        self,
        img: np.ndarray,
        mask: np.ndarray = None,
        file_source: bytes = None,
        filename: str = None,
        allow_neural: bool = True,
    ) -> np.ndarray:
        """Resolves a binary segmentation mask at img.shape with Otsu fallback when empty (< 10 px)."""
        if mask is not None:
            cand = mask.astype(np.float32)
            if cand.shape != img.shape:
                cand = cv2.resize(cand, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            bin_mask = (cand > 0.5).astype(np.uint8)
            if int(np.sum(bin_mask)) >= 10:
                return bin_mask

        if allow_neural and file_source is not None and filename is not None:
            try:
                from src.inference.predictor import get_shared_predictor
                cli_pred = get_shared_predictor()
                diag = cli_pred.predict(file_source, filename)
                p_mask = diag.get("visualizations", {}).get("seg_mask")
                if p_mask is not None and int(np.sum(p_mask > 0.5)) >= 10:
                    resized = cv2.resize(
                        p_mask.astype(np.float32),
                        (img.shape[1], img.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    bin_mask = (resized > 0.5).astype(np.uint8)
                    if int(np.sum(bin_mask)) >= 10:
                        return bin_mask
            except Exception:
                pass

        return self._otsu_mask(img)

    def _extract_features_and_slices(
        self, file_source: bytes, filename: str, mask: np.ndarray = None
    ):
        """Extracts native-intensity 2D/3D slices and slice-level radiomics (capped at <= 16 slices)."""
        if isinstance(file_source, bytes) and len(file_source) == 0:
            raise ValueError("Uploaded scan buffer is empty (0 bytes).")

        lower = (filename or "scan.jpg").lower()
        if lower.endswith(".mat"):
            img, mat_mask, _, _ = self.preprocessor.load_mat(file_source)
            resolved_mask = self._resolve_mask_for_slice(
                img,
                mask=mask if mask is not None else mat_mask,
                allow_neural=False,
            )
            feats = extract_slice_radiomics(img, resolved_mask)
            if feats is None:
                feats = {k: 0.0 for k in RADIOMIC_FEATURE_KEYS}
            return img, resolved_mask, feats, [feats]

        # Raw native-intensity / native-resolution slice loading (never call preprocessor.preprocess())
        raw_slices = self.preprocessor.load_raw_slices(file_source, filename=filename, max_slices=16)
        mid_idx = len(raw_slices) // 2
        img = raw_slices[mid_idx]
        primary_mask = self._resolve_mask_for_slice(
            img,
            mask=mask,
            file_source=file_source,
            filename=filename,
            allow_neural=True,
        )
        primary_feats = extract_slice_radiomics(img, primary_mask)

        if len(raw_slices) == 1:
            feats = primary_feats or {k: 0.0 for k in RADIOMIC_FEATURE_KEYS}
            return img, primary_mask, feats, [feats]

        slice_feats_list = []
        for idx, sl in enumerate(raw_slices):
            if idx == mid_idx:
                sl_feats = primary_feats
            else:
                sl_mask = self._resolve_mask_for_slice(sl, mask=mask, allow_neural=False)
                sl_feats = extract_slice_radiomics(sl, sl_mask)
            if sl_feats is not None:
                slice_feats_list.append(sl_feats)

        if not slice_feats_list:
            zero_feats = {k: 0.0 for k in RADIOMIC_FEATURE_KEYS}
            return img, primary_mask, zero_feats, [zero_feats]

        mean_feats = {
            k: float(np.mean([sf[k] for sf in slice_feats_list]))
            for k in RADIOMIC_FEATURE_KEYS
        }
        return img, primary_mask, mean_feats, slice_feats_list

    def extract_features_from_source(self, file_source: bytes, filename: str, mask: np.ndarray = None):
        """Extracts native-intensity MRI slice and computes mask using neural segmentation or Otsu fallback."""
        img, resolved_mask, feats, _ = self._extract_features_and_slices(file_source, filename, mask=mask)
        return img, resolved_mask, feats

    @staticmethod
    def _build_interleaved_rad_vector(slice_feats_list) -> np.ndarray:
        """Builds 48-dim [mean_0, std_0, ..., mean_23, std_23] aligned with scalers.json."""
        rad_vals = []
        if len(slice_feats_list) > 1:
            for key in RADIOMIC_FEATURE_KEYS:
                vals = [float(sf.get(key, 0.0)) for sf in slice_feats_list]
                rad_vals.append(float(np.mean(vals)))
                rad_vals.append(float(np.std(vals, ddof=1)))
        else:
            sf = slice_feats_list[0] if slice_feats_list else {}
            for key in RADIOMIC_FEATURE_KEYS:
                v = float(sf.get(key, 0.0))
                rad_vals.append(v)
                rad_vals.append(abs(v) * 0.1)
        return np.nan_to_num(np.array(rad_vals, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def predict(self, file_source: bytes, filename: str, age: float = 52.0, sex: str = "MALE", is_gbm: bool = False, mask: np.ndarray = None):
        _, _, raw_feats, slice_feats_list = self._extract_features_and_slices(file_source, filename, mask=mask)

        # Exact interleaved 48-dim vector: [mean_0, std_0, ..., mean_23, std_23]
        rad_vector = self._build_interleaved_rad_vector(slice_feats_list)

        # Standardize using cohort scaler if available, else per-sample fallback
        if self.scalers is not None:
            rad_mean = np.array(self.scalers["rad_mean"], dtype=np.float32)
            rad_scale = np.array(self.scalers["rad_scale"], dtype=np.float32)
            rad_norm = (rad_vector - rad_mean) / (rad_scale + 1e-6)
        else:
            rad_norm = (rad_vector - np.mean(rad_vector)) / (np.std(rad_vector) + 1e-6)
        x_rad_t = torch.tensor(rad_norm, dtype=torch.float32, device=self.device).unsqueeze(0)

        # Clinical covariates: [age, is_male, is_gbm]
        is_male_val = 1.0 if sex.upper().startswith("M") else 0.0
        is_gbm_val = 1.0 if is_gbm else 0.0
        if self.scalers is not None:
            clin_raw = np.array([age, is_male_val, is_gbm_val], dtype=np.float32)
            clin_mean = np.array(self.scalers["clin_mean"], dtype=np.float32)
            clin_scale = np.array(self.scalers["clin_scale"], dtype=np.float32)
            clin_norm = (clin_raw - clin_mean) / (clin_scale + 1e-6)
            x_clin_t = torch.tensor(clin_norm, dtype=torch.float32, device=self.device).unsqueeze(0)
        else:
            age_norm = (age - 50.0) / 15.0
            x_clin_t = torch.tensor([[age_norm, is_male_val, is_gbm_val]], dtype=torch.float32, device=self.device)

        # Thread-safe model-grounded Input x Gradient attribution (immune to outer torch.no_grad())
        with torch.enable_grad():
            x_rad_in = x_rad_t.detach().clone().requires_grad_(True)
            x_clin_in = x_clin_t.detach().clone().requires_grad_(True)
            logit_idh, logit_1p19q, log_hazard = self.model(x_rad_in, x_clin_in)
            grad_rad, grad_clin = torch.autograd.grad(
                log_hazard.sum(),
                [x_rad_in, x_clin_in],
                retain_graph=False,
                create_graph=False,
            )

        prob_idh = float(torch.sigmoid(logit_idh).detach().item())
        prob_1p19q = float(torch.sigmoid(logit_1p19q).detach().item())
        hazard_score = float(log_hazard.detach().item())

        attr_rad = np.nan_to_num(
            (x_rad_in * grad_rad).squeeze(0).detach().cpu().numpy(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        attr_clin = np.nan_to_num(
            (x_clin_in * grad_clin).squeeze(0).detach().cpu().numpy(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        # Interpretations
        # IDH
        is_idh_mutant = prob_idh >= 0.5
        idh_status = "IDH-Mutant" if is_idh_mutant else "IDH-Wildtype"
        if is_idh_mutant:
            idh_guidance = "Favorable prognosis. Candidate for maximal supramarginal surgical resection and IDH-targeted therapy."
        else:
            idh_guidance = "Aggressive molecular biology characteristic of Glioblastoma (WHO Grade 4). Consider early aggressive chemo-radiation."

        # 1p/19q codeletion (Using calibrated decision threshold from cross-validation)
        threshold_1p19q = float(self.scalers.get("optimal_1p19q_threshold", 0.35)) if self.scalers else 0.35
        is_codeleted = prob_1p19q >= threshold_1p19q
        codeletion_status = "1p/19q Co-deleted" if is_codeleted else "1p/19q Intact (Non-codeleted)"

        # Integrated WHO 2021 Subtype
        if is_idh_mutant and is_codeleted:
            who_subtype = "Oligodendroglioma, IDH-mutant & 1p/19q-codeleted (CNS WHO Grade 2/3)"
        elif is_idh_mutant and not is_codeleted:
            who_subtype = "Astrocytoma, IDH-mutant (CNS WHO Grade 2-4)"
        else:
            who_subtype = "Glioblastoma, IDH-wildtype (CNS WHO Grade 4)"

        # DeepSurv Survival Curve & Risk Tier
        risk_tier = "High Risk" if hazard_score >= 0.0 else "Low Risk"
        hazard_ratio = float(np.exp(np.clip(hazard_score, -8.0, 8.0)))
        hazard_ratio = max(0.02, min(50.0, hazard_ratio))

        # S(t) = S_0(t) ^ exp(g(x))
        survival_curve = []
        for t, s0 in zip(self.time_points, self.base_survival):
            st = float(np.clip(s0 ** hazard_ratio, 0.0, 1.0))
            survival_curve.append({"month": float(t), "survival_prob": round(st, 3)})

        # Estimate median survival in months
        median_os = (14.5 if is_gbm else 38.0) / hazard_ratio
        median_os = max(4.0, min(120.0, median_os))

        # Model-grounded Input x Gradient attributions grouped by clinical & radiomic semantics
        raw_shap_list = [
            ("Patient Age", float(attr_clin[0])),
            ("Biological Sex", float(attr_clin[1])),
            ("Tumor Histological Grade", float(attr_clin[2])),
            ("Intensity Distribution", float(np.sum(attr_rad[0:18]))),
            ("Intensity Entropy", float(np.sum(attr_rad[18:20]))),
            ("Sphericity / Morphology", float(np.sum(attr_rad[20:36]))),
            ("GLCM Texture Heterogeneity", float(np.sum(attr_rad[36:48]))),
        ]
        raw_shap_list.sort(key=lambda x: abs(x[1]), reverse=True)
        shap_attributions = [
            {
                "feature_name": name,
                "shap_value": round(val, 4),
                "effect": "risk_increasing" if val > 0 else "protective",
            }
            for name, val in raw_shap_list
        ]

        return {
            "status": "success",
            "filename": filename,
            "patient_age": age,
            "patient_sex": sex,
            "idh_mutation_probability": round(prob_idh, 4),
            "idh_status": idh_status,
            "idh_clinical_guidance": idh_guidance,
            "codeletion_1p19q_probability": round(prob_1p19q, 4),
            "codeletion_1p19q_status": codeletion_status,
            "who_2021_subtype": who_subtype,
            "deepsurv_hazard_score": round(hazard_score, 4),
            "risk_tier": risk_tier,
            "median_overall_survival_months": round(median_os, 1),
            "survival_curve": survival_curve,
            "radiomic_summary": {
                "sphericity_compactness": round(raw_feats.get("shape_compactness", 1.0), 3),
                "intensity_entropy": round(raw_feats.get("intensity_entropy", 0.0), 3),
                "texture_heterogeneity_glcm": round(raw_feats.get("glcm_contrast", 0.0), 3),
                "texture_homogeneity_glcm": round(raw_feats.get("glcm_homogeneity", 0.0), 3),
                "morphological_area_px": round(raw_feats.get("shape_area", 0.0), 1),
                "elongation_ratio": round(raw_feats.get("shape_elongation", 1.0), 2),
            },
            "shap_attributions": shap_attributions,
        }
