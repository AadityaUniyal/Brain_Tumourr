"""
Unified Clinical Predictor:
Coordinates preprocessor, model inference, energy OOD gate,
conformal uncertainty, tumor volume quantification, and Grad-CAM generation.
"""
import torch
import numpy as np
import cv2

from src.data.preprocessor import MedicalImagePreprocessor
from src.data.dataset import get_medical_transforms
from src.models.dual_head_net import DualHeadBrainTumorNet
from src.inference.explainability import GradCAM
from src.inference.ood_detector import EnergyOODDetector
from src.inference.conformal import ConformalPredictor
from src.inference.selective_classifier import SelectiveClassifier
from src.inference.tumor_quantification import compute_rano_callipers, compute_eloquent_cortex_proximity

CLASS_NAMES = ["Meningioma", "Glioma", "Pituitary"]


DEFAULT_CHECKPOINT = "models/checkpoints/neurovision_dualhead_best.pt"


class ClinicalPredictor:
    def __init__(
        self,
        model=None,
        checkpoint_path=DEFAULT_CHECKPOINT,
        device=None,
        ood_threshold=-1.60,
        conformal_alpha=0.05,
    ):
        import os
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.preprocessor = MedicalImagePreprocessor(target_size=(128, 128))
        self.eval_transforms = get_medical_transforms(is_train=False)
        # v1/v2 checkpoints carry neither field: 128 px and the legacy (double-scaled) input.
        self.preprocessing_version = 1

        checkpoint_path = os.environ.get("SULCUS_CHECKPOINT", checkpoint_path)
        self.weights_loaded = False
        self.temperature = 1.0
        if model is None:
            has_ckpt = checkpoint_path is not None and os.path.exists(checkpoint_path)
            # ImageNet weights only seed training; a trained checkpoint overwrites them anyway, so skip the
            # 83 MB download (and its memory spike) whenever one is present.
            self.model = DualHeadBrainTumorNet(num_classes=len(CLASS_NAMES), pretrained=not has_ckpt)
            if not has_ckpt:
                import logging
                logging.getLogger("sulcus.predictor").warning(
                    "No trained checkpoint at %s: classification/segmentation heads are untrained.", checkpoint_path)
            else:
                # mmap + assign: tensors are mapped from the file and adopted by the model instead of being
                # read into a second in-memory copy, which halves peak RSS while loading (~85 MB saved).
                try:
                    ckpt = torch.load(checkpoint_path, map_location=self.device, mmap=True, weights_only=False)
                    assign = True
                except (TypeError, RuntimeError):  # older torch or a legacy (non-zip) checkpoint
                    ckpt = torch.load(checkpoint_path, map_location=self.device)
                    assign = False
                if isinstance(ckpt, dict) and "temperature" in ckpt:
                    try:
                        temp_val = float(ckpt["temperature"])
                        if np.isfinite(temp_val) and temp_val > 0.0:
                            self.temperature = temp_val
                    except (TypeError, ValueError):
                        pass
                if isinstance(ckpt, dict):
                    size = ckpt.get("target_size")
                    if size is not None:
                        self.preprocessor = MedicalImagePreprocessor(target_size=tuple(int(v) for v in size))
                    self.preprocessing_version = int(ckpt.get("preprocessing_version", 1))
                state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
                if assign:
                    self.model.load_state_dict(state_dict, assign=True)
                else:
                    self.model.load_state_dict(state_dict)
                del ckpt, state_dict
                self.weights_loaded = True
        else:
            self.model = model

        self.model.to(self.device).eval()
        # Inference only: frozen parameters mean Grad-CAM's backward pass computes gradients for the
        # target activations (the input requires grad) without allocating ~85 MB of parameter .grad buffers.
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.ort_session = None
        onnx_path = os.environ.get("SULCUS_ONNX_PATH", "models/onnx/sulcus_dualhead_fp32.onnx")
        if os.environ.get("USE_ONNX_RUNTIME", "0") == "1" and os.path.exists(onnx_path):
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
                self.ort_session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            except Exception:
                self.ort_session = None
        self.grad_cam = GradCAM(self.model)
        self._wrap_grad_cam_safety()
        self.ood_detector = EnergyOODDetector(energy_threshold=ood_threshold)
        self.conformal = ConformalPredictor(alpha=conformal_alpha, class_names=CLASS_NAMES)
        self.selective_classifier = SelectiveClassifier(confidence_threshold=0.80, energy_threshold=ood_threshold)

    def _wrap_grad_cam_safety(self):
        """Ensures Grad-CAM handles zero or non-finite gradients gracefully without NaNs."""
        orig_generate = self.grad_cam.generate_heatmap

        def safe_generate_heatmap(input_tensor, target_class=None):
            _, _, h, w = input_tensor.shape
            try:
                heatmap, pred_cls = orig_generate(input_tensor, target_class=target_class)
            except Exception:
                self.grad_cam.gradients = None
                self.grad_cam.activations = None
                self.model.zero_grad(set_to_none=True)
                fallback_cls = 0 if target_class is None else int(target_class)
                return np.zeros((h, w), dtype=np.float32), fallback_cls

            heatmap = np.asarray(heatmap, dtype=np.float32)
            if not np.all(np.isfinite(heatmap)):
                heatmap = np.nan_to_num(heatmap, nan=0.0, posinf=0.0, neginf=0.0)
                max_val = float(np.max(heatmap)) if heatmap.size else 0.0
                if max_val > 1e-7:
                    heatmap = heatmap / max_val
                else:
                    heatmap = np.zeros_like(heatmap, dtype=np.float32)
            heatmap = np.clip(heatmap, 0.0, 1.0)
            return heatmap, pred_cls

        self.grad_cam.generate_heatmap = safe_generate_heatmap

    def predict(self, file_source, filename="scan.jpg", slice_thickness_mm=3.0, pixel_spacing_mm=0.8):
        """
        Complete end-to-end diagnostic inference:
        1. Parse medical format (DICOM / NIfTI / MAT / standard)
        2. Normalize & resize
        3. Model forward pass (Segmentation + Classification)
        4. OOD safety check
        5. Calibrated probabilities & Conformal prediction set
        6. Tumor area & volume estimation
        7. Grad-CAM saliency extraction
        """
        # Preprocess & apply exact training/validation normalization transform
        preprocessed_2d = self.preprocessor.preprocess(file_source, filename=filename)
        img_hwc = np.stack([preprocessed_2d, preprocessed_2d, preprocessed_2d], axis=-1).astype(np.float32)
        if self.preprocessing_version >= 2:
            # Same input as training and ONNX serving: [0, 1] slice -> ImageNet normalisation, no extra /255.
            from src.serving.slice_service import to_model_input
            arr = to_model_input(np.clip(preprocessed_2d, 0.0, 1.0), self.preprocessing_version)
            tensor = torch.from_numpy(arr).to(self.device)
        elif self.eval_transforms is not None:
            tensor = self.eval_transforms(image=img_hwc)["image"].unsqueeze(0).to(self.device)
        else:
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            norm = ((img_hwc / 255.0) - mean) / std
            tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).to(self.device)

        # Forward pass (ONNX Runtime FP32 fast path when enabled, else PyTorch eval)
        if self.ort_session is not None:
            ort_logits, ort_seg = self.ort_session.run(None, {"mri_tensor": tensor.cpu().numpy()})
            logits = torch.from_numpy(ort_logits)
            seg_logits = torch.from_numpy(ort_seg)
        else:
            with torch.no_grad():
                outputs = self.model(tensor)
                logits = outputs["logits"]
                seg_logits = outputs["seg_mask"]

        # OOD Safety Check
        is_ood, energy_score, ood_msg = self.ood_detector.check(logits)

        # Probabilities (with checkpoint temperature scaling)
        temp = max(float(getattr(self, "temperature", 1.0)), 1e-6)
        probs = torch.softmax(logits / temp, dim=-1).squeeze().detach().cpu().numpy()
        pred_idx = int(np.argmax(probs))
        pred_label = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        # Conformal Prediction Set
        conformal_res = self.conformal.predict_set(probs)

        # Segmentation Mask & Volume estimation
        seg_mask = torch.sigmoid(seg_logits).squeeze().detach().cpu().numpy()
        binary_mask = (seg_mask > 0.5).astype(np.uint8)

        # Area & Volume Calculation
        pixel_count = int(np.sum(binary_mask))
        pixel_area_mm2 = pixel_spacing_mm * pixel_spacing_mm
        tumor_area_mm2 = pixel_count * pixel_area_mm2
        # Estimated slice volume in cm^3: Area (mm^2) * thickness (mm) / 1000
        tumor_volume_cm3 = (tumor_area_mm2 * slice_thickness_mm) / 1000.0
        # RANO Bidirectional Callipers (D_max, D_perp)
        rano_callipers = compute_rano_callipers(binary_mask, pixel_spacing_mm=pixel_spacing_mm)
        # Eloquent Cortex Proximity & Resectability Index
        eloquent_atlas = compute_eloquent_cortex_proximity(binary_mask, pixel_spacing_mm=pixel_spacing_mm)

        # Grad-CAM Heatmap
        heatmap, _ = self.grad_cam.generate_heatmap(tensor, target_class=pred_idx)
        heatmap = np.nan_to_num(np.asarray(heatmap, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        heatmap = np.clip(heatmap, 0.0, 1.0)
        cam_overlay = self.grad_cam.overlay_on_image(preprocessed_2d, heatmap, alpha=0.45)

        class_distribution = {name: float(probs[i]) for i, name in enumerate(CLASS_NAMES)}

        # Evaluate Conformal Risk-Controlled Selective Classification & Triage
        selective_res = self.selective_classifier.evaluate_decision(
            predicted_class=pred_label,
            class_probabilities=class_distribution,
            conformal_set=conformal_res["prediction_set"],
            energy_score=energy_score,
            is_ood=is_ood,
            tumor_volume_cm3=tumor_volume_cm3,
        )

        return {
            "status": "success",
            "filename": filename,
            "is_ood": is_ood,
            "ood_message": ood_msg,
            "energy_score": energy_score,
            "diagnostic": {
                "predicted_tumor_type": pred_label,
                "confidence": confidence,
                "class_probabilities": class_distribution,
                "conformal_prediction_set": conformal_res["prediction_set"],
                "is_clinically_uncertain": conformal_res["is_uncertain"],
                "coverage_guarantee": conformal_res["confidence_level"],
            },
            "quantification": {
                "tumor_pixel_count": pixel_count,
                "tumor_area_mm2": round(tumor_area_mm2, 2),
                "estimated_volume_cm3": round(tumor_volume_cm3, 3),
                "rano_callipers": rano_callipers,
                "eloquent_atlas": eloquent_atlas,
            },
            "selective_triage": selective_res,
            "visualizations": {
                "raw_slice": preprocessed_2d,
                "seg_mask": seg_mask,
                "binary_mask": binary_mask,
                "gradcam_heatmap": heatmap,
                "gradcam_overlay": cam_overlay,
            },
        }


_shared_predictor = None


def get_shared_predictor() -> "ClinicalPredictor":
    """Process-wide ClinicalPredictor. The model is ~85 MB of weights; building one per request (or one per
    endpoint) multiplies memory and latency, so the API and the radiogenomics path share this instance."""
    global _shared_predictor
    if _shared_predictor is None:
        _shared_predictor = ClinicalPredictor()
    return _shared_predictor
