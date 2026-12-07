"""2D slice analysis for the v2 API: ONNX Runtime + numpy only (no torch).

Everything that decides what the user sees comes from models/serving/slice_manifest.json, which carries the
validation-fitted calibration (temperature, conformal q_hat, energy OOD threshold, selective confidence threshold).
"""
from __future__ import annotations

import base64
import io
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from src.data.preprocessor import MedicalImagePreprocessor
from src.inference.tumor_quantification import compute_rano_callipers
from src.serving.gradcam import grad_cam_from_activations
from src.serving.ood import mahalanobis_score

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR = Path(os.getenv("SULCUS_SERVING_DIR", str(ROOT / "models" / "serving")))

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SUPPORTED_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".dcm", ".nii", ".nii.gz", ".mat")


class ServingBundleMissing(RuntimeError):
    pass


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def _softmax(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - np.max(x))
    return z / z.sum()


def _png_data_uri(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def to_model_input(img01: np.ndarray, preprocessing_version: int = 2) -> np.ndarray:
    """ImageNet normalisation of a [0, 1] slice, as [1, 3, H, W] float32.

    Version 2 (models trained by scripts/train_slice_gpu.py): (x - mean) / std.
    Version 1 (the v2 128 px model): the old training transform divided the [0, 1] image by 255 again,
    (x / 255 - mean) / std; kept only so archived v1 bundles still reproduce their own outputs.
    """
    x = np.repeat(img01[..., None], 3, axis=-1).astype(np.float32)
    if preprocessing_version < 2:
        x = x / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.transpose(2, 0, 1)[None]


def _dicom_geometry(file_bytes: bytes) -> Tuple[Optional[float], Optional[float]]:
    """(in-plane pixel spacing mm, slice thickness mm) from DICOM tags, if present and square."""
    try:
        import pydicom

        ds = pydicom.dcmread(io.BytesIO(file_bytes), stop_before_pixels=True)
        spacing = getattr(ds, "PixelSpacing", None)
        thickness = getattr(ds, "SliceThickness", None)
        ps = None
        if spacing is not None and len(spacing) == 2 and float(spacing[0]) > 0:
            ps = (float(spacing[0]) + float(spacing[1])) / 2.0
        return ps, (float(thickness) if thickness else None)
    except Exception:
        return None, None


class SliceService:
    def __init__(self, bundle_dir: Path = BUNDLE_DIR):
        manifest_path = bundle_dir / "slice_manifest.json"
        onnx_path = bundle_dir / "slice_model.onnx"
        if not manifest_path.exists() or not onnx_path.exists():
            raise ServingBundleMissing(
                f"Serving bundle not found in {bundle_dir}; run scripts/export_serving_bundle.py"
            )
        import onnxruntime as ort

        self.manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        cal = self.manifest["calibration"]
        self.class_names = list(self.manifest["class_names"])
        self.size = tuple(self.manifest["input_size"])
        self.preprocessing_version = int(self.manifest.get("preprocessing_version", 1))
        self.temperature = float(cal["temperature"])
        self.q_hat = float(cal["conformal"]["q_hat"])
        # Class-conditional (Mondrian) thresholds, when calibrated: class c joins the set if 1 - p_c <= q_hat[c].
        per_class = cal["conformal"].get("q_hat_per_class")
        self.q_hat_vec = (np.array([float(per_class[c]) for c in self.class_names]) if per_class
                          else np.full(len(self.class_names), self.q_hat))
        self.coverage_target = 1.0 - float(cal["conformal"]["alpha"])
        self.ood_threshold = float(cal["ood"]["mahalanobis_threshold"])
        self.confidence_threshold = float(cal["selective"]["confidence_threshold"])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("ORT_NUM_THREADS", "2"))
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.head = dict(np.load(bundle_dir / "slice_head.npz"))
        self.ood_stats = dict(np.load(bundle_dir / "slice_ood.npz"))
        self.preprocessor = MedicalImagePreprocessor(target_size=self.size)

    # ------------------------------------------------------------------ io
    def _decode(self, file_bytes: bytes, filename: str) -> np.ndarray:
        lower = filename.lower()
        if not lower.endswith(SUPPORTED_SUFFIXES):
            raise ValueError(f"Unsupported file type; expected one of {', '.join(SUPPORTED_SUFFIXES)}")
        p = self.preprocessor
        if lower.endswith(".dcm"):
            raw = p.load_dicom(file_bytes)
        elif lower.endswith((".nii", ".nii.gz")):
            raw = p.load_nifti(file_bytes)
        elif lower.endswith(".mat"):
            raw = p.load_mat(file_bytes)[0]
        else:
            raw = p.load_standard_image(file_bytes)
        if raw is None or raw.ndim != 2 or raw.size == 0 or min(raw.shape) < 16:
            raise ValueError("Decoded image is empty or too small (need a 2D slice of at least 16x16 pixels).")
        if not np.isfinite(raw).all():
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        return raw.astype(np.float32)

    # ------------------------------------------------------------------ inference
    def analyze(
        self,
        file_bytes: bytes,
        filename: str,
        pixel_spacing_mm: float = 0.8,
        slice_thickness_mm: float = 3.0,
    ) -> Dict[str, Any]:
        if not file_bytes:
            raise ValueError("Empty upload.")
        raw = self._decode(file_bytes, filename)
        native_h, native_w = raw.shape

        spacing_from_dicom = False
        if filename.lower().endswith(".dcm"):
            ps, thick = _dicom_geometry(file_bytes)
            if ps:
                pixel_spacing_mm, spacing_from_dicom = ps, True
            if thick:
                slice_thickness_mm = thick

        img01 = cv2.resize(self.preprocessor.normalize(raw), self.size, interpolation=cv2.INTER_AREA).astype(np.float32)
        return self.analyze_model_grid(
            img01, (native_w, native_h), pixel_spacing_mm, slice_thickness_mm, spacing_from_dicom
        )

    def analyze_model_grid(
        self,
        img01: np.ndarray,
        native_size: Tuple[int, int],
        pixel_spacing_mm: float = 0.8,
        slice_thickness_mm: float = 3.0,
        spacing_from_dicom: bool = False,
    ) -> Dict[str, Any]:
        """Inference on an image already normalised to [0, 1] and resized to the model grid.

        `native_size` (w, h) is the size the image had before resizing; `pixel_spacing_mm` refers to that native grid.
        The test-set explorer re-runs stored slices through here, so it skips decoding and min-max normalisation and
        reproduces the original analysis (re-uploading a 128x128 PNG would re-stretch its contrast).
        """
        img01 = np.asarray(img01, dtype=np.float32)
        if img01.shape != (self.size[1], self.size[0]):
            raise ValueError(f"Model-grid image must be {self.size[0]}x{self.size[1]}")
        native_w, native_h = int(native_size[0]), int(native_size[1])
        logits, seg_logits, emb, conv = self.session.run(None, {"mri_tensor": to_model_input(img01, self.preprocessing_version)})
        z = logits[0].astype(np.float64)

        probs = _softmax(z / self.temperature)
        top = int(np.argmax(probs))
        in_set = (1.0 - probs) <= self.q_hat_vec
        # The top class is always in the set. Per-class thresholds can otherwise leave it out (e.g. glioma needs
        # p >= 0.84 but meningioma only p >= 0.02), and the answer would contradict its own set. Adding a class
        # can only raise coverage; such a case becomes a two-class set and is not accepted.
        in_set[top] = True
        conformal_set = [self.class_names[i] for i in np.flatnonzero(in_set)]
        energy = -self.temperature * _logsumexp(z / self.temperature)  # reported only; does not gate
        ood_score = float(mahalanobis_score(emb[0], self.ood_stats)[0])
        is_ood = ood_score > self.ood_threshold

        reasons = []
        if len(conformal_set) > 1:
            reasons.append(f"conformal set has {len(conformal_set)} classes")
        if is_ood:
            reasons.append("out of distribution")
        if probs[top] < self.confidence_threshold:
            reasons.append("confidence below threshold")

        # Segmentation and measurements. The mask lives on the model grid, so convert the native spacing to it.
        mask = (1.0 / (1.0 + np.exp(-seg_logits[0, 0])) > 0.5).astype(np.uint8)
        grid_spacing_y = pixel_spacing_mm * native_h / self.size[1]
        grid_spacing_x = pixel_spacing_mm * native_w / self.size[0]
        grid_spacing = float(np.sqrt(grid_spacing_x * grid_spacing_y))
        area_mm2 = float(mask.sum()) * grid_spacing_x * grid_spacing_y
        rano_raw = compute_rano_callipers(mask, pixel_spacing_mm=grid_spacing)

        cam = grad_cam_from_activations(self.head, emb[0], conv[0], top)
        cam = np.clip(cv2.resize(cam, self.size, interpolation=cv2.INTER_LINEAR), 0.0, 1.0)

        # Single-channel images: 255 = tumour in the mask, CAM intensity 0-255. The frontend applies theme colours.
        slice_u8 = (np.clip(img01, 0, 1) * 255).astype(np.uint8)
        mask_u8 = (mask * 255).astype(np.uint8)
        cam_u8 = (cam * 255).astype(np.uint8)
        has_lesion = bool(rano_raw["major_axis_mm"] > 0 and rano_raw["major_line"])

        return {
            "prediction": {
                "label": self.class_names[top],
                "probabilities": {n: round(float(p), 4) for n, p in zip(self.class_names, probs)},
                "conformal_set": conformal_set,
                "coverage_target": self.coverage_target,
            },
            "decision": {
                "accepted": not reasons,
                "reasons": reasons,
                "ood": {
                    "method": "mahalanobis",
                    "score": round(ood_score, 2),
                    "threshold": round(self.ood_threshold, 2),
                    "is_ood": bool(is_ood),
                    "energy": round(float(energy), 4),
                },
            },
            "measurements": {
                "pixel_spacing_mm": round(float(pixel_spacing_mm), 4),
                "model_grid_spacing_mm": round(grid_spacing, 4),
                "slice_thickness_mm": round(float(slice_thickness_mm), 3),
                "spacing_from_dicom": spacing_from_dicom,
                "native_size": [int(native_w), int(native_h)],
                "area_mm2": round(area_mm2, 1),
                "volume_estimate_cm3": round(area_mm2 * float(slice_thickness_mm) / 1000.0, 3),
                "rano": {
                    "major_mm": rano_raw["major_axis_mm"],
                    "minor_mm": rano_raw["minor_axis_mm"],
                    "product_cm2": rano_raw["product_cm2"],
                    "major_line": rano_raw["major_line"],
                    "minor_line": rano_raw["minor_line"],
                } if has_lesion else None,
            },
            "images": {
                "size": list(self.size),
                "slice_png": _png_data_uri(slice_u8),
                "mask_png": _png_data_uri(mask_u8),
                "cam_png": _png_data_uri(cam_u8),
            },
            "model": {"model_id": self.manifest["model_id"], "sha256": self.manifest["checkpoint_sha256"]},
        }


_service: Optional[SliceService] = None
_lock = threading.Lock()


def get_slice_service() -> SliceService:
    global _service
    if _service is None:
        with _lock:
            if _service is None:
                _service = SliceService()
    return _service
