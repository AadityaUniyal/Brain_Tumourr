"""Serving-time segmentation with ONNX Runtime and numpy only. This module never imports torch."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .qc import tta_flip_qc
from .regions import regions_to_labels
from .sliding_window import sigmoid, sliding_window_predict


class OnnxSegmenter:
    """Wraps an exported SegResNet: input "image" (B, 4, X, Y, Z) -> output "logits" (B, 3, X, Y, Z)."""

    def __init__(self, model_path: str | Path, roi: Sequence[int] = (128, 128, 128), overlap: float = 0.5,
                 threshold: float = 0.5) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.roi = tuple(int(r) for r in roi)
        self.overlap = overlap
        self.threshold = threshold

    def predict_logits_batch(self, batch: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: batch.astype(np.float32)})[0]

    def predict_probs(self, image: np.ndarray) -> np.ndarray:
        """(C, X, Y, Z) z-scored image -> (3, X, Y, Z) region probabilities [ET, TC, WT]."""
        logits = sliding_window_predict(image, self.predict_logits_batch, self.roi, self.overlap)
        return sigmoid(logits)

    def segment(self, image: np.ndarray, with_qc: bool = True) -> dict:
        """Label map (1 NCR, 2 ED, 3 ET), region probabilities and (optionally) the TTA-flip QC result."""
        probs = self.predict_probs(image)
        result = {"labels": regions_to_labels(probs, self.threshold), "probs": probs}
        if with_qc:
            result["qc"] = tta_flip_qc(image, self.predict_probs, threshold=self.threshold, base_probs=probs)
        return result
