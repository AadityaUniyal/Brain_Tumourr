"""ONNX export of the trained SegResNet and torch-vs-ONNX parity check."""
from __future__ import annotations

import hashlib
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .model import torch_predict_fn
from .onnx_inference import OnnxSegmenter
from .sliding_window import sliding_window_predict


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_onnx(model: torch.nn.Module, path: str | Path, roi: Sequence[int], in_channels: int = 4,
                opset: int = 17) -> Path:
    """Export with the TorchScript-based exporter (dynamo=False: no onnxscript dependency).

    Batch and spatial axes are dynamic, so the same file serves any roi divisible by the network's
    downsampling factor.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    dummy = torch.zeros(1, in_channels, *[int(r) for r in roi])
    axes = {0: "batch", 2: "x", 3: "y", 4: "z"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, dummy, str(path), dynamo=False, input_names=["image"], output_names=["logits"],
                          dynamic_axes={"image": axes, "logits": axes}, opset_version=opset)
    return path


def parity_check(model: torch.nn.Module, onnx_path: str | Path, image: np.ndarray, roi: Sequence[int],
                 overlap: float = 0.5) -> dict[str, float]:
    """Max absolute difference torch vs ONNX for one patch and for full sliding-window inference."""
    seg = OnnxSegmenter(onnx_path, roi=roi, overlap=overlap)
    tfn = torch_predict_fn(model)
    patch = np.ascontiguousarray(image[None, :, : roi[0], : roi[1], : roi[2]], dtype=np.float32)
    if patch.shape[2:] != tuple(roi):
        raise ValueError("image must be at least roi-sized for the single-patch check")
    patch_diff = float(np.abs(tfn(patch) - seg.predict_logits_batch(patch)).max())
    sw_torch = sliding_window_predict(image, tfn, roi, overlap)
    sw_onnx = sliding_window_predict(image, seg.predict_logits_batch, roi, overlap)
    return {"patch_max_abs_diff": patch_diff, "sliding_window_max_abs_diff": float(np.abs(sw_torch - sw_onnx).max())}
