"""Model-agnostic sliding-window inference in numpy (no torch needed; used by the ONNX serving path).

Window placement follows MONAI's dense_patch_slices: stride = int(roi * (1 - overlap)) (at least 1),
starts at 0, stride, ... with the last window clamped to the end. Overlapping outputs are averaged
with uniform weights (MONAI mode="constant").
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

PredictFn = Callable[[np.ndarray], np.ndarray]  # (B, C, *roi) float32 -> (B, K, *roi) float32


def _starts(size: int, roi: int, overlap: float) -> list[int]:
    if size <= roi:
        return [0]
    stride = max(int(roi * (1 - overlap)), 1)
    n = math.ceil((size - roi) / stride) + 1
    return sorted({min(i * stride, size - roi) for i in range(n)})


def sliding_window_predict(
    image: np.ndarray,
    predict_fn: PredictFn,
    roi: Sequence[int],
    overlap: float = 0.5,
    batch_size: int = 1,
) -> np.ndarray:
    """Run predict_fn over (C, X, Y, Z) with windows of size roi; returns averaged (K, X, Y, Z) outputs.

    Axes smaller than roi are zero-padded symmetrically (extra voxel at the end) and the output is
    cropped back, as MONAI's sliding_window_inference does.
    """
    image = np.asarray(image, dtype=np.float32)
    spatial = image.shape[1:]
    roi = [int(r) for r in roi]
    pads = [max(r - s, 0) for r, s in zip(roi, spatial)]
    pad_width = [(0, 0)] + [(p // 2, p - p // 2) for p in pads]
    padded = np.pad(image, pad_width) if any(pads) else image
    shape = padded.shape[1:]
    grids = [_starts(s, r, overlap) for s, r in zip(shape, roi)]
    windows = [(x, y, z) for x in grids[0] for y in grids[1] for z in grids[2]]
    out: np.ndarray | None = None
    count = np.zeros(shape, dtype=np.float32)
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        batch = np.stack([padded[:, x:x + roi[0], y:y + roi[1], z:z + roi[2]] for x, y, z in chunk])
        pred = np.asarray(predict_fn(batch), dtype=np.float32)
        if out is None:
            out = np.zeros((pred.shape[1], *shape), dtype=np.float32)
        for (x, y, z), p in zip(chunk, pred):
            out[:, x:x + roi[0], y:y + roi[1], z:z + roi[2]] += p
            count[x:x + roi[0], y:y + roi[1], z:z + roi[2]] += 1.0
    assert out is not None
    out /= count[None]
    crop = tuple(slice(pw[0], pw[0] + s) for pw, s in zip(pad_width[1:], spatial))
    return out[(slice(None), *crop)]


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically safe logistic function."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
