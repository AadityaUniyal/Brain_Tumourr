"""Segmentation metrics: Dice and 95th-percentile Hausdorff distance (HD95) in mm."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import ndimage

from .qc import dice_binary
from .regions import REGIONS, labels_to_regions


def _surface(mask: np.ndarray) -> np.ndarray:
    eroded = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1))
    return mask & ~eroded


def hd95(pred: np.ndarray, ref: np.ndarray, spacing: Sequence[float] = (1.0, 1.0, 1.0)) -> float:
    """Symmetric HD95 between boolean masks (surface voxels). Both empty -> 0.0; one empty -> NaN."""
    pred, ref = pred.astype(bool), ref.astype(bool)
    if not pred.any() and not ref.any():
        return 0.0
    if not pred.any() or not ref.any():
        return float("nan")
    sp, sr = _surface(pred), _surface(ref)
    dt_ref = ndimage.distance_transform_edt(~sr, sampling=spacing)
    dt_pred = ndimage.distance_transform_edt(~sp, sampling=spacing)
    distances = np.concatenate([dt_ref[sp], dt_pred[sr]])
    return float(np.percentile(distances, 95))


def region_metrics(pred_labels: np.ndarray, ref_labels: np.ndarray,
                   spacing: Sequence[float] = (1.0, 1.0, 1.0)) -> dict[str, dict[str, float]]:
    """Dice and HD95 for ET, TC and WT from two label maps (1 NCR, 2 ED, 3 ET)."""
    p, r = labels_to_regions(pred_labels) > 0, labels_to_regions(ref_labels) > 0
    return {name: {"dice": dice_binary(p[i], r[i]), "hd95": hd95(p[i], r[i], spacing)}
            for i, name in enumerate(REGIONS)}
