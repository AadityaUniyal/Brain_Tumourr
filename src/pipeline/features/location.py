"""Location features relative to the subject's own brain mask (no atlas registration).

Assumptions:
- Arrays are in RAS+ voxel order (data/preprocess.py reorients to closest canonical), so voxel
  axis 0 increases towards the patient's Right.
- The midline is approximated by the sagittal plane through the brain-mask centroid. This is crude
  for heads that are rotated in the scanner; a registration to MNI space (stretch goal) would fix it.
- Distance to ventricles and lobe assignment are NOT implemented (need atlas registration).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def location_features(seg: np.ndarray, brain_mask: np.ndarray, spacing: Sequence[float],
                      crosses_min_cm3: float = 0.5) -> dict[str, float | str | bool | list[float]]:
    """loc__* numeric features plus display values (hemisphere, crosses_midline, centroid_mm)."""
    sp = np.asarray(spacing, dtype=float)
    tumour = seg > 0
    brain_idx = np.argwhere(brain_mask > 0)
    if brain_idx.size == 0:
        raise ValueError("empty brain mask")
    b_centroid = brain_idx.mean(0)
    half_extent = (brain_idx.max(0) - brain_idx.min(0) + 1) / 2.0
    nan_out: dict = {
        "loc__offset_x_norm": np.nan, "loc__offset_y_norm": np.nan, "loc__offset_z_norm": np.nan,
        "loc__dist_from_brain_centre_mm": np.nan, "loc__right_fraction": np.nan,
        "loc__crosses_midline": np.nan,
        "hemisphere": "none", "crosses_midline": False, "centroid_mm": None,
    }
    if not tumour.any():
        return nan_out
    t_idx = np.argwhere(tumour)
    t_centroid = t_idx.mean(0)
    offset = t_centroid - b_centroid
    voxel_cm3 = float(np.prod(sp)) / 1000.0
    right = t_idx[:, 0] > b_centroid[0]
    right_cm3 = float(right.sum()) * voxel_cm3
    left_cm3 = float((~right).sum()) * voxel_cm3
    crosses = min(left_cm3, right_cm3) >= crosses_min_cm3
    right_fraction = float(right.mean())
    hemisphere = "bilateral" if crosses and 0.25 < right_fraction < 0.75 else ("right" if right_fraction >= 0.5 else "left")
    return {
        "loc__offset_x_norm": float(offset[0] / half_extent[0]),
        "loc__offset_y_norm": float(offset[1] / half_extent[1]),
        "loc__offset_z_norm": float(offset[2] / half_extent[2]),
        "loc__dist_from_brain_centre_mm": float(np.linalg.norm(offset * sp)),
        "loc__right_fraction": right_fraction,
        "loc__crosses_midline": float(crosses),
        "hemisphere": hemisphere,
        "crosses_midline": bool(crosses),
        "centroid_mm": [float(v) for v in (offset * sp)],
    }
