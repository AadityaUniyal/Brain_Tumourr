"""Subregion volumes (cm^3), fractions and ratios from a label map (1 NCR, 2 ED, 3 ET)."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def _safe_ratio(a: float, b: float) -> float:
    return float(a / b) if b > 0 else float("nan")


def volumetrics(seg: np.ndarray, spacing: Sequence[float]) -> dict[str, float]:
    """Return vol__* features. Ratios are NaN when the denominator volume is zero."""
    voxel_cm3 = float(np.prod(spacing)) / 1000.0
    ncr = float((seg == 1).sum()) * voxel_cm3
    ed = float((seg == 2).sum()) * voxel_cm3
    et = float((seg == 3).sum()) * voxel_cm3
    core = ncr + et
    total = core + ed
    return {
        "vol__enhancing_cm3": et,
        "vol__necrotic_cm3": ncr,
        "vol__oedema_cm3": ed,
        "vol__core_cm3": core,
        "vol__total_cm3": total,
        "vol__enhancing_fraction": _safe_ratio(et, total),
        "vol__necrotic_fraction": _safe_ratio(ncr, total),
        "vol__oedema_fraction": _safe_ratio(ed, total),
        "vol__enhancing_of_core": _safe_ratio(et, core),
        "vol__oedema_to_core_ratio": _safe_ratio(ed, core),
    }
