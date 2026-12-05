"""Label <-> region conversion.

Internal label convention (also the case.json convention): 0 background, 1 necrotic core (NCR),
2 oedema (ED), 3 enhancing tumour (ET). The network predicts the three overlapping BraTS regions
as independent sigmoid channels, in this order:
    ET = {3},  TC (tumour core) = {1, 3},  WT (whole tumour) = {1, 2, 3}.
"""
from __future__ import annotations

import numpy as np

REGIONS = ("ET", "TC", "WT")
LABEL_NAMES = {1: "necrotic core", 2: "oedema", 3: "enhancing tumour"}


def labels_to_regions(seg: np.ndarray) -> np.ndarray:
    """(X, Y, Z) label map -> (3, X, Y, Z) float32 region masks [ET, TC, WT]."""
    seg = np.asarray(seg)
    et = seg == 3
    tc = (seg == 1) | et
    wt = seg > 0
    return np.stack([et, tc, wt]).astype(np.float32)


def regions_to_labels(regions: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """(3, X, Y, Z) region probabilities/masks -> label map, applied in nesting order WT, TC, ET."""
    r = np.asarray(regions) >= threshold
    out = np.zeros(r.shape[1:], dtype=np.uint8)
    out[r[2]] = 2
    out[r[1]] = 1
    out[r[0]] = 3
    return out
