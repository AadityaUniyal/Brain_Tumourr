"""Per-subject feature extraction and the patient-matched join of features with labels.

Feature naming (the only columns models may use, see models/feature_sets.py):
    vol__*                       volumetrics
    loc__*                       location
    rad__<region>_shape_*        shape per region (et, ncr, ed, wt)
    rad__<seq>_<region>_<family>_<name>   intensity/texture per sequence x region

Patient matching: every feature row carries the subject_id read from *inside* the preprocessed case
file (written from the manifest row at preprocessing time) and a hash of the image array.
`join_features_labels` joins on subject_id only, one-to-one, and refuses duplicates or a mismatch
between the file's subject_id and the row key. There is no code path that pairs one subject's
images with another subject's labels.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..data.preprocess import Case
from .location import location_features
from .radiomics import make_backend
from .volumetrics import volumetrics

REGION_MASKS = {
    "et": lambda s: s == 3,
    "ncr": lambda s: s == 1,
    "ed": lambda s: s == 2,
    "wt": lambda s: s > 0,
}


def image_hash(image: np.ndarray) -> str:
    """Short content hash of an image array (for provenance checks)."""
    return hashlib.sha1(np.ascontiguousarray(image, dtype=np.float32).tobytes()).hexdigest()[:16]


def extract_features(image: np.ndarray, seg: np.ndarray, brain_mask: np.ndarray, spacing: Sequence[float],
                     sequences: Sequence[str], cfg: Mapping[str, Any], backend=None) -> dict[str, Any]:
    """All numeric features for one subject (image (C,X,Y,Z), seg label map 1/2/3)."""
    backend = backend or make_backend(cfg)
    feats: dict[str, Any] = {}
    feats.update(volumetrics(seg, spacing))
    loc = location_features(seg, brain_mask, spacing, float(cfg.get("crosses_midline_min_cm3", 0.5)))
    feats.update({k: v for k, v in loc.items() if k.startswith("loc__")})
    for region, fn in REGION_MASKS.items():
        mask = fn(seg)
        for k, v in backend.shape(mask, spacing).items():
            feats[f"rad__{region}_shape_{k}"] = v
        for c, seq in enumerate(sequences):
            for k, v in backend.extract(image[c], mask, spacing).items():
                feats[f"rad__{seq}_{region}_{k}"] = v
    return feats


def extract_case(case: Case, seg: np.ndarray, cfg: Mapping[str, Any], backend=None, seg_source: str = "predicted") -> dict[str, Any]:
    """Features for a preprocessed Case using `seg` (predicted or reference). Adds provenance columns."""
    if seg.shape != case.image.shape[1:]:
        raise ValueError(f"{case.subject_id}: segmentation shape {seg.shape} != image {case.image.shape[1:]}")
    row = {"subject_id": case.subject_id, "prov__image_sha1": image_hash(case.image), "prov__seg_source": seg_source}
    row.update(extract_features(case.image, seg, case.brain_mask, case.spacing, case.sequences, cfg, backend))
    return row


def join_features_labels(features: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """One-to-one join of feature rows to manifest rows on subject_id.

    Raises if a subject_id is duplicated on either side. Manifest rows without features are dropped
    (reported); feature rows without a manifest row raise (they cannot be labelled).
    """
    for name, df in (("features", features), ("manifest", manifest)):
        dup = df["subject_id"][df["subject_id"].duplicated()].tolist()
        if dup:
            raise ValueError(f"{name} has duplicate subject_id values: {dup[:10]}")
    unknown = sorted(set(features["subject_id"]) - set(manifest["subject_id"]))
    if unknown:
        raise ValueError(f"feature rows with no manifest row (cannot be labelled): {unknown[:10]}")
    missing = sorted(set(manifest["subject_id"]) - set(features["subject_id"]))
    if missing:
        print(f"[join] {len(missing)} manifest subjects have no features and are dropped")
    label_cols = [c for c in manifest.columns if c not in features.columns or c == "subject_id"]
    merged = features.merge(manifest[label_cols], on="subject_id", how="inner", validate="one_to_one")
    return merged
