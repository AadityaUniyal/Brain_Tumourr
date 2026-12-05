"""Dataset manifest: one row per subject (imaging session) with file paths, demographics and labels.

Schema (CSV, UTF-8):
    subject_id, patient_id, dataset, site, t1, t1ce, t2, flair, seg,
    age, sex, idh, codel_1p19q, mgmt, os_months, deceased, split, cv_fold

Assumptions:
- `subject_id` is unique per row. `patient_id` groups rows of the same person (defaults to subject_id);
  all splitting is done on `patient_id`.
- `dataset` is the source collection *without* a cohort qualifier: "TCGA", never "TCGA-GBM"/"TCGA-LGG"
  (the LGG/GBM cohort is a post-surgical label and must not travel with the data).
- Labels use the curated vocabularies in labels.py; missing = empty.
- `split` is one of SPLITS; `cv_fold` is the internal CV fold for split == "dev", else -1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .labels import (
    CODEL_VALUES,
    IDH_VALUES,
    MGMT_VALUES,
    SEX_VALUES,
    assert_no_forbidden_columns,
)

SEQUENCES = ("t1", "t1ce", "t2", "flair")
COLUMNS = (
    "subject_id", "patient_id", "dataset", "site", *SEQUENCES, "seg",
    "age", "sex", "idh", "codel_1p19q", "mgmt", "os_months", "deceased", "split", "cv_fold",
)
REQUIRED = ("subject_id", "dataset", *SEQUENCES)
KNOWN_DATASETS = ("BraTS2021", "UCSF-PDGM", "TCGA", "SYNTHETIC")
SPLITS = ("", "unassigned", "seg_train", "seg_val", "dev", "calib", "external_test", "excluded")
TRAINING_SPLITS = ("seg_train", "seg_val", "dev", "calib")


class ManifestError(ValueError):
    """Raised for a manifest that violates the schema."""


def empty_manifest() -> pd.DataFrame:
    """A manifest with all columns and no rows."""
    return pd.DataFrame({c: pd.Series(dtype=object) for c in COLUMNS})


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Add missing optional columns, fix dtypes and column order. Does not validate."""
    out = df.copy()
    for col in COLUMNS:
        if col not in out:
            out[col] = np.nan
    if out["patient_id"].isna().any():
        out["patient_id"] = out["patient_id"].fillna(out["subject_id"])
    out["split"] = out["split"].fillna("unassigned").replace("", "unassigned")
    out["cv_fold"] = pd.to_numeric(out["cv_fold"], errors="coerce").fillna(-1).astype(int)
    for col in ("age", "os_months", "deceased"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ("idh", "codel_1p19q", "mgmt", "sex"):
        out[col] = out[col].where(out[col].notna() & (out[col].astype(str).str.strip() != ""), np.nan)
    extra = [c for c in out.columns if c not in COLUMNS]
    return out[list(COLUMNS) + extra]


def validate_manifest(df: pd.DataFrame, check_files: bool = False) -> None:
    """Raise ManifestError / ForbiddenFeatureError if the manifest is not acceptable.

    Checks: no post-surgical/cohort column anywhere; required columns present; unique subject_id;
    known dataset names; label vocabularies; split names; optional file existence.
    """
    assert_no_forbidden_columns(df.columns, context="manifest")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ManifestError(f"manifest missing required columns {missing}")
    dup = df["subject_id"][df["subject_id"].duplicated()].tolist()
    if dup:
        raise ManifestError(f"duplicate subject_id values: {dup[:10]}")
    bad_ds = sorted(set(df["dataset"].dropna()) - set(KNOWN_DATASETS))
    if bad_ds:
        raise ManifestError(
            f"unknown dataset names {bad_ds}; use one of {KNOWN_DATASETS} "
            "(cohort-qualified names such as TCGA-GBM are not allowed)"
        )
    vocab = {"idh": IDH_VALUES, "codel_1p19q": CODEL_VALUES, "mgmt": MGMT_VALUES, "sex": SEX_VALUES}
    for col, allowed in vocab.items():
        if col in df:
            vals = df[col].dropna()
            bad = sorted(set(vals.astype(str)) - set(allowed))
            if bad:
                raise ManifestError(f"column {col} has values {bad}; allowed {allowed} or empty")
    if "deceased" in df:
        vals = pd.to_numeric(df["deceased"], errors="coerce").dropna()
        if not vals.isin([0, 1]).all():
            raise ManifestError("deceased must be 0, 1 or empty")
    if "split" in df:
        bad = sorted(set(df["split"].fillna("").astype(str)) - set(SPLITS))
        if bad:
            raise ManifestError(f"unknown split values {bad}")
    if check_files:
        absent = []
        for col in (*SEQUENCES, "seg"):
            if col in df:
                for p in df[col].dropna():
                    if not Path(p).exists():
                        absent.append(p)
        if absent:
            raise ManifestError(f"{len(absent)} referenced files do not exist, e.g. {absent[:3]}")


def read_manifest(path: str | Path) -> pd.DataFrame:
    """Read and validate a manifest CSV."""
    df = pd.read_csv(path, dtype={"subject_id": str, "patient_id": str, "site": str, "sex": str})
    df = normalise(df)
    validate_manifest(df)
    return df


def write_manifest(df: pd.DataFrame, path: str | Path) -> Path:
    """Validate and write a manifest CSV; returns the path."""
    df = normalise(df)
    validate_manifest(df)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
