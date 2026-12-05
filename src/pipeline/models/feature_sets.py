"""Whitelisted model inputs. This is the single gate between a feature table and any model.

Only these inputs exist:
    age, sex_male                (allowed pre-operative demographics)
    vol__*, loc__*, rad__*       (computed from the subject's own MRI)
Everything else (labels, dataset, site, provenance, and any grade/histology/cohort column) is
unreachable: select_inputs builds X from the whitelist and then re-checks it against the
forbidden-token list from data/labels.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.labels import assert_no_forbidden_columns

DEMOGRAPHICS = ("age", "sex_male")
IMAGING_PREFIXES = ("vol__", "loc__", "rad__")

FEATURE_SETS: dict[str, dict[str, tuple[str, ...]]] = {
    "age_sex": {"exact": DEMOGRAPHICS, "prefixes": ()},
    "volumetrics": {"exact": (), "prefixes": ("vol__",)},
    "imaging": {"exact": (), "prefixes": IMAGING_PREFIXES},
    "full": {"exact": DEMOGRAPHICS, "prefixes": IMAGING_PREFIXES},
}
BASELINES = ("age_sex", "volumetrics")


def add_demographics(df: pd.DataFrame) -> pd.DataFrame:
    """Add sex_male (1.0 M, 0.0 F, NaN missing). Age is used as given (years)."""
    out = df.copy()
    if "sex" in out:
        out["sex_male"] = out["sex"].map({"M": 1.0, "F": 0.0}).astype(float)
    return out


def input_columns(columns: list[str] | pd.Index, feature_set: str) -> list[str]:
    """Columns of `columns` that belong to `feature_set`, in a stable order."""
    if feature_set not in FEATURE_SETS:
        raise KeyError(f"unknown feature set {feature_set!r}; choose from {sorted(FEATURE_SETS)}")
    spec = FEATURE_SETS[feature_set]
    cols = [c for c in spec["exact"] if c in columns]
    cols += sorted(c for c in columns if any(str(c).startswith(p) for p in spec["prefixes"]))
    missing = [c for c in spec["exact"] if c not in columns]
    if missing:
        raise KeyError(f"feature set {feature_set!r} needs columns {missing}")
    if not cols:
        raise ValueError(f"feature set {feature_set!r} matched no columns")
    return cols


def select_inputs(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """Model input matrix for `feature_set` (float). Raises if a forbidden column would be included."""
    df = add_demographics(df) if "sex_male" not in df else df
    cols = input_columns(df.columns, feature_set)
    assert_no_forbidden_columns(cols, context=f"model inputs ({feature_set})")
    return df[cols].apply(pd.to_numeric, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
