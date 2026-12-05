"""Label curation rules and the post-surgical-feature guard.

Rules (WHO CNS5-aligned, see docs/REBUILD_PLAN.md section 2):
- A missing label stays missing (empty / NaN). Nothing is ever imputed to a default class:
  the previous model set missing IDH to 0 (wildtype), which this module makes impossible.
- 1p/19q co-deletion is only meaningful for IDH-mutant tumours. For IDH-wildtype or IDH-missing
  subjects the 1p/19q target is treated as "not applicable" (missing) for training.
- A record that says IDH-wildtype *and* 1p/19q-codeleted is inconsistent with WHO CNS5 and is
  flagged; its 1p/19q value is dropped.
- Post-surgical information (grade, histology, LGG/GBM cohort, integrated diagnosis) must never be
  an input. `assert_no_forbidden_columns` rejects any table carrying such a column.
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

IDH_VALUES = ("mutant", "wildtype")
CODEL_VALUES = ("codeleted", "non-codeleted")
MGMT_VALUES = ("methylated", "unmethylated")
SEX_VALUES = ("M", "F")

# Tokens that identify information known only after surgery / pathology, or the cohort label.
FORBIDDEN_TOKENS = frozenset(
    {
        "grade", "who_grade", "histology", "histological", "histotype", "pathology", "pathologic",
        "diagnosis", "cohort", "gbm", "lgg", "is_gbm", "is_lgg", "glioblastoma", "astrocytoma",
        "oligodendroglioma", "eor", "resection",
    }
)


class ForbiddenFeatureError(ValueError):
    """Raised when post-surgical information (grade, histology, cohort label) appears where it must not."""


def _tokens(name: str) -> set[str]:
    lowered = name.lower()
    parts = set(re.split(r"[^a-z0-9]+", lowered)) - {""}
    # Also catch compound names such as "is_gbm" or "who_grade" as a whole.
    return parts | {re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")}


def forbidden_columns(columns: Iterable[str]) -> list[str]:
    """Return the column names that look like post-surgical / cohort information."""
    return [c for c in columns if _tokens(str(c)) & FORBIDDEN_TOKENS]


def assert_no_forbidden_columns(columns: Iterable[str], context: str = "table") -> None:
    """Raise ForbiddenFeatureError if any column carries grade/histology/cohort information."""
    bad = forbidden_columns(columns)
    if bad:
        raise ForbiddenFeatureError(
            f"{context} contains post-surgical or cohort columns {bad}; these may never be model inputs"
        )


def normalise_value(raw: object, vocab: Mapping[str, Iterable[str]]) -> str | float:
    """Map a raw label string onto a curated value using `vocab`; unknown/blank -> NaN (missing)."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return np.nan
    text = str(raw).strip().lower()
    if text.endswith(".0"):
        text = text[:-2]
    if text in {"", "nan", "na", "n/a", "unknown", "not available", "[not available]", "none"}:
        return np.nan
    for curated, synonyms in vocab.items():
        if text == str(curated).lower() or text in {str(s).lower() for s in synonyms}:
            return curated
    return np.nan


def curate_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Apply the WHO CNS5 consistency rules to a manifest. Returns (curated copy, warnings).

    Expects idh/codel_1p19q already normalised to the curated vocabularies (or NaN).
    """
    out = df.copy()
    warnings: list[str] = []
    for col, allowed in (("idh", IDH_VALUES), ("codel_1p19q", CODEL_VALUES), ("mgmt", MGMT_VALUES)):
        if col in out:
            bad = out[col].notna() & ~out[col].isin(allowed)
            if bad.any():
                raise ValueError(f"column {col} has values outside {allowed}: {sorted(out.loc[bad, col].unique())}")
    if {"idh", "codel_1p19q"} <= set(out.columns):
        inconsistent = (out["idh"] == "wildtype") & (out["codel_1p19q"] == "codeleted")
        if inconsistent.any():
            ids = out.loc[inconsistent, "subject_id"].tolist()
            warnings.append(f"IDH-wildtype but 1p/19q-codeleted (dropped 1p/19q): {ids}")
            out.loc[inconsistent, "codel_1p19q"] = np.nan
    return out, warnings


def idh_target(df: pd.DataFrame) -> pd.Series:
    """1.0 = IDH-mutant, 0.0 = IDH-wildtype, NaN = missing (never imputed)."""
    return df["idh"].map({"mutant": 1.0, "wildtype": 0.0}).astype(float)


def codel_target(df: pd.DataFrame) -> pd.Series:
    """1p/19q target, defined only for IDH-mutant subjects (NaN everywhere else)."""
    y = df["codel_1p19q"].map({"codeleted": 1.0, "non-codeleted": 0.0}).astype(float)
    return y.where(df["idh"] == "mutant")
