"""Patient-level split creation and leakage assertions.

Split policy (docs/REBUILD_PLAN.md):
- segmentation dataset (BraTS 2021)  -> seg_train / seg_val (minus excluded overlap subjects)
- development dataset (UCSF-PDGM)    -> dev (with cv_fold 0..k-1) / calib
- external dataset (TCGA)            -> external_test, always, never anything else
Every split is grouped by patient_id, stratified by a label where available, and seeded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from .manifest import TRAINING_SPLITS, normalise


class LeakageError(AssertionError):
    """Raised when a split violates a leakage rule."""


def _strat_labels(df: pd.DataFrame, column: str | None) -> np.ndarray:
    if column and column in df:
        return df[column].fillna("missing").astype(str).to_numpy()
    return np.zeros(len(df), dtype=int).astype(str)


def _grouped_holdout(df: pd.DataFrame, fraction: float, seed: int, strat: str | None) -> np.ndarray:
    """Boolean mask of a patient-grouped holdout of about `fraction`, stratified when possible."""
    if fraction <= 0 or len(df) == 0:
        return np.zeros(len(df), dtype=bool)
    groups = df["patient_id"].to_numpy()
    y = _strat_labels(df, strat)
    n_splits = max(2, int(round(1.0 / fraction)))
    n_groups = len(np.unique(groups))
    if n_groups >= n_splits:
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            _, hold = next(sgkf.split(np.zeros(len(df)), y, groups))
            mask = np.zeros(len(df), dtype=bool)
            mask[hold] = True
            return mask
        except ValueError:
            pass
    gss = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    _, hold = next(gss.split(np.zeros(len(df)), groups=groups))
    mask = np.zeros(len(df), dtype=bool)
    mask[hold] = True
    return mask


def make_splits(
    manifest: pd.DataFrame,
    development_dataset: str = "UCSF-PDGM",
    external_dataset: str = "TCGA",
    segmentation_dataset: str = "BraTS2021",
    n_folds: int = 5,
    calibration_fraction: float = 0.2,
    seg_val_fraction: float = 0.1,
    stratify_on: str | None = "idh",
    seed: int = 42,
) -> pd.DataFrame:
    """Assign split and cv_fold to every row. Rows already marked "excluded" stay excluded."""
    df = normalise(manifest).reset_index(drop=True)
    excluded = df["split"] == "excluded"
    df.loc[~excluded, "split"] = "unassigned"
    df["cv_fold"] = -1

    ext = (df["dataset"] == external_dataset) & ~excluded
    df.loc[ext, "split"] = "external_test"

    seg = (df["dataset"] == segmentation_dataset) & ~excluded
    if seg.any():
        sub = df[seg]
        val = _grouped_holdout(sub, seg_val_fraction, seed, None)
        df.loc[sub.index[val], "split"] = "seg_val"
        df.loc[sub.index[~val], "split"] = "seg_train"

    dev = (df["dataset"] == development_dataset) & ~excluded
    if dev.any():
        sub = df[dev]
        cal = _grouped_holdout(sub, calibration_fraction, seed, stratify_on)
        df.loc[sub.index[cal], "split"] = "calib"
        rest = sub[~cal]
        df.loc[rest.index, "split"] = "dev"
        n_groups = rest["patient_id"].nunique()
        k = min(n_folds, n_groups)
        if k >= 2:
            y = _strat_labels(rest, stratify_on)
            sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
            for fold, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(rest)), y, rest["patient_id"])):
                df.loc[rest.index[test_idx], "cv_fold"] = fold
    assert_no_leakage(df, external_dataset=external_dataset)
    return df


def assert_no_leakage(
    df: pd.DataFrame,
    external_dataset: str = "TCGA",
    overlap_groups: dict[str, list[str]] | None = None,
) -> None:
    """Raise LeakageError if any leakage rule is broken.

    Rules:
    1. A patient_id never appears in two different splits (excluded rows ignored).
    2. Every row of the external dataset is external_test or excluded; nothing else is external_test.
    3. cv_fold >= 0 only for split == "dev", and each patient has a single fold.
    4. If overlap_groups (from overlap.audit_overlap) are given, no group has members both in a
       training split and in external_test.
    """
    active = df[df["split"] != "excluded"]
    per_patient = active.groupby("patient_id")["split"].nunique()
    multi = per_patient[per_patient > 1].index.tolist()
    if multi:
        raise LeakageError(f"patients in more than one split: {multi[:10]}")

    ext_rows = df["dataset"] == external_dataset
    bad_ext = df[ext_rows & ~df["split"].isin(["external_test", "excluded"])]
    if len(bad_ext):
        raise LeakageError(f"external subjects outside external_test: {bad_ext['subject_id'].tolist()[:10]}")
    bad_other = df[~ext_rows & (df["split"] == "external_test")]
    if len(bad_other):
        raise LeakageError(f"non-external subjects marked external_test: {bad_other['subject_id'].tolist()[:10]}")

    folds = df[df["cv_fold"] >= 0]
    if (folds["split"] != "dev").any():
        raise LeakageError("cv_fold assigned outside the dev split")
    fold_per_patient = folds.groupby("patient_id")["cv_fold"].nunique()
    if (fold_per_patient > 1).any():
        raise LeakageError(f"patients in several CV folds: {fold_per_patient[fold_per_patient > 1].index[:10].tolist()}")

    if overlap_groups:
        split_of = {f"{d}:{s}": sp for d, s, sp in zip(df["dataset"], df["subject_id"], df["split"])}
        for root, nodes in overlap_groups.items():
            splits = {split_of.get(n) for n in nodes} - {None, "excluded"}
            if "external_test" in splits and splits & set(TRAINING_SPLITS):
                raise LeakageError(f"patient group {root} is in external_test and in training: {nodes}")


def assert_training_rows_not_external(train_df: pd.DataFrame, external_dataset: str = "TCGA") -> None:
    """Guard used by every trainer: refuse any row from the external set or the external split."""
    bad = train_df[(train_df["dataset"] == external_dataset) | (train_df["split"] == "external_test")]
    if len(bad):
        raise LeakageError(f"refusing to train on external-test subjects: {bad['subject_id'].tolist()[:10]}")
