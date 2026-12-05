"""Leakage guards: forbidden inputs, label curation, overlap audit, split disjointness, external isolation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.pipeline.data.labels import ForbiddenFeatureError, codel_target, curate_labels, idh_target, normalise_value
from src.pipeline.data.manifest import ManifestError, normalise, validate_manifest
from src.pipeline.data.overlap import apply_exclusions, audit_overlap
from src.pipeline.data.splits import LeakageError, assert_no_leakage, assert_training_rows_not_external, make_splits
from src.pipeline.models.feature_sets import select_inputs
from src.pipeline.models.heads import HierarchicalWHOClassifier


def _manifest(n=6, dataset="UCSF-PDGM", prefix="U"):
    return normalise(pd.DataFrame({"subject_id": [f"{prefix}{i}" for i in range(n)], "dataset": dataset,
                                   "t1": "a", "t1ce": "b", "t2": "c", "flair": "d"}))


@pytest.mark.parametrize("col", ["grade", "WHO CNS Grade", "histology", "is_gbm", "cohort", "LGG_GBM", "tumor_grade"])
def test_manifest_with_post_surgical_column_is_rejected(col):
    df = _manifest()
    df[col] = 1
    with pytest.raises(ForbiddenFeatureError):
        validate_manifest(df)


def test_cohort_qualified_dataset_name_is_rejected():
    df = _manifest(dataset="TCGA-GBM")
    with pytest.raises(ManifestError):
        validate_manifest(df)


def test_forbidden_feature_cannot_reach_model_inputs(table):
    bad = table.copy()
    bad["rad__is_gbm"] = 1.0  # even with an allowed prefix
    with pytest.raises(ForbiddenFeatureError):
        select_inputs(bad, "full")
    bad2 = table.copy()
    bad2["grade"] = 4  # no allowed prefix: silently never selected, and labels are never selected
    cols = select_inputs(bad2, "full").columns
    assert "grade" not in cols and "idh" not in cols and "dataset" not in cols and "site" not in cols


def test_missing_labels_stay_missing_never_wildtype():
    vocab = {"wildtype": ["wt"], "mutant": ["mut"]}
    assert np.isnan(normalise_value("", vocab))
    assert np.isnan(normalise_value("unknown", vocab))
    assert np.isnan(normalise_value(None, vocab))
    df = pd.DataFrame({"subject_id": ["a", "b", "c"], "idh": ["mutant", np.nan, "wildtype"],
                       "codel_1p19q": ["codeleted", "codeleted", "codeleted"]})
    cur, warnings = curate_labels(df)
    y = idh_target(cur)
    assert y.isna().tolist() == [False, True, False]
    # 1p/19q only for IDH-mutant; inconsistent wildtype+codeleted dropped with a warning
    assert codel_target(cur).tolist()[0] == 1.0 and np.isnan(codel_target(cur).tolist()[1])
    assert pd.isna(cur.loc[2, "codel_1p19q"]) and warnings


def test_overlap_audit_finds_shared_subjects_and_excludes_them():
    brats = _manifest(4, "BraTS2021", "BraTS2021_0000")
    tcga = normalise(pd.DataFrame({"subject_id": ["TCGA-02-0003", "TCGA-06-0001"], "dataset": "TCGA",
                                   "t1": "a", "t1ce": "b", "t2": "c", "flair": "d"}))
    ucsf = _manifest(3, "UCSF-PDGM", "UCSF-PDGM-000")
    mapping_tcga = pd.DataFrame({"brats": ["BraTS2021_00001", "BraTS2021_00002"],
                                 "tcga": ["TCGA-02-0003-01A", "TCGA-99-9999"]})
    mapping_ucsf = pd.DataFrame({"brats": ["BraTS2021_00003"], "ucsf": ["UCSF-PDGM-0001"]})
    rep = audit_overlap({"BraTS2021": brats, "TCGA": tcga, "UCSF-PDGM": ucsf},
                        [("BraTS2021", "TCGA", mapping_tcga), ("BraTS2021", "UCSF-PDGM", mapping_ucsf)])
    assert len(rep.groups) == 2  # BraTS-1 <-> TCGA-02-0003 and BraTS-3 <-> UCSF-1
    assert rep.exclusions["subject_id"].tolist() == ["BraTS2021_00001"]
    allm = pd.concat([brats, tcga, ucsf], ignore_index=True)
    allm = apply_exclusions(allm, rep.exclusions)
    split = make_splits(allm, n_folds=2, calibration_fraction=0.34, seg_val_fraction=0.25, stratify_on=None)
    assert split.set_index("subject_id").loc["BraTS2021_00001", "split"] == "excluded"
    assert_no_leakage(split, overlap_groups=rep.groups)
    # If the excluded subject were put back into training, the group check must fire.
    leaky = split.copy()
    leaky.loc[leaky["subject_id"] == "BraTS2021_00001", "split"] = "seg_train"
    with pytest.raises(LeakageError):
        assert_no_leakage(leaky, overlap_groups=rep.groups)


def test_splits_are_patient_disjoint_and_seeded(table):
    assert_no_leakage(table)
    per_patient = table.groupby("patient_id")["split"].nunique()
    assert (per_patient == 1).all()
    dev = table[table["split"] == "dev"]
    assert set(dev["cv_fold"]) == {0, 1, 2}
    again = make_splits(table.drop(columns=["split", "cv_fold"]), n_folds=3, calibration_fraction=0.25, seed=0)
    assert again["split"].tolist() == table["split"].tolist()


def test_patient_with_two_sessions_stays_in_one_split():
    df = _manifest(40)
    df["patient_id"] = [f"P{i // 2}" for i in range(40)]  # two sessions per patient
    df["idh"] = ["mutant", "mutant", "wildtype", "wildtype"] * 10
    out = make_splits(df, n_folds=4, calibration_fraction=0.25, seed=1)
    assert (out.groupby("patient_id")["split"].nunique() == 1).all()
    assert (out[out.split == "dev"].groupby("patient_id")["cv_fold"].nunique() == 1).all()


def test_external_set_never_in_training(table, small_cfg):
    assert (table.loc[table["dataset"] == "TCGA", "split"] == "external_test").all()
    assert not (table.loc[table["dataset"] != "TCGA", "split"] == "external_test").any()
    with pytest.raises(LeakageError):
        assert_training_rows_not_external(table)
    with pytest.raises(LeakageError):
        HierarchicalWHOClassifier("logistic", "age_sex", small_cfg["models"]).fit(table)
    moved = table.copy()
    moved.loc[moved["dataset"] == "TCGA", "split"] = "dev"
    with pytest.raises(LeakageError):
        assert_no_leakage(moved)
