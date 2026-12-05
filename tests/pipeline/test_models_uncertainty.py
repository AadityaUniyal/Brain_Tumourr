"""Hierarchical heads, survival, conformal coverage, OOD and abstention on synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.pipeline.data.labels import idh_target
from src.pipeline.models.heads import HierarchicalWHOClassifier, cross_validate
from src.pipeline.models.survival import CoxModel
from src.pipeline.uncertainty.abstention import ASTRO, GBM, OLIGO, integrated_diagnosis
from src.pipeline.uncertainty.conformal import MondrianConformal, coverage
from src.pipeline.uncertainty.ood import MahalanobisOOD
from src.pipeline.evaluation.survival_metrics import c_index


def test_codel_head_trained_only_on_idh_mutant(table, small_cfg):
    dev = table[table["split"] == "dev"]
    clf = HierarchicalWHOClassifier("logistic", "full", small_cfg["models"]).fit(dev)
    by_id = dev.set_index("subject_id")
    trained = by_id.loc[clf.codel_train_ids_]
    assert len(trained) > 0 and (trained["idh"] == "mutant").all()
    assert trained["codel_1p19q"].notna().all()
    # Missing-IDH subjects are excluded from the IDH head, never treated as wildtype.
    missing = set(dev.loc[dev["idh"].isna(), "subject_id"])
    assert missing and not (missing & set(clf.idh_train_ids_))
    pred = clf.predict_proba(table[table["split"] == "calib"])
    assert pred["p_idh_mutant"].between(0, 1).all() and pred["p_codel_given_mutant"].between(0, 1).all()


def test_cross_validation_learns_signal_and_beats_chance(table, small_cfg):
    oof = cross_validate(table, "logistic", "full", small_cfg["models"]).merge(table[["subject_id", "idh"]])
    y = idh_target(oof)
    m = y.notna()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y[m], oof.loc[m, "p_idh_mutant"]) > 0.8  # synthetic signal is strong by design
    assert set(oof["cv_fold"]) == {0, 1, 2}


def test_hgb_and_volumetrics_baseline_fit(table, small_cfg):
    dev = table[table["split"] == "dev"]
    for kind, fs in (("hgb", "full"), ("logistic", "volumetrics"), ("logistic", "age_sex")):
        clf = HierarchicalWHOClassifier(kind, fs, small_cfg["models"]).fit(dev)
        assert clf.idh_head.columns, fs


def test_cox_full_and_baseline(table, small_cfg):
    dev = table[table["split"] == "dev"]
    for fs in ("age_sex", "full"):
        m = CoxModel(fs, penalizer=0.1, pca_components=2).fit(dev)
        risk = m.predict_risk(dev)
        assert c_index(dev["os_months"], dev["deceased"], risk) > 0.6
        s = m.predict_survival(dev.iloc[:3], [0, 12, 24])
        assert s.shape == (3, 3) and np.all(np.diff(s, axis=1) <= 1e-9)


def test_mondrian_conformal_coverage_meets_target():
    rng = np.random.default_rng(0)
    alpha, n = 0.1, 6000
    y = (rng.random(n) < 0.3).astype(int)
    logit = np.where(y == 1, 1.0, -1.0) + rng.normal(0, 1.5, n)  # overlapping classes
    p = 1 / (1 + np.exp(-logit))
    cal, test = slice(0, 2000), slice(2000, None)
    conf = MondrianConformal(alpha, ("wildtype", "mutant")).fit(p[cal], y[cal])
    cov = coverage(conf.predict_sets(p[test]), y[test], ("wildtype", "mutant"))
    tol = 0.03
    assert cov["class_wildtype"] >= 1 - alpha - tol and cov["class_mutant"] >= 1 - alpha - tol
    assert cov["overall"] >= 1 - alpha - tol
    assert 1.0 <= cov["mean_set_size"] <= 2.0


def test_ood_flags_shifted_inputs():
    rng = np.random.default_rng(1)
    cols = [f"rad__f{i}" for i in range(8)]
    train = pd.DataFrame(rng.normal(0, 1, (300, 8)), columns=cols)
    calib = pd.DataFrame(rng.normal(0, 1, (200, 8)), columns=cols)
    shifted = pd.DataFrame(rng.normal(6, 1, (20, 8)), columns=cols)
    ood = MahalanobisOOD(0.99).fit(train).calibrate(calib)
    assert ood.is_ood(shifted).mean() > 0.9
    assert ood.is_ood(pd.DataFrame(rng.normal(0, 1, (500, 8)), columns=cols)).mean() < 0.05


def test_integrated_diagnosis_and_abstention():
    assert integrated_diagnosis(0.05, ["wildtype"], None, None)["integrated_diagnosis"]["label"] == GBM
    assert integrated_diagnosis(0.9, ["mutant"], 0.9, ["codeleted"])["integrated_diagnosis"]["label"] == OLIGO
    assert integrated_diagnosis(0.9, ["mutant"], 0.1, ["non-codeleted"])["integrated_diagnosis"]["label"] == ASTRO
    out = integrated_diagnosis(0.5, ["wildtype", "mutant"], 0.5, ["codeleted", "non-codeleted"])
    assert out["integrated_diagnosis"]["abstained"] and out["integrated_diagnosis"]["label"] is None
    out = integrated_diagnosis(0.05, ["wildtype"], None, None, qc_passed=False)
    assert out["integrated_diagnosis"]["abstained"] and "segmentation quality check failed" in out["integrated_diagnosis"]["reasons"]
    out = integrated_diagnosis(0.05, ["wildtype"], None, None, is_ood=True)
    assert out["integrated_diagnosis"]["abstained"] and out["idh_mutant"]["abstained"]
    wt = integrated_diagnosis(0.05, ["wildtype"], 0.7, ["codeleted"])
    assert wt["codeletion_1p19q"]["probability"] is None and wt["codeletion_1p19q"]["not_applicable_reason"] == "IDH-wildtype"
