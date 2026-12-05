"""Bootstrap CIs, calibration, DCA, time-dependent AUC, summary.json, one-shot guard and case.json."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.pipeline.cases import build_case_json, validate_case_json, write_case
from src.pipeline.data.preprocess import preprocess_arrays
from src.pipeline.data.synthetic import make_subject
from src.pipeline.evaluation.metrics import auroc, bootstrap_ci, decision_curve, reliability
from src.pipeline.evaluation.oneshot import ExternalTestAlreadyRun, claim_external_run, frame_sha256
from src.pipeline.evaluation.report import validate_summary
from src.pipeline.evaluation.survival_metrics import time_dependent_auc
from src.pipeline.features.extract import extract_case
from src.pipeline.features.location import location_features
from src.pipeline.workflow import evaluate_external, internal_cv_summary, predict_subject
from src.pipeline.evaluation.report import write_summary


def test_bootstrap_ci_contains_point_estimate_and_groups_by_patient():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.3 + rng.random(300) * 0.7, 0, 1)
    ci = bootstrap_ci(y, p, auroc, groups=np.arange(300) // 3, n_boot=300, seed=1)
    assert ci["ci_low"] <= ci["value"] <= ci["ci_high"] and ci["ci_high"] - ci["ci_low"] < 0.3
    assert ci["n_boot_valid"] == 300


def test_reliability_and_decision_curve():
    y = np.array([0, 0, 1, 1] * 50)
    perfect = reliability(y, y.astype(float))
    assert perfect["ece"] == pytest.approx(0.0)
    rel = reliability(y, np.full(200, 0.9))
    assert rel["ece"] == pytest.approx(0.4)
    dca = decision_curve(y, y.astype(float), [0.2, 0.5])
    assert all(r["net_benefit_model"] >= r["net_benefit_treat_all"] for r in dca)
    assert dca[0]["net_benefit_model"] == pytest.approx(0.5)


def test_time_dependent_auc_perfect_and_reversed():
    t = np.array([5, 10, 15, 20, 25, 30, 35, 40.0])
    e = np.ones(8, int)
    risk = -t
    assert time_dependent_auc(t, e, risk, [18])[18.0] == pytest.approx(1.0)
    assert time_dependent_auc(t, e, -risk, [18])[18.0] == pytest.approx(0.0)


def test_internal_and_external_summary_shape(tmp_path, table, small_cfg, bundle):
    summary = internal_cv_summary(table, small_cfg)
    rows = summary["tasks"]["idh"]["rows"]
    combos = {(r["model"], r["feature_set"]) for r in rows}
    assert {("logistic", "age_sex"), ("logistic", "volumetrics"), ("logistic", "full"), ("hgb", "full")} <= combos
    assert all(r["split"] == "internal_cv" for r in rows)
    assert {r["metric"] for r in rows} == {"auroc", "balanced_accuracy", "brier", "ece"}
    assert summary["tasks"]["survival"]["rows"] and summary["tasks"]["codel_1p19q"]["rows"]
    assert {s["group_by"] for s in summary["subgroups"]} == {"age_band", "sex", "site"}
    path = write_summary(summary, tmp_path / "summary.json")
    loaded = json.loads(path.read_text())
    assert validate_summary(loaded) == []

    ext = evaluate_external(bundle, table, small_cfg, manifest_sha256="abc")
    assert all(r["split"] == "external_tcga" for r in ext["tasks"]["idh"]["rows"])
    assert "idh" in ext["conformal"] and ext["external_test"]["manifest_sha256"] == "abc"
    write_summary(ext, tmp_path / "external.json")


def test_one_shot_guard(tmp_path):
    ext = pd.DataFrame({"subject_id": ["TCGA-2", "TCGA-1"], "idh": ["mutant", "wildtype"]})
    digest = frame_sha256(ext)
    assert digest == frame_sha256(ext.iloc[::-1]) and len(digest) == 64  # row order does not matter
    assert digest != frame_sha256(ext.assign(idh=["wildtype", "wildtype"]))  # label edits change the hash
    record = tmp_path / "record.json"
    first = claim_external_run(record, digest)
    assert first["manifest_sha256"] == digest
    with pytest.raises(ExternalTestAlreadyRun):
        claim_external_run(record, digest)
    claim_external_run(record, digest, force=True)
    assert len(json.loads(record.read_text())["history"]) == 2


def test_case_json_written_and_validated(tmp_path, table, small_cfg, bundle):
    # Format test only: the synthetic image and the synthetic table row are both random stand-ins.
    images, seg = make_subject((32, 32, 32), radius=7)
    case = preprocess_arrays("TCGA-02-0003", images, np.eye(4), (1, 1, 1), seg)
    feats = extract_case(case, case.seg, small_cfg["features"])
    row = table[table["split"] == "external_test"].iloc[[0]].copy()
    out = predict_subject(bundle, row, {"score": 0.93, "empty": False, "method": "TTA flip agreement (Dice)"})
    loc = location_features(case.seg, case.brain_mask, case.spacing)
    cj = build_case_json("TCGA-02-0003", "TCGA (external test)", {"age": 50, "sex": "M"},
                         {"score": 0.93, "method": "TTA flip agreement (Dice)"}, out["qc_passed"], feats, loc,
                         out["predictions"], out["explanations"],
                         {"idh": "wildtype", "codeletion_1p19q": None, "os_months": 11.3, "deceased": True},
                         "sulcus-glioma-3d-v1", None)
    assert validate_case_json(cj) == []
    folder = write_case(tmp_path, cj, case.image, case.seg, case.affine)
    assert validate_case_json(json.loads((folder / "case.json").read_text()), folder) == []
    assert cj["volumes"][0]["url"] == "/api/v2/cases/TCGA-02-0003/files/t1.nii.gz"
    assert cj["predictions"]["survival"]["curve"][0]["month"] == 0

    bad = json.loads(json.dumps(cj))
    bad["predictions"]["idh_mutant"]["probability"] = 1.7
    bad["segmentation"]["labels"] = {"1": "x"}
    bad["case_id"] = "../etc"
    errs = validate_case_json(bad)
    assert len(errs) >= 3
    del bad["qc"]
    assert any("qc" in e for e in validate_case_json(bad))
