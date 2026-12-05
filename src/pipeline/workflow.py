"""Stage C/D orchestration used by scripts/pipeline/train_heads.py, evaluate.py and export_demo_cases.py.

Input everywhere is a *labelled feature table*: features.extract.join_features_labels(features, manifest)
(one row per subject, features + manifest columns, including split and cv_fold).

Split usage:
  dev   -> internal 5-fold CV (all reported internal numbers) and final model fitting
  calib -> conformal calibration, OOD threshold (never used for fitting the classifiers)
  external_test -> touched only by evaluate_external (one-shot, see evaluation/oneshot.py)
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .data.labels import codel_target, idh_target
from .data.splits import assert_training_rows_not_external
from .evaluation.report import (calibration_block, classification_rows, dca_block, new_summary, subgroup_rows,
                                survival_rows)
from .models.feature_sets import select_inputs
from .models.heads import HierarchicalWHOClassifier, cross_validate
from .models.survival import CoxModel, survival_rows as usable_survival
from .uncertainty.abstention import CODEL_CLASSES, IDH_CLASSES, integrated_diagnosis
from .uncertainty.conformal import MondrianConformal, coverage
from .uncertainty.ood import MahalanobisOOD

MODEL_GRID = (("logistic", "age_sex"), ("logistic", "volumetrics"), ("logistic", "full"), ("hgb", "full"))
SURVIVAL_GRID = ("age_sex", "full")
PRIMARY = ("logistic", "full")
OOD_FEATURE_SET = "imaging"
CURVE_MONTHS = list(range(0, 61, 6))


def _ev(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    return cfg.get("evaluation", {})


def internal_cv_summary(table: pd.DataFrame, cfg: Mapping[str, Any], status: str = "internal_cv") -> dict:
    """Out-of-fold metrics for every model/baseline on the dev split, with bootstrap CIs."""
    ev, mcfg, seed = _ev(cfg), cfg.get("models", {}), int(cfg.get("seed", 42))
    n_boot = int(ev.get("n_bootstrap", 1000))
    summary = new_summary(status)
    dev = table[table["split"] == "dev"]
    assert_training_rows_not_external(dev)
    meta = dev[["subject_id", "patient_id", "idh", "codel_1p19q", "age", "sex", "site"]]
    idh_t = summary["tasks"].setdefault("idh", {"rows": [], "reliability": {}, "decision_curve": {}})
    cod_t = summary["tasks"].setdefault("codel_1p19q", {"rows": [], "reliability": {}})
    for kind, fs in MODEL_GRID:
        oof = cross_validate(table, kind, fs, mcfg, seed).merge(meta, on="subject_id", validate="one_to_one")
        key = f"{kind}/{fs}/internal_cv"
        y = idh_target(oof)
        m = y.notna().to_numpy()
        if m.sum() and y[m].nunique() == 2:
            idh_t["rows"] += classification_rows(kind, fs, y[m], oof["p_idh_mutant"][m], oof["patient_id"][m],
                                                 "internal_cv", oof["thr_idh"][m].to_numpy(), n_boot, seed)
            idh_t["reliability"][key] = calibration_block(y[m], oof["p_idh_mutant"][m], int(ev.get("ece_bins", 10)))
            idh_t["decision_curve"][key] = dca_block(y[m], oof["p_idh_mutant"][m], *ev.get("dca_thresholds", [0.05, 0.95, 0.05]))
            if (kind, fs) == PRIMARY:
                sg = oof[m].assign(y=y[m].to_numpy(), p=oof["p_idh_mutant"][m].to_numpy())
                summary["subgroups"] += subgroup_rows("idh", kind, fs, sg, "internal_cv",
                                                      ev.get("age_bands", [0, 40, 60, 200]), min(n_boot, 200), seed)
        yc = codel_target(oof)
        mc = (yc.notna() & oof["p_codel_given_mutant"].notna()).to_numpy()
        if mc.sum() and yc[mc].nunique() == 2:
            cod_t["rows"] += classification_rows(kind, fs, yc[mc], oof["p_codel_given_mutant"][mc],
                                                 oof["patient_id"][mc], "internal_cv", oof["thr_codel"][mc].to_numpy(),
                                                 n_boot, seed)
            cod_t["reliability"][key] = calibration_block(yc[mc], oof["p_codel_given_mutant"][mc])
    summary["tasks"]["survival"] = {"rows": _survival_cv_rows(table, cfg, n_boot, seed)}
    summary["notes"].append("internal_cv rows are out-of-fold predictions on the development split; "
                            "all preprocessing, feature selection and thresholds were fit inside training folds")
    return summary


def _survival_cv_rows(table: pd.DataFrame, cfg: Mapping[str, Any], n_boot: int, seed: int) -> list[dict]:
    """Out-of-fold Cox risks pooled across folds (risk scales differ slightly between folds; noted)."""
    scfg, ev = cfg.get("models", {}).get("survival", {}), _ev(cfg)
    dev = table[(table["split"] == "dev") & usable_survival(table)]
    rows: list[dict] = []
    folds = sorted(f for f in dev["cv_fold"].unique() if f >= 0)
    if len(folds) < 2 or dev["deceased"].sum() < 2:
        return rows
    for fs in SURVIVAL_GRID:
        parts = []
        for k in folds:
            tr, te = dev[dev["cv_fold"] != k], dev[dev["cv_fold"] == k]
            model = CoxModel(fs, float(scfg.get("penalizer", 0.1)), float(scfg.get("l1_ratio", 0.0)),
                             int(scfg.get("radiomics_pca_components", 5))).fit(tr)
            parts.append(te.assign(risk=model.predict_risk(te)))
        oof = pd.concat(parts)
        rows += survival_rows("cox", fs, oof["os_months"].to_numpy(float), oof["deceased"].to_numpy(int),
                              oof["risk"].to_numpy(), oof["patient_id"].to_numpy(), "internal_cv",
                              ev.get("survival_horizons_months", [12, 24, 36]), n_boot, seed)
    return rows


def fit_bundle(table: pd.DataFrame, cfg: Mapping[str, Any], n_survival_boot: int = 20) -> dict[str, Any]:
    """Fit final models on dev, calibrate conformal + OOD on calib. Returns a picklable bundle."""
    mcfg, seed = cfg.get("models", {}), int(cfg.get("seed", 42))
    alpha = float(cfg.get("uncertainty", {}).get("alpha", 0.1))
    scfg = mcfg.get("survival", {})
    dev, calib = table[table["split"] == "dev"], table[table["split"] == "calib"]
    assert_training_rows_not_external(pd.concat([dev, calib]))
    if calib.empty:
        raise ValueError("no calib split: conformal calibration needs held-out training-site subjects")
    classifiers = {f"{k}/{fs}": HierarchicalWHOClassifier(k, fs, mcfg, seed).fit(dev) for k, fs in MODEL_GRID}
    primary = classifiers["/".join(PRIMARY)]
    pc = primary.predict_proba(calib)
    y_idh = idh_target(calib).to_numpy()
    m = ~np.isnan(y_idh)
    conf_idh = MondrianConformal(alpha, IDH_CLASSES).fit(pc["p_idh_mutant"].to_numpy()[m], y_idh[m])
    y_cod = codel_target(calib).to_numpy()
    mc = ~np.isnan(y_cod) & pc["p_codel_given_mutant"].notna().to_numpy()
    conf_codel = MondrianConformal(alpha, CODEL_CLASSES).fit(pc["p_codel_given_mutant"].to_numpy()[mc], y_cod[mc]) if mc.any() else None
    ood = MahalanobisOOD(float(cfg.get("uncertainty", {}).get("ood_quantile", 0.99)))
    ood.fit(select_inputs(dev, OOD_FEATURE_SET)).calibrate(select_inputs(calib, OOD_FEATURE_SET))

    def cox(fs: str, df: pd.DataFrame) -> CoxModel:
        return CoxModel(fs, float(scfg.get("penalizer", 0.1)), float(scfg.get("l1_ratio", 0.0)),
                        int(scfg.get("radiomics_pca_components", 5))).fit(df)

    surv_dev = dev[usable_survival(dev)]
    survival = {fs: cox(fs, surv_dev) for fs in SURVIVAL_GRID} if surv_dev["deceased"].sum() >= 2 else {}
    rng = np.random.default_rng(seed)
    boot = []
    if survival:
        pats = surv_dev["patient_id"].unique()
        for _ in range(n_survival_boot):
            pick = rng.choice(pats, len(pats), replace=True)
            sample = pd.concat([surv_dev[surv_dev["patient_id"] == p] for p in pick])
            try:
                boot.append(cox("full", sample))
            except Exception:  # noqa: BLE001 - a degenerate resample is skipped, not fatal
                continue
    return {"classifiers": classifiers, "primary": "/".join(PRIMARY), "conformal_idh": conf_idh,
            "conformal_codel": conf_codel, "ood": ood, "survival": survival, "survival_boot": boot,
            "qc_threshold": float(cfg.get("segmentation", {}).get("qc_threshold", 0.8)),
            "train_subjects": dev["subject_id"].tolist(), "calib_subjects": calib["subject_id"].tolist()}


def evaluate_external(bundle: Mapping[str, Any], table: pd.DataFrame, cfg: Mapping[str, Any],
                      manifest_sha256: str | None = None) -> dict:
    """Metrics on the external_test split for every model/baseline, plus conformal coverage under shift."""
    ev, seed = _ev(cfg), int(cfg.get("seed", 42))
    n_boot = int(ev.get("n_bootstrap", 1000))
    ext = table[table["split"] == "external_test"]
    overlap = set(ext["subject_id"]) & set(bundle["train_subjects"] + bundle["calib_subjects"])
    if overlap:
        raise AssertionError(f"external subjects were used in training/calibration: {sorted(overlap)[:10]}")
    summary = new_summary("external_test")
    summary["external_test"] = {"manifest_sha256": manifest_sha256, "run_at": summary["generated_at"]}
    idh_t = summary["tasks"].setdefault("idh", {"rows": [], "reliability": {}, "decision_curve": {}})
    cod_t = summary["tasks"].setdefault("codel_1p19q", {"rows": [], "reliability": {}})
    for name, clf in bundle["classifiers"].items():
        kind, fs = name.split("/")
        pred = clf.predict_proba(ext)
        y = idh_target(ext).to_numpy()
        m = ~np.isnan(y)
        p = pred["p_idh_mutant"].to_numpy()
        key = f"{name}/external_tcga"
        if m.any() and len(np.unique(y[m])) == 2:
            idh_t["rows"] += classification_rows(kind, fs, y[m], p[m], ext["patient_id"].to_numpy()[m],
                                                 "external_tcga", clf.idh_head.threshold, n_boot, seed)
            idh_t["reliability"][key] = calibration_block(y[m], p[m])
            idh_t["decision_curve"][key] = dca_block(y[m], p[m], *ev.get("dca_thresholds", [0.05, 0.95, 0.05]))
            if name == bundle["primary"]:
                sg = ext[m].assign(y=y[m], p=p[m])
                summary["subgroups"] += subgroup_rows("idh", kind, fs, sg, "external_tcga",
                                                      ev.get("age_bands", [0, 40, 60, 200]), min(n_boot, 200), seed)
                sets = bundle["conformal_idh"].predict_sets(p[m])
                summary["conformal"]["idh"] = {"alpha": bundle["conformal_idh"].alpha, "split": "external_tcga",
                                               "coverage": coverage(sets, y[m].astype(int), IDH_CLASSES)}
        yc = codel_target(ext).to_numpy()
        pcod = pred["p_codel_given_mutant"].to_numpy(float)
        mc = ~np.isnan(yc) & ~np.isnan(pcod)
        if mc.any() and len(np.unique(yc[mc])) == 2:
            cod_t["rows"] += classification_rows(kind, fs, yc[mc], pcod[mc], ext["patient_id"].to_numpy()[mc],
                                                 "external_tcga", clf.codel_head.threshold, n_boot, seed)
    surv_rows: list[dict] = []
    ext_s = ext[usable_survival(ext)]
    for fs, model in bundle["survival"].items():
        if len(ext_s) and ext_s["deceased"].sum() >= 1:
            surv_rows += survival_rows("cox", fs, ext_s["os_months"].to_numpy(float), ext_s["deceased"].to_numpy(int),
                                       model.predict_risk(ext_s), ext_s["patient_id"].to_numpy(), "external_tcga",
                                       ev.get("survival_horizons_months", [12, 24, 36]), n_boot, seed)
    summary["tasks"]["survival"] = {"rows": surv_rows}
    summary["notes"].append("external_tcga rows: models fit on the development site only; one-shot evaluation")
    return summary


def explain_logistic(clf: HierarchicalWHOClassifier, row: pd.DataFrame, top_k: int = 5) -> list[dict]:
    """Top coefficient x standardised-value contributions of the IDH head (logistic models only)."""
    head = clf.idh_head
    if head is None or head.pipeline is None or clf.kind != "logistic":
        return []
    X = select_inputs(row, clf.feature_set)[head.columns]
    pre = head.pipeline[:-1]
    z = pre.transform(X)[0]
    names = pre.get_feature_names_out(head.columns)
    contrib = head.pipeline[-1].coef_[0] * z
    order = np.argsort(-np.abs(contrib))[:top_k]
    out = []
    for i in order:
        label = str(names[i]).split("__", 1)[-1].replace("_", " ")
        out.append({"feature": label, "direction": "toward IDH-mutant" if contrib[i] > 0 else "toward IDH-wildtype",
                    "contribution": round(float(abs(contrib[i])), 4)})
    return out


def predict_subject(bundle: Mapping[str, Any], row: pd.DataFrame, qc: Mapping[str, Any]) -> dict[str, Any]:
    """case.json `predictions` + `explanations` for one subject (row = 1-row labelled feature table)."""
    clf = bundle["classifiers"][bundle["primary"]]
    pred = clf.predict_proba(row).iloc[0]
    p_idh = float(pred["p_idh_mutant"])
    idh_set = bundle["conformal_idh"].predict_sets([p_idh])[0]
    p_cod = None if pd.isna(pred["p_codel_given_mutant"]) else float(pred["p_codel_given_mutant"])
    cod_set = bundle["conformal_codel"].predict_sets([p_cod])[0] if (bundle["conformal_codel"] and p_cod is not None) else None
    is_ood = bool(bundle["ood"].is_ood(select_inputs(row, OOD_FEATURE_SET))[0])
    qc_ok = (not qc.get("empty", False)) and float(qc["score"]) >= bundle["qc_threshold"]
    predictions = integrated_diagnosis(p_idh, idh_set, p_cod, cod_set, qc_passed=qc_ok, is_ood=is_ood)
    predictions["survival"] = survival_block(bundle, row)
    return {"predictions": predictions, "explanations": explain_logistic(clf, row), "qc_passed": qc_ok, "is_ood": is_ood}


def survival_block(bundle: Mapping[str, Any], row: pd.DataFrame) -> dict[str, Any] | None:
    """Predicted curve (full Cox), bootstrap band, age/sex baseline curve, median survival."""
    surv = bundle.get("survival") or {}
    if "full" not in surv:
        return None
    curve = surv["full"].predict_survival(row, CURVE_MONTHS)[0]
    base = surv["age_sex"].predict_survival(row, CURVE_MONTHS)[0] if "age_sex" in surv else None
    band = None
    if bundle.get("survival_boot"):
        b = np.array([m.predict_survival(row, CURVE_MONTHS)[0] for m in bundle["survival_boot"]])
        lo, hi = np.percentile(b, 2.5, axis=0), np.percentile(b, 97.5, axis=0)
        band = [{"month": mo, "low": round(float(l), 4), "high": round(float(h), 4)} for mo, l, h in zip(CURVE_MONTHS, lo, hi)]
    median = float(surv["full"].predict_median(row)[0])
    return {
        "curve": [{"month": mo, "survival": round(float(s), 4)} for mo, s in zip(CURVE_MONTHS, curve)],
        "curve_ci": band or [],
        "baseline_age_sex_curve": [] if base is None else [{"month": mo, "survival": round(float(s), 4)} for mo, s in zip(CURVE_MONTHS, base)],
        "median_months": round(median, 2) if np.isfinite(median) else None,
    }
