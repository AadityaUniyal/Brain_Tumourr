"""Result rows and the summary.json consumed by GET /api/v2/evidence (field `pipeline_3d`).

summary.json shape (schema_version "1.0"):
{
  "schema_version": "1.0",
  "generated_at": "ISO-8601",
  "status": "synthetic_smoke_test" | "internal_cv" | "external_test",
  "tasks": {
    "<task>": {                      # idh | codel_1p19q | survival
      "rows": [{"model", "feature_set", "is_baseline", "metric", "value", "ci_low", "ci_high",
                "split", "n"}],     # split: internal_cv | external_tcga
      "reliability": {"<model>/<feature_set>/<split>": {"ece", "bins": [...]}},   # classification only
      "decision_curve": {"<model>/<feature_set>/<split>": [{"threshold", ...}]}   # idh only
    }
  },
  "subgroups": [{"task", "model", "feature_set", "split", "group_by", "group", "metric", "value",
                 "ci_low", "ci_high", "n"}],
  "conformal": {"<task>": {"alpha", "split", "coverage": {...}}},
  "external_test": null | {"manifest_sha256", "run_at"},
  "notes": ["..."]
}
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..models.feature_sets import BASELINES
from .metrics import auroc, balanced_accuracy_at, bootstrap_ci, brier, decision_curve, ece, reliability
from .survival_metrics import c_index, time_dependent_auc

SCHEMA_VERSION = "1.0"
SPLITS = ("internal_cv", "external_tcga")
ROW_KEYS = ("model", "feature_set", "is_baseline", "metric", "value", "ci_low", "ci_high", "split", "n")


def _clean(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _row(model: str, feature_set: str, metric: str, ci: dict, split: str) -> dict:
    return {"model": model, "feature_set": feature_set, "is_baseline": feature_set in BASELINES,
            "metric": metric, "value": ci["value"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
            "split": split, "n": ci["n"]}


def classification_rows(model: str, feature_set: str, y: np.ndarray, p: np.ndarray, groups: Sequence,
                        split: str, threshold: float | np.ndarray = 0.5, n_boot: int = 1000, seed: int = 0) -> list[dict]:
    """AUROC, balanced accuracy, Brier and ECE, each with a patient-level bootstrap CI.

    `threshold` may be per-row (e.g. each CV fold's threshold, chosen on that fold's training rows).
    """
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    p_shift = np.clip(p - np.asarray(threshold, float) + 0.5, 0.0, 1.0)  # p >= thr  <=>  p_shift >= 0.5
    rows = [_row(model, feature_set, "auroc", bootstrap_ci(y, p, auroc, groups, n_boot, seed), split),
            _row(model, feature_set, "balanced_accuracy",
                 bootstrap_ci(y, p_shift, balanced_accuracy_at(0.5), groups, n_boot, seed), split),
            _row(model, feature_set, "brier", bootstrap_ci(y, p, brier, groups, n_boot, seed), split),
            _row(model, feature_set, "ece", bootstrap_ci(y, p, lambda a, b: ece(a, b), groups, n_boot, seed), split)]
    return rows


def survival_rows(model: str, feature_set: str, time: np.ndarray, event: np.ndarray, risk: np.ndarray,
                  groups: Sequence, split: str, horizons: Sequence[float], n_boot: int = 1000, seed: int = 0) -> list[dict]:
    """C-index and time-dependent AUC at each horizon, with patient-level bootstrap CIs."""
    te = np.column_stack([time, event])
    rows = [_row(model, feature_set, "c_index",
                 bootstrap_ci(te, risk, lambda a, r: c_index(a[:, 0], a[:, 1], r), groups, n_boot, seed), split)]
    for h in horizons:
        fn = lambda a, r, h=h: time_dependent_auc(a[:, 0], a[:, 1], r, [h])[float(h)]
        rows.append(_row(model, feature_set, f"td_auc_{int(h)}m", bootstrap_ci(te, risk, fn, groups, n_boot, seed), split))
    return rows


def age_band(age: pd.Series, edges: Sequence[float]) -> pd.Series:
    labels = [f"{int(a)}-{int(b) - 1}" if b < 150 else f">={int(a)}" for a, b in zip(edges[:-1], edges[1:])]
    return pd.cut(age, bins=list(edges), right=False, labels=labels).astype(str).replace("nan", "missing")


def subgroup_rows(task: str, model: str, feature_set: str, df: pd.DataFrame, split: str,
                  age_edges: Sequence[float], n_boot: int = 200, seed: int = 0) -> list[dict]:
    """AUROC per age band, sex and site. df columns: y, p, patient_id, age, sex, site."""
    df = df.copy()
    df["age_band"] = age_band(pd.to_numeric(df["age"], errors="coerce"), age_edges)
    rows = []
    for by in ("age_band", "sex", "site"):
        for g, sub in df.groupby(df[by].fillna("missing").astype(str)):
            ci = bootstrap_ci(sub["y"].to_numpy(), sub["p"].to_numpy(), auroc, sub["patient_id"].to_numpy(), n_boot, seed)
            rows.append({"task": task, "model": model, "feature_set": feature_set, "split": split, "group_by": by,
                         "group": g, "metric": "auroc", "value": ci["value"], "ci_low": ci["ci_low"],
                         "ci_high": ci["ci_high"], "n": ci["n"]})
    return rows


def calibration_block(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict:
    return reliability(y, p, n_bins)


def dca_block(y: np.ndarray, p: np.ndarray, start: float, stop: float, step: float) -> list[dict]:
    return decision_curve(y, p, np.round(np.arange(start, stop + 1e-9, step), 4))


def new_summary(status: str) -> dict:
    return {"schema_version": SCHEMA_VERSION, "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": status, "tasks": {}, "subgroups": [], "conformal": {}, "external_test": None, "notes": []}


def validate_summary(obj: dict) -> list[str]:
    """Return a list of problems (empty = valid). Reusable by the API before serving `pipeline_3d`."""
    errors = []
    for key in ("schema_version", "generated_at", "status", "tasks", "subgroups", "conformal", "external_test", "notes"):
        if key not in obj:
            errors.append(f"missing key {key}")
    for task, block in obj.get("tasks", {}).items():
        rows = block.get("rows")
        if not isinstance(rows, list):
            errors.append(f"tasks.{task}.rows must be a list")
            continue
        for i, r in enumerate(rows):
            missing = [k for k in ROW_KEYS if k not in r]
            if missing:
                errors.append(f"tasks.{task}.rows[{i}] missing {missing}")
            elif r["split"] not in SPLITS:
                errors.append(f"tasks.{task}.rows[{i}].split {r['split']!r} not in {SPLITS}")
    return errors


def write_summary(summary: dict, path: str | Path) -> Path:
    """Validate and write summary.json (NaN/inf become null)."""
    summary = _clean(summary)
    errors = validate_summary(summary)
    if errors:
        raise ValueError(f"invalid summary: {errors[:5]}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
    return path
