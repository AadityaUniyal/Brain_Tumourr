"""Classification metrics with patient-level bootstrap CIs, calibration and decision curves.

Bootstrap: resample *patients* with replacement (all rows of a sampled patient come along), compute
the metric, take the 2.5/97.5 percentiles. Resamples where the metric is undefined (e.g. one class
only for AUROC) are skipped and counted.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

MetricFn = Callable[[np.ndarray, np.ndarray], float]


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(brier_score_loss(y, p))


def balanced_accuracy_at(threshold: float) -> MetricFn:
    def fn(y: np.ndarray, p: np.ndarray) -> float:
        return float(balanced_accuracy_score(y, (p >= threshold).astype(int))) if len(np.unique(y)) == 2 else float("nan")
    return fn


def bootstrap_ci(
    y: np.ndarray, p: np.ndarray, metric: MetricFn, groups: Sequence | None = None,
    n_boot: int = 1000, seed: int = 0, level: float = 0.95,
) -> dict[str, float]:
    """Point estimate + percentile CI with patient-level resampling (groups = patient IDs)."""
    y, p = np.asarray(y), np.asarray(p, float)
    groups = np.asarray(groups if groups is not None else np.arange(len(y)))
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    point = metric(y, p)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        v = metric(y[idx], p[idx])
        if np.isfinite(v):
            vals.append(v)
    a = (1 - level) / 2
    lo, hi = (np.quantile(vals, [a, 1 - a]) if vals else (np.nan, np.nan))
    return {"value": float(point), "ci_low": float(lo), "ci_high": float(hi), "n": int(len(y)),
            "n_boot_valid": len(vals)}


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict:
    """Equal-width reliability-diagram data and expected calibration error (ECE)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    bins, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        conf, acc = float(p[m].mean()), float(y[m].mean())
        ece += m.mean() * abs(conf - acc)
        bins.append({"bin_low": float(edges[b]), "bin_high": float(edges[b + 1]), "mean_predicted": conf,
                     "observed_rate": acc, "count": int(m.sum())})
    return {"ece": float(ece), "bins": bins}


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    return reliability(y, p, n_bins)["ece"]


def decision_curve(y: np.ndarray, p: np.ndarray, thresholds: Sequence[float]) -> list[dict]:
    """Net benefit of the model vs treat-all / treat-none (Vickers & Elkin 2006).

    net benefit = TP/n - FP/n * pt / (1 - pt). "Positive" = the class the probability refers to.
    """
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    n, prev = len(y), float(np.mean(y))
    rows = []
    for pt in thresholds:
        pred = p >= pt
        tp = float((pred & (y == 1)).sum())
        fp = float((pred & (y == 0)).sum())
        w = pt / (1 - pt)
        rows.append({"threshold": float(pt), "net_benefit_model": tp / n - fp / n * w,
                     "net_benefit_treat_all": prev - (1 - prev) * w, "net_benefit_treat_none": 0.0})
    return rows
