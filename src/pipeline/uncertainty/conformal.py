"""Class-conditional (Mondrian) split conformal prediction for binary heads.

Nonconformity score of a labelled example (x, y): s = 1 - p_y(x), where p_1 = model probability and
p_0 = 1 - p_1. For each class c separately, q_c is the ceil((n_c + 1)(1 - alpha)) / n_c empirical
quantile of the calibration scores of class c. The prediction set of a new x is
{c : 1 - p_c(x) <= q_c}. Under exchangeability within each class this gives coverage >= 1 - alpha
per class (finite-sample guarantee). Under distribution shift (external site) it may not hold:
re-measure coverage on the external set and report it.

Calibration data must be the `calib` split (never the CV/test folds being evaluated).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return np.inf  # no calibration data for this class -> always include it (conservative)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:
        return np.inf
    return float(np.quantile(scores, level, method="higher"))


@dataclass
class MondrianConformal:
    """Binary class-conditional split conformal predictor. Labels: 0 and 1."""

    alpha: float = 0.1
    class_names: tuple[str, str] = ("0", "1")
    q_: dict[int, float] = field(default_factory=dict)
    n_: dict[int, int] = field(default_factory=dict)

    def fit(self, p1: np.ndarray, y: np.ndarray) -> "MondrianConformal":
        p1, y = np.asarray(p1, float), np.asarray(y).astype(int)
        for c in (0, 1):
            pc = p1[y == c] if c == 1 else 1 - p1[y == c]
            self.q_[c] = _quantile(1 - pc, self.alpha)
            self.n_[c] = int((y == c).sum())
        return self

    def predict_sets(self, p1: np.ndarray) -> list[list[str]]:
        """Prediction set per example, as class names."""
        p1 = np.asarray(p1, float)
        sets = []
        for p in p1:
            s = []
            if p <= self.q_[0]:  # score for class 0 is 1 - p0 = p1
                s.append(self.class_names[0])
            if 1 - p <= self.q_[1]:
                s.append(self.class_names[1])
            sets.append(s)
        return sets

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "class_names": list(self.class_names),
                "q": {str(k): v for k, v in self.q_.items()}, "n": {str(k): v for k, v in self.n_.items()}}


def coverage(sets: list[list[str]], y: np.ndarray, class_names: tuple[str, str]) -> dict[str, float]:
    """Overall and per-class empirical coverage, plus mean set size."""
    y = np.asarray(y).astype(int)
    hit = np.array([class_names[t] in s for s, t in zip(sets, y)])
    out = {"overall": float(hit.mean()) if len(hit) else float("nan"),
           "mean_set_size": float(np.mean([len(s) for s in sets])) if sets else float("nan")}
    for c in (0, 1):
        out[f"class_{class_names[c]}"] = float(hit[y == c].mean()) if (y == c).any() else float("nan")
    return out
