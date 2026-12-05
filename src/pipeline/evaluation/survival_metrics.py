"""Survival discrimination: Harrell's C-index and cumulative/dynamic time-dependent AUC.

Time-dependent AUC(t) (Uno et al. 2007 style, IPCW): cases are subjects with an event at or before
t, weighted by 1 / G(T_i-) where G is the Kaplan-Meier estimate of the censoring survival function;
controls are subjects still at risk after t. Ties in risk count 1/2. Implemented here to avoid a
scikit-survival dependency; cross-check against sksurv.metrics.cumulative_dynamic_auc if available.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index


def c_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    """Harrell's C (higher risk should mean shorter survival)."""
    return float(concordance_index(np.asarray(time, float), -np.asarray(risk, float), np.asarray(event, int)))


def _censoring_survival(time: np.ndarray, event: np.ndarray):
    kmf = KaplanMeierFitter().fit(time, 1 - event)
    return lambda t: np.clip(kmf.survival_function_at_times(np.asarray(t) - 1e-8).to_numpy(), 1e-8, None)


def time_dependent_auc(time: np.ndarray, event: np.ndarray, risk: np.ndarray, horizons: Sequence[float]) -> dict[float, float]:
    """AUC(t) for each horizon t; NaN when there are no cases or no controls at t."""
    time, event, risk = np.asarray(time, float), np.asarray(event, int), np.asarray(risk, float)
    G = _censoring_survival(time, event)
    out = {}
    for t in horizons:
        cases = (time <= t) & (event == 1)
        controls = time > t
        if not cases.any() or not controls.any():
            out[float(t)] = float("nan")
            continue
        w = 1.0 / G(time[cases])
        rc, rk = risk[cases][:, None], risk[controls][None, :]
        conc = (rc > rk).astype(float) + 0.5 * (rc == rk)
        out[float(t)] = float((w[:, None] * conc).sum() / (w.sum() * controls.sum()))
    return out
