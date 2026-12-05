"""Segmentation quality-control score from test-time-augmentation (flip) agreement.

Score = mean pairwise Dice of the whole-tumour masks predicted on the original image and on its
flips along each spatial axis (each prediction is flipped back first). A model that is stable under
flips scores near 1; disagreement lowers the score. Assumption: disagreement correlates with error.
This must be checked on real data (correlate QC with true Dice on the validation split).

If every prediction is empty the score is defined as 0 with empty=True (no tumour found, so the
downstream stages must abstain).
"""
from __future__ import annotations

from itertools import combinations
from typing import Callable, Sequence

import numpy as np

ProbFn = Callable[[np.ndarray], np.ndarray]  # (C, X, Y, Z) -> (3, X, Y, Z) probabilities


def dice_binary(a: np.ndarray, b: np.ndarray) -> float:
    """Dice of two boolean masks; two empty masks -> 1.0."""
    a, b = a.astype(bool), b.astype(bool)
    denom = int(a.sum()) + int(b.sum())
    return 1.0 if denom == 0 else float(2.0 * np.logical_and(a, b).sum() / denom)


def tta_flip_qc(
    image: np.ndarray,
    prob_fn: ProbFn,
    axes: Sequence[int] = (0, 1, 2),
    threshold: float = 0.5,
    region_channel: int = 2,
    base_probs: np.ndarray | None = None,
) -> dict:
    """Return {"score", "pairwise", "empty", "n_predictions", "method"} for a (C, X, Y, Z) image."""
    probs = base_probs if base_probs is not None else prob_fn(image)
    preds = [probs[region_channel] >= threshold]
    for ax in axes:
        flipped = np.ascontiguousarray(np.flip(image, axis=ax + 1))
        p = prob_fn(flipped)
        preds.append(np.flip(p[region_channel], axis=ax) >= threshold)
    empty = all(not p.any() for p in preds)
    pairwise = [dice_binary(a, b) for a, b in combinations(preds, 2)]
    score = 0.0 if empty else float(np.mean(pairwise))
    return {"score": score, "pairwise": pairwise, "empty": bool(empty), "n_predictions": len(preds),
            "method": "TTA flip agreement (Dice)"}


def qc_passed(qc: dict, threshold: float) -> bool:
    """QC passes when a tumour was found and flip agreement is at least `threshold`."""
    return (not qc["empty"]) and qc["score"] >= threshold
