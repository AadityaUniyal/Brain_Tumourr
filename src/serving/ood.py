"""Feature-space out-of-distribution score (numpy only; used by calibration, evaluation and serving).

Mahalanobis distance to the nearest class mean in the model's 512-d embedding space, with one shared
covariance matrix (Lee et al., NeurIPS 2018). Fitted on training-split embeddings only; the decision threshold is
chosen on the validation split by the calibration script.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def fit_mahalanobis(embeddings: np.ndarray, labels: np.ndarray, num_classes: int, shrinkage: float = 0.1) -> Dict[str, np.ndarray]:
    """Class means and a shrunk shared precision matrix.

    Shrinkage towards a scaled identity keeps the 512x512 covariance invertible with ~2k training slices.
    """
    x = embeddings.astype(np.float64)
    means = np.stack([x[labels == c].mean(axis=0) for c in range(num_classes)])
    centred = x - means[labels]
    cov = centred.T @ centred / max(len(x) - num_classes, 1)
    target = np.eye(cov.shape[0]) * np.trace(cov) / cov.shape[0]
    cov = (1.0 - shrinkage) * cov + shrinkage * target
    precision = np.linalg.inv(cov)
    return {"means": means.astype(np.float32), "precision": precision.astype(np.float32)}


def mahalanobis_score(embeddings: np.ndarray, stats: Dict[str, np.ndarray]) -> np.ndarray:
    """Squared Mahalanobis distance to the closest class mean, shape [N]. Higher = less familiar."""
    x = np.atleast_2d(embeddings).astype(np.float64)
    means = stats["means"].astype(np.float64)
    prec = stats["precision"].astype(np.float64)
    d = x[:, None, :] - means[None, :, :]                     # [N, C, D]
    dist = np.einsum("ncd,de,nce->nc", d, prec, d)            # [N, C]
    return dist.min(axis=1)
