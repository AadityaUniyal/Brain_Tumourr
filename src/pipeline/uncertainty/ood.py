"""Out-of-distribution check: Mahalanobis distance in a standardised feature space.

Fit (mean, Ledoit-Wolf shrunk covariance) on the training rows; set the threshold at a high quantile
of the distances of the calibration rows. A subject above the threshold is flagged OOD.
Assumption: the features are roughly unimodal on in-distribution data. This catches gross problems
(wrong sequence, wrong orientation, very unusual tumours); it is not a meningioma detector by itself.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class MahalanobisOOD:
    def __init__(self, quantile: float = 0.99, max_components: int = 20) -> None:
        self.quantile = quantile
        self.max_components = max_components
        self.threshold: float = np.inf

    def fit(self, X_train: pd.DataFrame) -> "MahalanobisOOD":
        self.columns = list(X_train.columns)
        n_comp = int(max(1, min(self.max_components, X_train.shape[1], len(X_train) - 1)))
        self.pre = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                             ("scale", StandardScaler()), ("pca", PCA(n_components=n_comp, random_state=0))])
        Z = self.pre.fit_transform(X_train)
        self.cov = LedoitWolf().fit(Z)
        return self

    def distance(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.pre.transform(X[self.columns])
        return np.sqrt(self.cov.mahalanobis(Z))

    def calibrate(self, X_calib: pd.DataFrame) -> "MahalanobisOOD":
        """Threshold = `quantile` of calibration distances (calibration rows, not training rows)."""
        self.threshold = float(np.quantile(self.distance(X_calib), self.quantile))
        return self

    def is_ood(self, X: pd.DataFrame) -> np.ndarray:
        return self.distance(X) > self.threshold
