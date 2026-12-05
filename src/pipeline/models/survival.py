"""Cox proportional-hazards survival model (lifelines) with in-fold preprocessing.

Design:
- Inputs come from models/feature_sets.select_inputs (same whitelist as the classifiers).
- Non-radiomics inputs: median imputation + standardisation, fit on the training rows.
- rad__* inputs (hundreds of correlated columns) are reduced with PCA fit on the training rows only.
- Penalised Cox (lifelines `penalizer`, `l1_ratio`).
Assumption: proportional hazards; check with lifelines' check_assumptions on real data.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..data.splits import assert_training_rows_not_external
from .feature_sets import select_inputs


def survival_rows(df: pd.DataFrame) -> pd.Series:
    """Rows usable for survival: positive follow-up time and a known event indicator."""
    return (pd.to_numeric(df["os_months"], errors="coerce") > 0) & pd.to_numeric(df["deceased"], errors="coerce").isin([0, 1])


class CoxModel:
    def __init__(self, feature_set: str = "age_sex", penalizer: float = 0.1, l1_ratio: float = 0.0,
                 pca_components: int = 5) -> None:
        self.feature_set, self.penalizer, self.l1_ratio, self.pca_components = feature_set, penalizer, l1_ratio, pca_components
        self.cph: CoxPHFitter | None = None
        self.base_cols: list[str] = []
        self.rad_cols: list[str] = []
        self.base_pipe: Pipeline | None = None
        self.rad_pipe: Pipeline | None = None

    def _design(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        X = select_inputs(df, self.feature_set)
        if fit:
            self.rad_cols = [c for c in X.columns if c.startswith("rad__")]
            self.base_cols = [c for c in X.columns if c not in self.rad_cols]
        parts = []
        if self.base_cols:
            if fit:
                self.base_pipe = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                                           ("scale", StandardScaler())]).fit(X[self.base_cols])
            parts.append(pd.DataFrame(self.base_pipe.transform(X[self.base_cols]), columns=self.base_cols, index=X.index))
        if self.rad_cols and self.pca_components > 0:
            if fit:
                n = int(min(self.pca_components, len(X) - 1, len(self.rad_cols)))
                self.rad_pipe = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                                          ("scale", StandardScaler()), ("pca", PCA(n_components=n, random_state=0))]).fit(X[self.rad_cols])
            Z = self.rad_pipe.transform(X[self.rad_cols])
            parts.append(pd.DataFrame(Z, columns=[f"rad_pc{i}" for i in range(Z.shape[1])], index=X.index))
        design = pd.concat(parts, axis=1)
        # Drop columns that are constant in training (lifelines cannot fit them).
        if fit:
            self.keep_ = [c for c in design.columns if design[c].std() > 1e-12]
        return design[self.keep_]

    def fit(self, df: pd.DataFrame) -> "CoxModel":
        assert_training_rows_not_external(df)
        rows = df[survival_rows(df)]
        design = self._design(rows, fit=True)
        design["T"] = rows["os_months"].astype(float).to_numpy()
        design["E"] = rows["deceased"].astype(int).to_numpy()
        self.cph = CoxPHFitter(penalizer=self.penalizer, l1_ratio=self.l1_ratio).fit(design, "T", "E")
        return self

    def predict_risk(self, df: pd.DataFrame) -> np.ndarray:
        """Log partial hazard (higher = worse prognosis)."""
        assert self.cph is not None
        return np.asarray(self.cph.predict_log_partial_hazard(self._design(df, fit=False))).ravel()

    def predict_survival(self, df: pd.DataFrame, months: Sequence[float]) -> np.ndarray:
        """Survival probabilities, shape (n_subjects, len(months))."""
        assert self.cph is not None
        sf = self.cph.predict_survival_function(self._design(df, fit=False), times=list(months))
        return sf.to_numpy().T

    def predict_median(self, df: pd.DataFrame) -> np.ndarray:
        """Median survival in months (inf when the curve does not reach 0.5 within follow-up)."""
        assert self.cph is not None
        return np.asarray(self.cph.predict_median(self._design(df, fit=False)), dtype=float).ravel()
