"""Hierarchical WHO CNS5 heads.

Head 1: P(IDH-mutant), trained on every subject with a known IDH label.
Head 2: P(1p/19q co-deleted | IDH-mutant), trained ONLY on IDH-mutant subjects with a known 1p/19q
        label (WHO CNS5 defines oligodendroglioma as IDH-mutant and 1p/19q-codeleted).

Every learned transformation (imputation, scaling, feature selection, decision threshold) lives in
an sklearn Pipeline or is computed from the training rows only, so cross-validation and the external
test never see statistics from held-out subjects.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..data.labels import codel_target, idh_target
from ..data.splits import assert_training_rows_not_external
from .feature_sets import select_inputs

MODEL_KINDS = ("logistic", "hgb")


def make_classifier(kind: str, cfg: Mapping[str, Any], n_features: int, seed: int = 42) -> Pipeline:
    """Imputer -> variance filter -> scaler -> SelectKBest (if many features) -> classifier."""
    steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("variance", VarianceThreshold(0.0)),
        ("scale", StandardScaler()),
    ]
    k = int(cfg.get("max_features_selected", 50))
    if n_features > k:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    if kind == "logistic":
        p = cfg.get("logistic", {})
        clf = LogisticRegression(C=float(p.get("C", 0.1)), max_iter=int(p.get("max_iter", 2000)),
                                 class_weight="balanced")
    elif kind == "hgb":
        p = cfg.get("hgb", {})
        clf = HistGradientBoostingClassifier(max_depth=int(p.get("max_depth", 3)),
                                             learning_rate=float(p.get("learning_rate", 0.05)),
                                             max_iter=int(p.get("max_iter", 200)),
                                             l2_regularization=float(p.get("l2_regularization", 1.0)),
                                             class_weight="balanced", random_state=seed)
    else:
        raise ValueError(f"unknown model kind {kind!r}; choose from {MODEL_KINDS}")
    steps.append(("clf", clf))
    return Pipeline(steps)


def balanced_accuracy_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising balanced accuracy on (y, p); 0.5 if undefined."""
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return 0.5
    best, best_t = -1.0, 0.5
    for t in np.unique(np.round(p, 4)):
        pred = p >= t
        tpr = pred[y == 1].mean()
        tnr = (~pred[y == 0]).mean()
        if (tpr + tnr) / 2 > best:
            best, best_t = (tpr + tnr) / 2, float(t)
    return best_t


class BinaryHead:
    """One binary classifier with a decision threshold chosen by inner CV on its training rows."""

    def __init__(self, kind: str, feature_set: str, cfg: Mapping[str, Any], seed: int = 42) -> None:
        self.kind, self.feature_set, self.cfg, self.seed = kind, feature_set, cfg, seed
        self.pipeline: Pipeline | None = None
        self.threshold = 0.5
        self.columns: list[str] = []
        self.constant_p: float | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "BinaryHead":
        y = np.asarray(y).astype(int)
        self.columns = list(X.columns)
        if len(np.unique(y)) < 2:
            self.constant_p = float(y.mean()) if len(y) else 0.5
            return self
        self.pipeline = make_classifier(self.kind, self.cfg, X.shape[1], self.seed)
        n_inner = int(min(3, np.bincount(y).min()))
        if n_inner >= 2:
            inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=self.seed)
            oof = cross_val_predict(clone(self.pipeline), X, y, cv=inner, method="predict_proba")[:, 1]
            self.threshold = balanced_accuracy_threshold(y, oof)
        self.pipeline.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.constant_p is not None:
            return np.full(len(X), self.constant_p)
        assert self.pipeline is not None, "head not fitted"
        return self.pipeline.predict_proba(X[self.columns])[:, 1]


class HierarchicalWHOClassifier:
    """IDH head + 1p/19q-given-IDH-mutant head on one feature set."""

    def __init__(self, kind: str = "logistic", feature_set: str = "full", cfg: Mapping[str, Any] | None = None,
                 seed: int = 42) -> None:
        self.kind, self.feature_set, self.cfg, self.seed = kind, feature_set, dict(cfg or {}), seed
        self.idh_head: BinaryHead | None = None
        self.codel_head: BinaryHead | None = None
        self.idh_train_ids_: list[str] = []
        self.codel_train_ids_: list[str] = []

    def fit(self, df: pd.DataFrame) -> "HierarchicalWHOClassifier":
        assert_training_rows_not_external(df)
        X = select_inputs(df, self.feature_set)
        y_idh = idh_target(df)
        known = y_idh.notna().to_numpy()
        self.idh_head = BinaryHead(self.kind, self.feature_set, self.cfg, self.seed).fit(X[known], y_idh[known])
        self.idh_train_ids_ = df.loc[known, "subject_id"].tolist()

        y_codel = codel_target(df)  # NaN unless IDH-mutant
        cmask = y_codel.notna().to_numpy()
        if not (df.loc[cmask, "idh"] == "mutant").all():
            raise AssertionError("1p/19q head would see non-IDH-mutant subjects")
        self.codel_train_ids_ = df.loc[cmask, "subject_id"].tolist()
        if cmask.sum() >= 2:
            self.codel_head = BinaryHead(self.kind, self.feature_set, self.cfg, self.seed).fit(X[cmask], y_codel[cmask])
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """Columns: p_idh_mutant, p_codel_given_mutant (NaN if the 1p/19q head could not be trained)."""
        assert self.idh_head is not None, "not fitted"
        X = select_inputs(df, self.feature_set)
        out = pd.DataFrame({"subject_id": df["subject_id"].to_numpy()})
        out["p_idh_mutant"] = self.idh_head.predict_proba(X)
        out["p_codel_given_mutant"] = self.codel_head.predict_proba(X) if self.codel_head else np.nan
        return out


def cross_validate(df: pd.DataFrame, kind: str, feature_set: str, cfg: Mapping[str, Any], seed: int = 42) -> pd.DataFrame:
    """Out-of-fold predictions over the dev split's cv_fold column (fit on the other folds only)."""
    dev = df[df["split"] == "dev"]
    folds = sorted(f for f in dev["cv_fold"].unique() if f >= 0)
    if len(folds) < 2:
        raise ValueError("need at least 2 CV folds in the dev split")
    parts = []
    for k in folds:
        train, test = dev[dev["cv_fold"] != k], dev[dev["cv_fold"] == k]
        if set(train["patient_id"]) & set(test["patient_id"]):
            raise AssertionError(f"fold {k}: patient in both training and test")
        model = HierarchicalWHOClassifier(kind, feature_set, cfg, seed).fit(train)
        pred = model.predict_proba(test)
        pred["cv_fold"] = k
        pred["thr_idh"] = model.idh_head.threshold if model.idh_head else 0.5
        pred["thr_codel"] = model.codel_head.threshold if model.codel_head else 0.5
        parts.append(pred)
    return pd.concat(parts, ignore_index=True)
