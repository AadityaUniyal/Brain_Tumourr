"""Classical baselines for the 2D slice task: hand-made image features + scikit-learn, on the deployed model's split.

Same cached slices (data/processed/slices_256.npz), same patient-level folds and the same 474 held-out test slices
(35 patients) as the deployed DualHead model. Features come from the image only, never the tumour mask, because
the model gets no mask at inference. Hyperparameters are chosen by cross-validation on the training pool using the
split's own patient folds; the test split is read once, after that choice.

The comparison with the deployed model is paired: the same test slices, scored by both, with a patient-level
bootstrap of the difference. The deployed model's test probabilities come from reports/explorer/test_explorer.json.

Usage: python scripts/baseline_classical.py [--bootstrap 2000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.evaluation.metrics import bootstrap_ci  # noqa: E402

CACHE = ROOT / "data/processed/slices_256.npz"
SPLITS = ROOT / "data/splits/patient_stratified_5folds.csv"
EXPLORER = ROOT / "reports/explorer/test_explorer.json"
OUT = ROOT / "reports/metrics/baseline_classical.json"
CLASSES = ["Meningioma", "Glioma", "Pituitary"]  # cache labels 0, 1, 2 (split CSV label_id - 1)
SIZE = 128


def features(img01: np.ndarray) -> np.ndarray:
    """HOG (shape), LBP histogram (texture) and an intensity histogram of one [0, 1] slice."""
    small = cv2.resize(np.asarray(img01, np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    shape = hog(small, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    lbp = local_binary_pattern((small * 255).astype(np.uint8), P=8, R=1, method="uniform")
    texture = np.bincount(lbp.astype(int).ravel(), minlength=10) / lbp.size
    intensity = np.histogram(small, bins=32, range=(0, 1))[0] / small.size
    return np.concatenate([shape, texture, intensity]).astype(np.float32)


def acc(y, p):
    return float((p.argmax(1) == y).mean())


def bal_acc(y, p):
    return float(balanced_accuracy_score(y, p.argmax(1)))


def macro_f1(y, p):
    return float(f1_score(y, p.argmax(1), average="macro"))


def macro_auroc(y, p):
    if len(np.unique(y)) < len(CLASSES):
        return float("nan")  # a resample without some class: no one-vs-rest AUROC
    return float(roc_auc_score(y, p / p.sum(1, keepdims=True), multi_class="ovr", average="macro"))


METRICS = {"accuracy": acc, "balanced_accuracy": bal_acc, "macro_f1": macro_f1, "macro_auroc": macro_auroc}

MODELS = {
    "logistic_regression": (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]},
    ),
    "gradient_boosting": (
        HistGradientBoostingClassifier(random_state=0),
        {"max_leaf_nodes": [15, 31], "learning_rate": [0.05, 0.1]},
    ),
}


def deployed_test_probs(test: pd.DataFrame) -> np.ndarray:
    """The deployed model's test probabilities, in split-CSV order, checked against the test rows they claim to be."""
    ex = json.loads(EXPLORER.read_text())
    recs = sorted(ex["records"], key=lambda r: r["id"])
    alias = {pid: f"P{i + 1:02d}" for i, pid in enumerate(sorted(test["patient_id"].astype(str).unique()))}
    assert len(recs) == len(test), "explorer and test split differ in size"
    for r, (_, row) in zip(recs, test.iterrows()):
        assert r["truth"] == row["class_name"] and r["patient"] == alias[str(row["patient_id"])], "explorer order differs"
    return np.array([[r["probs"][c] for c in CLASSES] for r in recs], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    t0 = time.time()

    cache = np.load(CACHE)
    images, labels = cache["images"], cache["labels"]  # npz re-reads an array on every cache[...]: load once
    row_of = {f: i for i, f in enumerate(cache["files"])}
    df = pd.read_csv(SPLITS)
    pool, test = df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    assert set(pool.patient_id).isdisjoint(test.patient_id), "training pool and test share patients"

    def xy(part: pd.DataFrame):
        idx = [row_of[f] for f in part.file_name]
        x = np.stack([features(images[i]) for i in idx])
        y = labels[idx]
        assert (y == part.label_id.to_numpy() - 1).all(), "cache labels disagree with the split CSV"
        return x, y

    x_pool, y_pool = xy(pool)
    x_test, y_test = xy(test)
    print(f"features: {x_pool.shape[1]} per slice; pool {len(y_pool)} slices, test {len(y_test)} ({time.time() - t0:.0f} s)")

    deployed = deployed_test_probs(test)
    pid = test.patient_id.astype(str).to_numpy()
    report = {"deployed_model": {k: bootstrap_ci(y_test, deployed, f, pid, args.bootstrap) for k, f in METRICS.items()}}

    results = {}
    for name, (model, grid) in MODELS.items():
        search = GridSearchCV(model, grid, scoring="balanced_accuracy", cv=PredefinedSplit(pool.fold.to_numpy()), n_jobs=-1)
        search.fit(x_pool, y_pool)  # refit=True: the chosen config is refitted on the whole pool
        probs = search.predict_proba(x_test)
        both = np.hstack([probs, deployed])
        results[name] = {
            "cv_balanced_accuracy": {str(p): round(float(s), 4) for p, s in
                                     zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])},
            "chosen": search.best_params_,
            "test": {k: bootstrap_ci(y_test, probs, f, pid, args.bootstrap) for k, f in METRICS.items()},
            # Paired: baseline minus deployed model on the same slices, resampling patients.
            "minus_deployed": {k: bootstrap_ci(y_test, both, lambda y, p, f=f: f(y, p[:, :3]) - f(y, p[:, 3:]), pid,
                                               args.bootstrap) for k, f in METRICS.items()},
        }
        print(f"{name}: chosen {search.best_params_}; test accuracy {results[name]['test']['accuracy']['value']:.4f}")

    OUT.write_text(json.dumps({
        "description": "Classical baselines on the deployed model's patient-level split; test read once. "
                       "Features from the image only (no mask). CIs: patient-level bootstrap, 95% percentile.",
        "features": f"{SIZE}x{SIZE} INTER_AREA; HOG 9 orientations, 16 px cells, 2x2 blocks; uniform LBP (P=8, R=1) "
                    "histogram; 32-bin intensity histogram",
        "selection": "GridSearchCV on the training pool, the split's 5 patient folds, scoring balanced accuracy",
        "test_set": {"slices": int(len(y_test)), "patients": int(len(np.unique(pid)))},
        "bootstrap": {"unit": "patient", "replicates": args.bootstrap, "interval": "95% percentile"},
        "classes": CLASSES,
        **report,
        "baselines": results,
        "seconds": round(time.time() - t0),
    }, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
