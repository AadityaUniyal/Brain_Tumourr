"""External test of the deployed slice model on images from outside Figshare, read once.

Runs the production SliceService (the same decode -> normalise -> model -> calibration -> conformal set -> OOD ->
decision path as POST /api/v2/slice/analyze) over every image that scripts/dedup_external.py kept: images that
are not copies of a Figshare slice (whole-image or re-cropped, in any orientation), not likely neighbours of one,
and not copies of each other. Nothing is fitted or tuned here.

Two questions:
1. Tumour images (meningioma, glioma, pituitary): how accurate is the model, how often does it answer, how
   accurate are its answers, and does the conformal set still cover the truth at the rate it was calibrated for?
2. Images labelled "no tumour": the model has no such class, so every answer it gives is wrong. How often does
   the safety layer refuse them, and for what reason?

Caveats written into the output: the dataset has no patient IDs, so CIs are image-level bootstraps and too
narrow if one patient contributed several images; the images are JPEG exports of unknown sequence, plane and
origin, and their labels were not checked by us.

    python scripts/evaluate_external.py            # writes reports/metrics/external/kaggle_v2_results.json
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MANIFEST = ROOT / "reports/metrics/external/kaggle_v2_manifest.csv"
PRED_CSV = ROOT / "reports/metrics/external/kaggle_v2_predictions.csv"
OUT_JSON = ROOT / "reports/metrics/external/kaggle_v2_results.json"
OUT_FIG = ROOT / "reports/figures/external_answers.png"
INTERNAL = ROOT / "reports/metrics/slice_calibration.json"
CLASSES = ["Meningioma", "Glioma", "Pituitary"]
NO_TUMOUR = "No tumour"
N_BOOT = 2000
# A class with fewer kept images is reported but left out of the macro averages. Fixed at 20 before the first
# model run, once deduplication showed how few new pituitary and glioma images the dataset has.
MIN_CLASS_N = 20


_SVC = None
_ZIP = None


def _init_worker(zip_path: str, threads: int) -> None:
    """One SliceService per process; ORT_NUM_THREADS is read when the service starts."""
    global _SVC, _ZIP
    os.environ["ORT_NUM_THREADS"] = str(threads)
    from src.serving.slice_service import SliceService

    _SVC = SliceService()
    if _SVC.class_names != CLASSES:
        raise RuntimeError(f"Unexpected class order in the serving bundle: {_SVC.class_names}")
    _ZIP = zipfile.ZipFile(zip_path)


def _score(item) -> dict:
    path, label = item
    out = _SVC.analyze(_ZIP.read(path), Path(path).name)  # the unchanged production path
    p, d = out["prediction"], out["decision"]
    return {
        "path": path, "label": label, "pred": p["label"],
        **{f"p_{c.lower()}": p["probabilities"][c] for c in CLASSES},
        "set": "|".join(p["conformal_set"]), "set_size": len(p["conformal_set"]),
        "accepted": d["accepted"], "ood": d["ood"]["is_ood"], "ood_score": d["ood"]["score"],
        "multi_set": any("conformal set" in x for x in d["reasons"]),
        "low_conf": any("confidence" in x for x in d["reasons"]),
        "outline": out["measurements"]["area_mm2"] > 0,
    }


def run_model(zip_path: Path, manifest: pd.DataFrame, workers: int, threads: int) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor

    items = list(zip(manifest["path"], manifest["label"]))
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(str(zip_path), threads)) as ex:
        for i, row in enumerate(ex.map(_score, items, chunksize=8)):  # map keeps the manifest order
            rows.append(row)
            if i % 250 == 0 or i == len(items) - 1:
                rate = (i + 1) / max(time.time() - t0, 1e-6)
                print(f"  {i + 1}/{len(items)}  {rate:.2f} img/s", flush=True)
    return pd.DataFrame(rows)


def boot_ci(values_fn, n: int, rng: np.random.Generator):
    stats = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        v = values_fn(idx)
        if v is not None and np.isfinite(v):
            stats.append(v)
    return [round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]


def metric(value, ci=None, n=None):
    out = {"value": round(float(value), 4)}
    if ci is not None:
        out["ci95"] = ci
    if n is not None:
        out["n"] = int(n)
    return out


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def tumour_metrics(t: pd.DataFrame, rng) -> dict:
    y = t["label"].map(CLASSES.index).to_numpy()
    yhat = t["pred"].map(CLASSES.index).to_numpy()
    probs = t[[f"p_{c.lower()}" for c in CLASSES]].to_numpy()
    correct = (y == yhat)
    covered = np.array([lab in s.split("|") for lab, s in zip(t["label"], t["set"])])
    acc_ = t["accepted"].to_numpy()
    present = [k for k, c in enumerate(CLASSES) if (y == k).sum() >= MIN_CLASS_N]
    n = len(t)

    def bal(idx):
        rec = [correct[idx][y[idx] == k].mean() for k in present if (y[idx] == k).any()]
        return float(np.mean(rec)) if rec else None

    def sel(idx):
        a = acc_[idx]
        return float(correct[idx][a].mean()) if a.any() else None

    out = {
        "n": n,
        "n_per_class": {c: int((y == k).sum()) for k, c in enumerate(CLASSES)},
        "classes_in_macro_averages": [CLASSES[k] for k in present],
        "accuracy": metric(correct.mean(), boot_ci(lambda i: correct[i].mean(), n, rng)),
        "balanced_accuracy": metric(bal(np.arange(n)), boot_ci(bal, n, rng)),
        "macro_f1": metric(f1_score(y, yhat, labels=present, average="macro")),
        "conformal_coverage": metric(covered.mean(), boot_ci(lambda i: covered[i].mean(), n, rng)),
        "conformal_mean_set_size": metric(t["set_size"].mean()),
        "answered": metric(acc_.mean(), boot_ci(lambda i: acc_[i].mean(), n, rng)),
        "answered_count": int(acc_.sum()),
        "answered_correct": int((correct & acc_).sum()),
        "selective_accuracy": metric(sel(np.arange(n)), boot_ci(sel, n, rng)),
        "rejected_as_unfamiliar": metric(t["ood"].mean(), boot_ci(lambda i: t["ood"].to_numpy()[i].mean(), n, rng)),
        "ece_15_bins": metric(ece(probs.max(1), correct)),
        "confusion_matrix": {"rows_truth_cols_pred": CLASSES,
                             "counts": confusion_matrix(y, yhat, labels=[0, 1, 2]).tolist()},
        "per_class": {},
    }
    if len(present) == 3:
        # The API rounds probabilities to 4 decimals; renormalise so each row sums to exactly 1.
        p = probs / probs.sum(1, keepdims=True)
        out["macro_auroc"] = metric(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    for k, c in enumerate(CLASSES):
        m = y == k
        if not m.any():
            continue
        pred_k = yhat == k
        out["per_class"][c] = {
            "n": int(m.sum()),
            "recall": metric(correct[m].mean(), boot_ci(lambda i: correct[m][i].mean(), int(m.sum()), rng)),
            "precision": metric(correct[pred_k].mean()) if pred_k.any() else None,
            "conformal_coverage": metric(covered[m].mean()),
            "answered": metric(acc_[m].mean()),
            "selective_accuracy": metric(correct[m & acc_].mean()) if (m & acc_).any() else None,
            "rejected_as_unfamiliar": metric(t["ood"].to_numpy()[m].mean()),
        }
    return out


def no_tumour_metrics(nt: pd.DataFrame, rng) -> dict:
    n = len(nt)
    acc_ = nt["accepted"].to_numpy()
    refused = ~acc_
    ood = nt["ood"].to_numpy()
    answered = nt[nt["accepted"]]
    return {
        "n": n,
        "refused": metric(refused.mean(), boot_ci(lambda i: refused[i].mean(), n, rng)),
        "refused_reason_out_of_distribution": metric(ood.mean()),
        "refused_reason_only_set_or_confidence": metric((refused & ~ood).mean()),
        "answered_with_a_tumour_type": metric(acc_.mean(), boot_ci(lambda i: acc_[i].mean(), n, rng)),
        "answered_count": int(acc_.sum()),
        "outline_drawn_when_answered_count": int(answered["outline"].sum()),
        "mean_confidence_when_answered": round(float(answered[[f"p_{c.lower()}" for c in CLASSES]].max(axis=1).mean()), 4)
        if len(answered) else None,
        "answered_as": {c: int((answered["pred"] == c).sum()) for c in CLASSES},
        "outline_drawn": metric(nt["outline"].mean()),
        "outline_drawn_when_answered": metric(answered["outline"].mean()) if len(answered) else None,
    }


def answer_sheet(pred: pd.DataFrame, zip_path: Path, path: Path) -> None:
    """Four rows of 8 images: healthy images the model answered, tumour images it answered (wrong first), tumour
    images it refused, healthy images it refused. Random picks use a fixed seed."""
    import cv2
    from PIL import Image

    tumour = pred["label"].isin(CLASSES)
    right = pred["pred"] == pred["label"]
    rows = [
        ("Healthy, answered", pred[~tumour & pred["accepted"]].head(8)),
        ("Tumour, answered (wrong first)",
         pd.concat([pred[tumour & pred["accepted"] & ~right], pred[tumour & pred["accepted"] & right]]).head(8)),
        ("Tumour, refused", pred[tumour & ~pred["accepted"]].sample(8, random_state=0)),
        ("Healthy, refused", pred[~tumour & ~pred["accepted"]].sample(8, random_state=0)),
    ]
    t, gap, cap, head = 128, 8, 30, 22
    sheet = np.full((len(rows) * (head + cap + t + gap), 8 * (t + gap) + gap), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    with zipfile.ZipFile(zip_path) as zf:
        for r, (title, df) in enumerate(rows):
            y0 = r * (head + cap + t + gap)
            cv2.putText(sheet, title, (gap, y0 + 16), font, 0.5, 0, 1, cv2.LINE_AA)
            for c, row in enumerate(df.itertuples()):
                img = np.asarray(Image.open(io.BytesIO(zf.read(row.path))).convert("L"), np.float32)
                img = (img - img.min()) / max(float(img.max() - img.min()), 1e-6)
                x, y = gap + c * (t + gap), y0 + head + cap
                sheet[y:y + t, x:x + t] = (cv2.resize(img, (t, t), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
                p = max(getattr(row, f"p_{k.lower()}") for k in CLASSES)
                line1 = f"{row.label[:5]} -> {row.pred[:5]}"
                line2 = f"p={p:.2f}" + (" OOD" if row.ood else (" answered" if row.accepted else " set/conf"))
                cv2.putText(sheet, line1, (x, y - 16), font, 0.36, 0, 1, cv2.LINE_AA)
                cv2.putText(sheet, line2, (x, y - 4), font, 0.36, 0, 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=ROOT / "data/external/archive.zip")
    ap.add_argument("--reuse", action="store_true", help="re-score the saved predictions CSV instead of re-running")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime threads per worker")
    args = ap.parse_args()

    manifest = pd.read_csv(MANIFEST)
    kept = manifest[manifest["keep"]].reset_index(drop=True)
    if args.reuse and PRED_CSV.exists():
        pred = pd.read_csv(PRED_CSV)
    else:
        print(f"Running the serving model on {len(kept)} external images ...", flush=True)
        t0 = time.time()
        pred = run_model(args.zip, kept, args.workers, args.threads)
        print(f"  done in {time.time() - t0:.0f}s", flush=True)
        pred.to_csv(PRED_CSV, index=False)

    rng = np.random.default_rng(0)
    tumour = pred[pred["label"].isin(CLASSES)].reset_index(drop=True)
    normal = pred[pred["label"] == NO_TUMOUR].reset_index(drop=True)
    internal = json.loads(INTERNAL.read_text(encoding="utf-8"))["test_metrics"]
    serving = json.loads((ROOT / "models/serving/slice_manifest.json").read_text(encoding="utf-8"))

    results = {
        "description": "External test of the deployed slice model, read once. Images: Kaggle 'Brain Tumor MRI "
                       "Dataset' (Nickparvar, v2), after removing copies of Figshare slices and of each other "
                       "(scripts/dedup_external.py).",
        "model": {"model_id": serving["model_id"], "checkpoint_sha256": serving["checkpoint_sha256"]},
        "caveats": [
            "No patient IDs: CIs are image-level bootstraps and understate uncertainty if a patient contributed "
            "several images.",
            "Slices of Figshare patients that are not themselves in Figshare cannot be detected and may remain.",
            "JPEG exports of unknown sequence, plane and scanner; the model was trained on post-contrast T1 only. "
            "By eye, most 'no tumour' images are T2 or FLAIR and a few are CT.",
            "Labels are the dataset's own and were not reviewed by us.",
        ],
        "tumour_images": tumour_metrics(tumour, rng) if len(tumour) else None,
        "no_tumour_images": no_tumour_metrics(normal, rng) if len(normal) else None,
        "internal_test_for_comparison": {k: internal[k] for k in (
            "accuracy", "balanced_accuracy", "conformal_coverage", "selective_coverage", "selective_accuracy",
            "ood_false_rejection", "ece")},
        "bootstrap": {"resamples": N_BOOT, "unit": "image", "seed": 0},
    }
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    answer_sheet(pred, args.zip, OUT_FIG)
    print(json.dumps({k: results[k] for k in ("tumour_images", "no_tumour_images")}, indent=2))
    print(f"wrote {OUT_JSON.relative_to(ROOT)}, {PRED_CSV.relative_to(ROOT)} and {OUT_FIG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
