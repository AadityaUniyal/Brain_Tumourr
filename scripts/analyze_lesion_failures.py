"""Where does the segmentation head fail? Dice and the "no outline at all" rate by lesion size and lesion contrast.

Two read-only sets:
  - out-of-fold (OOF): all 2,590 training-pool slices, each predicted by a model that never trained on it (fold 0 by
    the deployed model, folds 1-4 by the same-recipe fold models in models/cv/). Large enough to see patterns, and the
    set any fix is judged on.
  - test: the 474 held-out slices, predicted by the deployed model. Reported, never used to choose anything.

Per slice: lesion area (expert-mask pixels on the 256 px grid) and lesion contrast (mean intensity inside the mask /
mean intensity of a 7 px ring of tissue around it, on the [0, 1] input). Bins are fixed before looking at results:
size = quartiles of the OOF pool; contrast = darker (< 0.95), similar (0.95-1.15), enhancing (> 1.15).
"Empty" = the predicted mask (sigmoid > 0.5) has no pixels although the expert mask does.

    .venv/Scripts/python.exe scripts/analyze_lesion_failures.py [--checkpoint models/checkpoints/x.pt --oof-dir models/cv]

Writes reports/metrics/lesion_failure_analysis.json (or --out).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from calibrate_slice_model import CHECKPOINT, VAL_FOLD, load_split, load_weights, run_model  # noqa: E402
from src.data.preprocessor import MedicalImagePreprocessor  # noqa: E402

SPLITS = ROOT / "data/splits/patient_stratified_5folds.csv"
CONTRAST_EDGES = [0.95, 1.15]
CONTRAST_NAMES = ["darker (<0.95)", "similar (0.95-1.15)", "enhancing (>1.15)"]
RING = np.ones((15, 15), np.uint8)  # 7 px ring
SWEEP = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)

# Candidate fixes tried against this baseline. Each candidate's out-of-fold report comes from
#   analyze_lesion_failures.py --oof-dir <its fold models> --skip-test --out <oof_report>
# A fix is kept only if non-enhancing ("darker" and "similar") mean Dice rises by >= 0.02 while
# enhancing Dice and classification accuracy each fall by <= 0.01. Decided before reading the test split.
FIX_TRIALS = [
    {"name": "Outline loss x2 for non-enhancing lesions",
     "change": "train_slice_gpu.py --seg-weight-nonenhancing 2: slices whose lesion contrast is < 1.15 get twice the "
               "BCE + Dice outline weight (weights rescaled to mean 1); same 5-fold CV, seed and 40 epochs as v3",
     "cv_metrics": "reports/metrics/cv_nonenhancing_w2.json",
     "oof_report": "reports/metrics/lesion_failure_cv_nonenhancing_w2.json"},
]
NON_ENHANCING = ("darker (<0.95)", "similar (0.95-1.15)")
ENHANCING = "enhancing (>1.15)"


def fix_trial(spec: dict, baseline: dict) -> dict | None:
    path = ROOT / spec["oof_report"]
    if not path.exists():
        return None
    cand = json.loads(path.read_text(encoding="utf-8"))["out_of_fold"]
    b, c = baseline["by_contrast"], cand["by_contrast"]

    def pooled(g: dict) -> float:  # n-weighted mean Dice over the non-enhancing bins
        return sum(g[k]["dice_mean"] * g[k]["n"] for k in NON_ENHANCING) / sum(g[k]["n"] for k in NON_ENHANCING)

    gain = pooled(c) - pooled(b)
    enh_drop = b[ENHANCING]["dice_mean"] - c[ENHANCING]["dice_mean"]
    acc_drop = baseline["overall"]["class_accuracy"] - cand["overall"]["class_accuracy"]
    kept = gain >= 0.02 and enh_drop <= 0.01 and acc_drop <= 0.01
    verdict = (f"{'Kept' if kept else 'Rejected'}: non-enhancing Dice {pooled(b):.3f} -> {pooled(c):.3f} "
               f"({gain:+.3f}; needed +0.020), enhancing {b[ENHANCING]['dice_mean']:.3f} -> {c[ENHANCING]['dice_mean']:.3f}, "
               f"classification accuracy {baseline['overall']['class_accuracy']:.3f} -> {cand['overall']['class_accuracy']:.3f}."
               + ("" if kept else " The deployed model stays v3."))
    return {"name": spec["name"], "change": spec["change"], "cv_metrics": spec["cv_metrics"],
            "oof_report": spec["oof_report"], "kept": kept, "verdict": verdict,
            "rule": "keep if non-enhancing Dice +0.02 or more, enhancing Dice and accuracy each down 0.01 or less",
            "candidate_by_contrast": c, "baseline_by_contrast": b,
            "classification_accuracy": {"baseline": baseline["overall"]["class_accuracy"],
                                        "candidate": cand["overall"]["class_accuracy"]}}


def lesion_features(img01: np.ndarray, gt: np.ndarray):
    area = int(gt.sum())
    if area == 0:
        return area, float("nan")
    ring = (cv2.dilate(gt.astype(np.uint8), RING) > 0) & ~gt & (img01 > 0.02)
    inside = float(img01[gt].mean())
    around = float(img01[ring].mean()) if ring.any() else float("nan")
    return area, inside / max(around, 1e-6)


def per_slice(images, masks, segs):
    rows = []
    for im, gt, sg in zip(images, masks, segs):
        pred = sg > 0.5
        area, contrast = lesion_features(im, gt)
        inter = int((pred & gt).sum())
        denom = int(pred.sum()) + area
        row = {"area_px": area, "contrast": contrast, "pred_px": int(pred.sum()),
               "dice": 2 * inter / denom if denom else 1.0, "empty": bool(area > 0 and pred.sum() == 0)}
        for t in SWEEP:  # Dice and emptiness at other mask thresholds (chosen on OOF only)
            pt = sg > t
            d = int(pt.sum()) + area
            row[f"dice@{t}"] = 2 * int((pt & gt).sum()) / d if d else 1.0
            row[f"empty@{t}"] = bool(area > 0 and pt.sum() == 0)
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, size_edges, n_boot: int, seed: int = 0):
    df = df.copy()
    df["size_bin"] = np.digitize(df["area_px"], size_edges)
    df["contrast_bin"] = np.digitize(df["contrast"], CONTRAST_EDGES)
    size_names = [f"< {size_edges[0]:.0f} px"] + [f"{a:.0f}-{b:.0f} px" for a, b in zip(size_edges[:-1], size_edges[1:])] \
        + [f">= {size_edges[-1]:.0f} px"]
    rng = np.random.default_rng(seed)
    pids = df["patient"].unique()
    groups = {p: np.flatnonzero(df["patient"].values == p) for p in pids}

    def cell(mask):
        sub = df[mask]
        out = {"n": int(len(sub))}
        if not len(sub):
            return out
        out.update({"dice_mean": round(float(sub["dice"].mean()), 4), "dice_median": round(float(sub["dice"].median()), 4),
                    "empty_rate": round(float(sub["empty"].mean()), 4),
                    "class_accuracy": round(float(sub["correct"].mean()), 4)})
        if n_boot:  # patient-level bootstrap CI for the empty rate and mean Dice
            m = mask.values if hasattr(mask, "values") else mask
            er, dm = [], []
            for _ in range(n_boot):
                idx = np.concatenate([groups[p] for p in rng.choice(pids, len(pids))])
                sel = idx[m[idx]]
                if len(sel):
                    er.append(df["empty"].values[sel].mean()); dm.append(df["dice"].values[sel].mean())
            out["empty_rate_ci"] = [round(float(np.percentile(er, 2.5)), 4), round(float(np.percentile(er, 97.5)), 4)]
            out["dice_mean_ci"] = [round(float(np.percentile(dm, 2.5)), 4), round(float(np.percentile(dm, 97.5)), 4)]
        return out

    res = {"overall": cell(np.ones(len(df), bool)),
           "by_size": {size_names[b]: cell(df["size_bin"] == b) for b in range(len(size_names))},
           "by_contrast": {CONTRAST_NAMES[b]: cell(df["contrast_bin"] == b) for b in range(3)},
           "by_class": {c: cell(df["truth"] == c) for c in sorted(df["truth"].unique())},
           "size_x_contrast": {f"{size_names[s]} | {CONTRAST_NAMES[c]}": {k: v for k, v in cell(
               (df["size_bin"] == s) & (df["contrast_bin"] == c)).items() if not k.endswith("_ci")}
               for s in range(len(size_names)) for c in range(3)}}
    # Separate size from contrast: a logistic model of "empty" on log-area and contrast (standardised).
    try:
        from sklearn.linear_model import LogisticRegression
        X = np.column_stack([np.log(df["area_px"].clip(lower=1)), df["contrast"].fillna(1.0)])
        Xs = (X - X.mean(0)) / X.std(0)
        lr = LogisticRegression().fit(Xs, df["empty"].astype(int))
        res["empty_logistic_standardised_coef"] = {"log_area": round(float(lr.coef_[0][0]), 3),
                                                   "contrast": round(float(lr.coef_[0][1]), 3)}
    except Exception as exc:  # pragma: no cover
        res["empty_logistic_standardised_coef"] = f"unavailable: {exc}"
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(CHECKPOINT))
    ap.add_argument("--oof-dir", default=str(ROOT / "models/cv"))
    ap.add_argument("--out", default=str(ROOT / "reports/metrics/lesion_failure_analysis.json"))
    ap.add_argument("--skip-test", action="store_true", help="OOF only (use while comparing candidate fixes)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    from calibrate_slice_model import LABEL_MAP  # noqa: F401  (class order)
    classes = ["Meningioma", "Glioma", "Pituitary"]
    df = pd.read_csv(SPLITS)
    import torch
    import calibrate_slice_model as csm
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    csm.TARGET_SIZE = tuple(int(v) for v in ck.get("target_size", (128, 128)))  # the helpers read these module globals
    csm.PREPROCESSING_VERSION = int(ck.get("preprocessing_version", 1))
    prep = MedicalImagePreprocessor(target_size=csm.TARGET_SIZE)
    deployed = load_weights(Path(args.checkpoint))

    frames = []
    pool = df[df["split"] != "test"]
    for fold in sorted(pool["fold"].unique()):
        part = pool[pool["fold"] == fold]
        own = Path(args.oof_dir) / f"fold{int(fold)}.pt"  # a candidate recipe saves its own fold-0 model
        model = load_weights(own) if own.exists() else (deployed if fold == VAL_FOLD else load_weights(own))
        images, masks, labels, pids = load_split(part, prep)
        logits, segs, _ = run_model(model, images)
        f = per_slice(images, masks, segs)
        f["truth"] = [classes[i] for i in labels]; f["correct"] = logits.argmax(1) == labels
        f["patient"] = pids; f["fold"] = int(fold); f["file"] = part["file_name"].values
        frames.append(f)
        print(f"fold {fold}: {len(part)} slices, empty {f['empty'].mean():.3f}, dice {f['dice'].mean():.3f}", flush=True)
    oof = pd.concat(frames, ignore_index=True)
    size_edges = [float(np.percentile(oof["area_px"], q)) for q in (25, 50, 75)]
    cbin = np.digitize(oof["contrast"], CONTRAST_EDGES)
    sweep = {str(t): {"dice_mean": round(float(oof[f"dice@{t}"].mean()), 4),
                      "empty_rate": round(float(oof[f"empty@{t}"].mean()), 4),
                      **{f"dice_mean | {CONTRAST_NAMES[c]}": round(float(oof.loc[cbin == c, f"dice@{t}"].mean()), 4)
                         for c in range(3)}} for t in SWEEP}
    best_t = max(SWEEP, key=lambda t: oof[f"dice@{t}"].mean())
    print("threshold sweep (OOF):", json.dumps(sweep, indent=1), "best", best_t, flush=True)

    report = {
        "description": __doc__.split("\n\n")[0],
        "oof_dir": str(Path(args.oof_dir).relative_to(ROOT)) if Path(args.oof_dir).is_relative_to(ROOT) else args.oof_dir,
        "checkpoint": str(Path(args.checkpoint).relative_to(ROOT)) if Path(args.checkpoint).is_relative_to(ROOT) else args.checkpoint,
        "definitions": {"area_px": "expert-mask pixels on the 256x256 model grid",
                        "contrast": "mean input intensity inside the expert mask / mean of a 7 px tissue ring around it",
                        "empty": "predicted mask (sigmoid > 0.5) has no pixels while the expert mask does",
                        "size_bin_edges_px": [round(e, 1) for e in size_edges], "contrast_bin_edges": CONTRAST_EDGES,
                        "ci": "patient-level bootstrap, 95% percentile"},
        "out_of_fold": summarise(oof, size_edges, args.bootstrap),
        "out_of_fold_threshold_sweep": {"thresholds": sweep, "best_by_mean_dice": best_t,
                                        "note": "chosen on out-of-fold data only; the test split is not used to choose"},
        "out_of_fold_worst_empty": oof[oof["empty"]].sort_values("area_px")[
            ["file", "truth", "area_px", "contrast", "correct"]].round(3).head(15).to_dict("records"),
    }
    if not args.skip_test:  # the baseline report also carries the candidate fixes
        report["fix_trials"] = [t for t in (fix_trial(spec, report["out_of_fold"]) for spec in FIX_TRIALS) if t]
        test = df[df["split"] == "test"]
        images, masks, labels, pids = load_split(test, prep)
        logits, segs, _ = run_model(deployed, images)
        t = per_slice(images, masks, segs)
        t["truth"] = [classes[i] for i in labels]; t["correct"] = logits.argmax(1) == labels; t["patient"] = pids
        report["test"] = summarise(t, size_edges, args.bootstrap)
        tb = np.digitize(t["contrast"], CONTRAST_EDGES)
        report["test_at_threshold"] = {str(th): {"dice_mean": round(float(t[f"dice@{th}"].mean()), 4),
                                                 "empty_rate": round(float(t[f"empty@{th}"].mean()), 4),
                                                 **{f"dice_mean | {CONTRAST_NAMES[c]}": round(float(t.loc[tb == c, f"dice@{th}"].mean()), 4)
                                                    for c in range(3)}} for th in sorted({0.5, best_t})}
        print(f"test: empty {t['empty'].mean():.3f}, dice {t['dice'].mean():.3f}")
    Path(args.out).write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k in ("out_of_fold",)}["out_of_fold"]["by_size"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
