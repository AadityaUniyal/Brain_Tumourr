"""Builds the held-out test-set explorer served at /api/v2/explorer.

Runs the production SliceService over every test-split slice (the same path as scripts/verify_serving_parity.py) and
writes:

  reports/explorer/test_explorer.json  one record per slice (truth, prediction, probabilities, conformal set, decision,
                                       Mahalanobis distance, Dice against the expert mask) plus aggregate analyses
                                       computed from those records: reliability bins, a risk-coverage curve, per-class
                                       (Mondrian-style) conformal coverage, Dice and OOD-distance histograms.
  reports/explorer/test_explorer.npz   the model-grid input image of each slice (uint8) and its expert mask
                                       (bit-packed), so the UI can show the slice, overlay the ground truth, and send
                                       it back through the live model.

The images are the model-grid rendering of the Figshare brain tumour dataset (Cheng et al., CC BY 4.0);
patient ids are replaced with P01..Pnn. Also checks that re-analysing the stored 8-bit model-grid image (the explorer's "re-run live" path,
SliceService.analyze_model_grid) gives the same answer as the original .mat file, and records the agreement.

    python scripts/build_test_explorer.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.serving.slice_service import SliceService  # noqa: E402

LABEL_MAP = {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}
OUT_DIR = ROOT / "reports/explorer"


def _decode_data_uri(uri: str) -> np.ndarray:
    import base64

    buf = np.frombuffer(base64.b64decode(uri.split(",", 1)[1]), np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    denom = a.sum() + b.sum()
    return 1.0 if denom == 0 else float(2.0 * (a & b).sum() / denom)


def _hist(values, edges):
    counts, _ = np.histogram(values, bins=edges)
    return {"edges": [round(float(e), 4) for e in edges], "counts": counts.astype(int).tolist()}


def main() -> int:
    df = pd.read_csv(ROOT / "data/splits/patient_stratified_5folds.csv")
    test = df[df["split"] == "test"].reset_index(drop=True)
    svc = SliceService()
    classes = svc.class_names

    patient_alias = {pid: f"P{i + 1:02d}" for i, pid in enumerate(sorted(test["patient_id"].astype(str).unique()))}
    records, images, gts = [], [], []
    roundtrip_same = 0

    for i, row in test.iterrows():
        path = ROOT / row["file_path"].replace("\\", "/")
        raw, gt_mask, raw_label, _ = svc.preprocessor.load_mat(str(path))
        truth = LABEL_MAP[int(raw_label)]
        out = svc.analyze(path.read_bytes(), path.name)

        img01 = cv2.resize(svc.preprocessor.normalize(raw.astype(np.float32)), svc.size, interpolation=cv2.INTER_AREA)
        slice_u8 = np.clip(np.rint(img01 * 255.0), 0, 255).astype(np.uint8)
        pred_mask = _decode_data_uri(out["images"]["mask_png"]) > 127
        gt_grid = cv2.resize(np.asarray(gt_mask, np.uint8), svc.size, interpolation=cv2.INTER_NEAREST) > 0
        h, w = raw.shape

        # The explorer re-runs a stored slice on the model grid (8-bit); check it agrees with the original file.
        again = svc.analyze_model_grid(slice_u8.astype(np.float32) / 255.0, (w, h))
        roundtrip_same += int(
            again["prediction"]["label"] == out["prediction"]["label"]
            and again["decision"]["accepted"] == out["decision"]["accepted"]
        )

        p = out["prediction"]
        records.append({
            "id": int(i),
            "patient": patient_alias[str(row["patient_id"])],
            "truth": truth,
            "pred": p["label"],
            "probs": p["probabilities"],
            "confidence": round(max(p["probabilities"].values()), 4),
            "conformal_set": p["conformal_set"],
            "accepted": out["decision"]["accepted"],
            "reasons": out["decision"]["reasons"],
            "ood_score": out["decision"]["ood"]["score"],
            "is_ood": out["decision"]["ood"]["is_ood"],
            "correct": p["label"] == truth,
            "covered": truth in p["conformal_set"],
            "dice": round(_dice(pred_mask, gt_grid), 4),
            "native_size": [int(w), int(h)],
        })
        images.append(slice_u8)
        gts.append(np.packbits(gt_grid.astype(np.uint8), axis=None))
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(test)}")

    n = len(records)
    conf = np.array([r["confidence"] for r in records])
    correct = np.array([r["correct"] for r in records])

    # Reliability diagram on the top-class (temperature-scaled) probability.
    edges = np.linspace(1 / len(classes), 1.0, 9)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == edges[-1]))
        if m.sum():
            bins.append({"lo": round(float(lo), 3), "hi": round(float(hi), 3), "n": int(m.sum()),
                         "confidence": round(float(conf[m].mean()), 4), "accuracy": round(float(correct[m].mean()), 4)})

    # Risk-coverage: answer only the most confident slices; sweep how many.
    order = np.argsort(-conf, kind="stable")
    curve = []
    for k in sorted(set(np.linspace(10, n, 40).astype(int).tolist())):
        sel = order[:k]
        curve.append({"coverage": round(k / n, 4), "accuracy": round(float(correct[sel].mean()), 4),
                      "threshold": round(float(conf[sel].min()), 4)})
    acc_mask = np.array([r["accepted"] for r in records])
    operating = {"coverage": round(float(acc_mask.mean()), 4),
                 "accuracy": round(float(correct[acc_mask].mean()), 4) if acc_mask.any() else None}

    per_class = {}
    for c in classes:
        m = np.array([r["truth"] == c for r in records])
        cov = np.array([r["covered"] for r in records])[m]
        acc_c = acc_mask[m]
        per_class[c] = {
            "n": int(m.sum()),
            "conformal_coverage": round(float(cov.mean()), 4),
            "recall": round(float(correct[m].mean()), 4),
            "answered": round(float(acc_c.mean()), 4),
            "accuracy_when_answered": round(float(correct[m][acc_c].mean()), 4) if acc_c.any() else None,
            "mean_dice": round(float(np.mean([r["dice"] for r, mm in zip(records, m) if mm])), 4),
        }

    dice = np.array([r["dice"] for r in records])
    ood = np.array([r["ood_score"] for r in records])
    summary = {
        "n": n,
        "patients": len(patient_alias),
        "accuracy": round(float(correct.mean()), 4),
        "conformal_coverage": round(float(np.mean([r["covered"] for r in records])), 4),
        "answered": operating["coverage"],
        "accuracy_when_answered": operating["accuracy"],
        "mean_dice": round(float(dice.mean()), 4),
        "png_roundtrip_agreement": round(roundtrip_same / n, 4),
    }
    payload = {
        "description": "Held-out test split (never used for training or calibration), analysed by the deployed serving model.",
        "source": f"Figshare brain tumour dataset (Cheng et al., CC BY 4.0); {svc.size[0]}x{svc.size[1]} model-grid renderings; patient ids aliased.",
        "model": {"model_id": svc.manifest["model_id"], "sha256": svc.manifest["checkpoint_sha256"]},
        "classes": classes,
        "grid": list(svc.size),
        "thresholds": {"confidence": svc.confidence_threshold, "ood": svc.ood_threshold, "coverage_target": svc.coverage_target,
                       "conformal_q_hat": dict(zip(svc.class_names, (round(float(q), 6) for q in svc.q_hat_vec)))},
        "summary": summary,
        "analysis": {
            "reliability": bins,
            "risk_coverage": {"curve": curve, "operating_point": operating},
            "per_class": per_class,
            "dice_histogram": _hist(dice, np.linspace(0, 1, 11)),
            "ood_histogram": _hist(np.clip(ood, 0, 2 * svc.ood_threshold), np.linspace(0, 2 * svc.ood_threshold, 17)),
        },
        "records": records,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "test_explorer.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    np.savez_compressed(OUT_DIR / "test_explorer.npz", images=np.stack(images), gt_masks=np.stack(gts))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
