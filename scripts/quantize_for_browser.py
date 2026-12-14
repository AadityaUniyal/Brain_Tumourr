"""Quantise the serving model for in-browser inference and measure what quantisation costs.

The browser build runs the slice model on the user's own device (onnxruntime-web), so the scan is never uploaded.
The fp32 model is 90 MB, too heavy to download on a phone; dynamic int8 quantisation cuts it to about a quarter.
This script makes that model and compares it with the fp32 server model on all 474 held-out test slices:
same images, same calibration, same decision rule. Nothing is tuned on the test split: the comparison only reports
how often the two models disagree and what that does to the test metrics.

Output:
  models/browser/slice_int8.onnx            the browser model (committed; the image ships exactly this file)
  reports/metrics/on_device_int8.json       the parity report, with the hash of the file it measured
scripts/build_browser_model.py adds the calibration, head and OOD files the browser also needs, and refuses an int8
file whose hash is not the measured one.

The image build re-exports and re-quantises the model, and different library versions round some int8 weights
differently, so the file users download need not be byte-identical to a local build. To measure the deployed file
itself, download it and pass it with --int8 (it is then evaluated as is, not rebuilt):
  python scripts/quantize_for_browser.py --int8 path/to/slice_int8.onnx
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.build_browser_model import MEASURED_MODEL, quantise  # noqa: E402
from src.serving.slice_service import SliceService  # noqa: E402

SERVING = ROOT / "models" / "serving"
REPORT = ROOT / "reports" / "metrics" / "on_device_int8.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    denom = a.sum() + b.sum()
    return 1.0 if denom == 0 else float(2.0 * (a & b).sum() / denom)


def run_all(svc: SliceService, images: np.ndarray, native: list) -> list:
    # No timings: on a shared laptop they varied too much to report (see README, Latency).
    return [svc.analyze_model_grid(img.astype(np.float32) / 255.0, tuple(size)) for img, size in zip(images, native)]


def summarise(outs, records, gt_masks) -> dict:
    import base64

    import cv2

    def mask(o):
        buf = np.frombuffer(base64.b64decode(o["images"]["mask_png"].split(",", 1)[1]), np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE) > 127

    truth = [r["truth"] for r in records]
    pred = [o["prediction"]["label"] for o in outs]
    acc = np.mean([p == t for p, t in zip(pred, truth)])
    answered = np.array([o["decision"]["accepted"] for o in outs])
    correct = np.array([p == t for p, t in zip(pred, truth)])
    covered = np.mean([t in o["prediction"]["conformal_set"] for o, t in zip(outs, truth)])
    dice = [_dice(mask(o), np.unpackbits(g)[: 256 * 256].reshape(256, 256)) for o, g in zip(outs, gt_masks)]
    return {
        "accuracy": round(float(acc), 4),
        "answered": round(float(answered.mean()), 4),
        "accuracy_when_answered": round(float(correct[answered].mean()), 4),
        "conformal_coverage": round(float(covered), 4),
        "mean_dice": round(float(np.mean(dice)), 4),
        "ood_flagged": round(float(np.mean([o["decision"]["ood"]["is_ood"] for o in outs])), 4),
    }, [mask(o) for o in outs]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--int8", help="evaluate this int8 model as is (for example the deployed file) instead of building one")
    args = ap.parse_args()
    src = SERVING / "slice_model.onnx"
    if args.int8:
        dst = Path(args.int8)
    else:
        dst = MEASURED_MODEL
        quantise(src, dst)

    data = json.loads((ROOT / "reports/explorer/test_explorer.json").read_text(encoding="utf-8"))
    records = data["records"]
    with np.load(ROOT / "reports/explorer/test_explorer.npz") as z:
        images, gt = z["images"], z["gt_masks"]
    native = [r["native_size"] for r in records]

    fp32 = SliceService()
    int8 = SliceService()
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    int8.session = ort.InferenceSession(str(dst), opts, providers=["CPUExecutionProvider"])

    out32 = run_all(fp32, images, native)
    out8 = run_all(int8, images, native)
    m32, masks32 = summarise(out32, records, gt)
    m8, masks8 = summarise(out8, records, gt)

    same_label = np.mean([a["prediction"]["label"] == b["prediction"]["label"] for a, b in zip(out32, out8)])
    same_decision = np.mean([a["decision"]["accepted"] == b["decision"]["accepted"] for a, b in zip(out32, out8)])
    same_set = np.mean([a["prediction"]["conformal_set"] == b["prediction"]["conformal_set"] for a, b in zip(out32, out8)])
    same_ood = np.mean([a["decision"]["ood"]["is_ood"] == b["decision"]["ood"]["is_ood"] for a, b in zip(out32, out8)])
    prob_diff = [max(abs(a["prediction"]["probabilities"][c] - b["prediction"]["probabilities"][c]) for c in fp32.class_names)
                 for a, b in zip(out32, out8)]
    mask_agreement = [_dice(a, b) for a, b in zip(masks32, masks8)]
    flips = [
        {"id": r["id"], "truth": r["truth"], "fp32": a["prediction"]["label"], "int8": b["prediction"]["label"],
         "fp32_accepted": a["decision"]["accepted"], "int8_accepted": b["decision"]["accepted"]}
        for r, a, b in zip(records, out32, out8)
        if a["prediction"]["label"] != b["prediction"]["label"] or a["decision"]["accepted"] != b["decision"]["accepted"]
    ]

    report = {
        "description": "Dynamic int8 quantisation of the v3 serving model for in-browser inference, compared with "
                       "the fp32 server model on the 474 held-out test slices (same images, same v3.1 calibration)."
                       + (" Measured on a given int8 file (--int8), such as the one the live deployment serves at "
                          "/model/slice_int8.onnx, evaluated as is." if args.int8 else " Measured on a local build."),
        "method": "onnxruntime.quantization.quantize_dynamic, weights uint8 per-tensor; activations quantised at run time",
        "size_mb": {"fp32": round(src.stat().st_size / 1e6, 1), "int8": round(dst.stat().st_size / 1e6, 1)},
        "agreement": {
            "same_label": round(float(same_label), 4),
            "same_answer_or_abstain": round(float(same_decision), 4),
            "same_conformal_set": round(float(same_set), 4),
            "same_ood_flag": round(float(same_ood), 4),
            "max_prob_diff_median": round(float(np.median(prob_diff)), 4),
            "max_prob_diff_p95": round(float(np.percentile(prob_diff, 95)), 4),
            "mask_dice_vs_fp32_mean": round(float(np.mean(mask_agreement)), 4),
        },
        "test_metrics": {"fp32": m32, "int8": m8},
        "disagreements": flips,
        "model_sha256": {"fp32": _sha(src), "int8": _sha(dst)},
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("size_mb", "agreement", "test_metrics")}, indent=2))
    print("disagreements:", len(flips))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
