"""Runs the production SliceService over every test-split .mat file and checks it reproduces
reports/metrics/slice_calibration.json (accuracy, conformal coverage, selective accuracy/coverage).

Catches train/serve skew: if the serving preprocessing or decision rules drift from what calibration measured,
these numbers stop matching. Needs data/raw (Figshare) and models/serving.

    python scripts/verify_serving_parity.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.serving.slice_service import SliceService  # noqa: E402

LABEL_MAP = {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}


def main() -> int:
    df = pd.read_csv(ROOT / "data/splits/patient_stratified_5folds.csv")
    test = df[df["split"] == "test"]
    svc = SliceService()
    n = correct = covered = accepted = accepted_correct = 0
    for _, row in test.iterrows():
        path = ROOT / row["file_path"].replace("\\", "/")
        _, _, raw_label, _ = svc.preprocessor.load_mat(str(path))
        truth = LABEL_MAP[int(raw_label)]
        out = svc.analyze(path.read_bytes(), path.name)
        n += 1
        correct += out["prediction"]["label"] == truth
        covered += truth in out["prediction"]["conformal_set"]
        if out["decision"]["accepted"]:
            accepted += 1
            accepted_correct += out["prediction"]["label"] == truth

    measured = {
        "accuracy": round(correct / n, 4),
        "conformal_coverage": round(covered / n, 4),
        "selective_coverage": round(accepted / n, 4),
        "selective_accuracy": round(accepted_correct / max(accepted, 1), 4),
    }
    ref = json.loads((ROOT / "reports/metrics/slice_calibration.json").read_text(encoding="utf-8"))["test_metrics"]
    ok = True
    for k, v in measured.items():
        diff = abs(v - ref[k]["value"])
        flag = "OK " if diff <= 0.0025 else "MISMATCH"
        ok &= diff <= 0.0025
        print(f"{flag} {k:22s} serving={v:.4f} calibration={ref[k]['value']:.4f}")
    print(f"{n} test slices")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
