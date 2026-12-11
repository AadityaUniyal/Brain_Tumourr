"""Picks the three tumour demo samples from the held-out test split by a fixed rule and writes them as PNGs.

Rule, per class: among test slices that the deployed model classifies correctly and accepts, take the one whose Dice is
closest to the median Dice of all test slices of that class. That is a typical success, not the best case; the
test-set explorer shows every slice, failures included. A candidate is only used if uploading its PNG reproduces the
explorer's decision (the PNG is re-normalised from the native image, so borderline slices can flip); otherwise the
next-closest slice is tried.

Earlier samples were training slices (the model had seen them). The glioma one, a small non-enhancing lesion, got
no outline at all even so.

Inputs: reports/explorer/test_explorer.json (scripts/build_test_explorer.py), data/splits, data/raw/mat_files.
Outputs: web/public/samples/{glioma,meningioma,pituitary}_sample.png and web/public/samples/samples.json.

    python scripts/build_demo_samples.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.serving.slice_service import SliceService  # noqa: E402

EXPLORER = ROOT / "reports/explorer/test_explorer.json"
SPLITS = ROOT / "data/splits/patient_stratified_5folds.csv"
MAT_DIR = ROOT / "data/raw/mat_files"
OUT_DIR = ROOT / "web/public/samples"


def native_png(mat_name: str) -> np.ndarray:
    """The native slice, min-max scaled to 8 bits (how the bundled samples have always been stored)."""
    with h5py.File(MAT_DIR / mat_name, "r") as f:
        raw = np.array(f["cjdata"]["image"], dtype=np.float32)
    raw = (raw - raw.min()) / max(float(raw.max() - raw.min()), 1e-6)
    return np.round(raw * 255.0).astype(np.uint8)


def main() -> int:
    explorer = json.loads(EXPLORER.read_text(encoding="utf-8"))
    records = explorer["records"]
    test = pd.read_csv(SPLITS)
    test = test[test["split"] == "test"].reset_index(drop=True)  # explorer record id == row of this frame
    assert len(test) == len(records), "explorer and split are out of step; rebuild the explorer first"

    service = SliceService()
    chosen = []
    for cls in explorer["classes"]:
        of_class = [r for r in records if r["truth"] == cls]
        median = float(np.median([r["dice"] for r in of_class]))
        candidates = sorted((r for r in of_class if r["correct"] and r["accepted"]), key=lambda r: abs(r["dice"] - median))
        for rec in candidates:
            mat_name = str(test.loc[rec["id"], "file_name"])
            png = native_png(mat_name)
            ok, buf = cv2.imencode(".png", png)
            result = service.analyze(buf.tobytes(), f"{cls.lower()}_sample.png")
            if result["prediction"]["label"] == cls and result["decision"]["accepted"]:
                (OUT_DIR / f"{cls.lower()}_sample.png").write_bytes(buf.tobytes())
                chosen.append({
                    "file": f"{cls.lower()}_sample.png",
                    "class": cls,
                    "explorer_id": rec["id"],
                    "patient": rec["patient"],
                    "class_median_dice": round(median, 4),
                    "explorer_dice": rec["dice"],
                    "upload_label": result["prediction"]["label"],
                    "upload_conformal_set": result["prediction"]["conformal_set"],
                    "upload_area_mm2": result["measurements"]["area_mm2"],
                })
                print(f"{cls}: explorer #{rec['id']} ({rec['patient']}), Dice {rec['dice']:.3f} vs class median {median:.3f}")
                break
        else:
            raise SystemExit(f"no {cls} test slice reproduces its decision as a PNG upload")

    manifest = {
        "description": "Demo samples: held-out test slices (never used in training or calibration).",
        "rule": "Per class: correctly classified and accepted test slice with Dice closest to the class median Dice.",
        "source": explorer["source"],
        "model": explorer["model"],
        "samples": chosen,
        "corrupted_ood_sample.png": "Unchanged. A heavily corrupted image whose source slice was not recorded; it should be rejected as out of distribution.",
    }
    (OUT_DIR / "samples.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
