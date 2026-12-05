"""Write demo case folders (case.json + NIfTI) for external-test subjects, matching GET /api/v2/cases/{id}.

Example:
  python scripts/pipeline/export_demo_cases.py --manifest splits.csv --features runs/features.csv \
      --data-dir processed --pred-dir runs/pred --bundle runs/heads/bundle.joblib \
      --onnx-meta models/pipeline/segresnet.onnx.json --cases-dir cases --n 10

Only external_test subjects are exported (the case library shows public test-set patients). The
segmentation shown is the model's prediction from --pred-dir (written by extract_features.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import _common  # noqa: F401
from src.pipeline.cases import build_case_json, write_case
from src.pipeline.data.manifest import read_manifest
from src.pipeline.data.preprocess import load_case
from src.pipeline.features.extract import join_features_labels
from src.pipeline.features.location import location_features
from src.pipeline.workflow import predict_subject


def _none(v):
    return None if pd.isna(v) else v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--cases-dir", required=True)
    ap.add_argument("--onnx-meta", help="<model>.onnx.json from export_segmentation_onnx.py (for the sha256)")
    ap.add_argument("--model-id", default="sulcus-glioma-3d-v1")
    ap.add_argument("--source", default="TCGA (external test)")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()

    manifest = read_manifest(args.manifest)
    ext = manifest[manifest["split"] == "external_test"]
    if args.subjects:
        ext = ext[ext["subject_id"].isin(args.subjects)]
    features = pd.read_csv(args.features, dtype={"subject_id": str})
    table = join_features_labels(features[features["subject_id"].isin(ext["subject_id"])], ext).head(args.n)
    bundle = joblib.load(args.bundle)
    sha = json.loads(Path(args.onnx_meta).read_text())["sha256"] if args.onnx_meta else None
    for _, r in table.iterrows():
        sid = r["subject_id"]
        case = load_case(Path(args.data_dir) / f"{sid}.npz")
        with np.load(Path(args.pred_dir) / f"{sid}.npz") as z:
            seg, qc = z["labels"], {"score": float(z["qc_score"]), "empty": bool(z["qc_empty"])}
        row = table[table["subject_id"] == sid]
        out = predict_subject(bundle, row, qc)
        loc = location_features(seg, case.brain_mask, case.spacing)
        gt = {"idh": _none(r["idh"]), "codeletion_1p19q": _none(r["codel_1p19q"]),
              "os_months": _none(r["os_months"]), "deceased": None if pd.isna(r["deceased"]) else bool(r["deceased"])}
        cj = build_case_json(sid, args.source, {"age": _none(r["age"]), "sex": _none(r["sex"])}, qc, out["qc_passed"],
                             r.to_dict(), loc, out["predictions"], out["explanations"], gt, args.model_id, sha)
        folder = write_case(args.cases_dir, cj, case.image, seg, case.affine)
        print(f"{sid}: {cj['predictions']['integrated_diagnosis']} -> {folder}")


if __name__ == "__main__":
    main()
