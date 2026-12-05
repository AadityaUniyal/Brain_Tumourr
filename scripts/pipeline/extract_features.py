"""Segment (ONNX) and extract features for the Stage C subjects (dev, calib, external_test).

Examples:
  # deployment-faithful: predicted segmentation from the exported model, with TTA-flip QC
  python scripts/pipeline/extract_features.py --manifest splits.csv --data-dir processed \
      --onnx models/pipeline/segresnet.onnx --pred-dir runs/pred --out runs/features.csv
  # reference (expert) segmentation: an upper bound only; do NOT report it as deployment performance
  python scripts/pipeline/extract_features.py --manifest splits.csv --data-dir processed --seg-source reference --out f.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _common  # noqa: F401
from src.pipeline.config import load_pipeline_config
from src.pipeline.data.manifest import read_manifest
from src.pipeline.data.preprocess import load_case
from src.pipeline.features.extract import extract_case
from src.pipeline.features.radiomics import make_backend


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True, help="features CSV")
    ap.add_argument("--seg-source", choices=["predicted", "reference"], default="predicted")
    ap.add_argument("--onnx", help="exported segmentation model (needed for --seg-source predicted)")
    ap.add_argument("--pred-dir", help="where to save predicted label maps + QC (<id>.npz)")
    ap.add_argument("--splits", nargs="+", default=["dev", "calib", "external_test"])
    ap.add_argument("--config")
    args = ap.parse_args()

    cfg = load_pipeline_config(args.config)
    fcfg, scfg = cfg["features"], cfg["segmentation"]
    backend = make_backend(fcfg)
    print(f"radiomics backend: {backend.name}")
    segmenter = None
    if args.seg_source == "predicted":
        if not args.onnx:
            ap.error("--onnx is required for --seg-source predicted")
        from src.pipeline.segmentation.onnx_inference import OnnxSegmenter

        meta_path = Path(f"{args.onnx}.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        segmenter = OnnxSegmenter(args.onnx, meta.get("roi_size", scfg["roi_size"]),
                                  float(meta.get("sw_overlap", scfg["sw_overlap"])), float(scfg["threshold"]))
    df = read_manifest(args.manifest)
    df = df[df["split"].isin(args.splits)]
    rows = []
    for i, sid in enumerate(df["subject_id"]):
        path = Path(args.data_dir) / f"{sid}.npz"
        if not path.exists():
            print(f"[skip] {sid}: no preprocessed file")
            continue
        case = load_case(path)
        if case.subject_id != sid:
            raise AssertionError(f"{path} contains subject {case.subject_id}, expected {sid}")
        qc = {"score": np.nan, "empty": False}
        if segmenter is not None:
            res = segmenter.segment(case.image, with_qc=True)
            seg, qc = res["labels"], res["qc"]
            if args.pred_dir:
                Path(args.pred_dir).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(Path(args.pred_dir) / f"{sid}.npz", labels=seg, qc_score=qc["score"],
                                    qc_empty=qc["empty"], subject_id=np.array(sid))
        else:
            if case.seg is None:
                print(f"[skip] {sid}: no reference segmentation")
                continue
            seg = case.seg
        row = extract_case(case, seg, fcfg, backend, args.seg_source)
        row["qc__score"], row["qc__empty"] = qc["score"], bool(qc["empty"])
        rows.append(row)
        print(f"[{i + 1}/{len(df)}] {sid}: total {row['vol__total_cm3']:.1f} cm3, QC {qc['score']}")
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(out)} subjects x {out.shape[1]} columns")


if __name__ == "__main__":
    main()
