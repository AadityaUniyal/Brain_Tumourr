"""Assign patient-level splits (seg_train/seg_val, dev with CV folds, calib, external_test).

Example:
  python scripts/pipeline/make_splits.py --manifest combined.csv --overlap-report overlap_report.json --out splits.csv
"""
from __future__ import annotations

import argparse
import json

import _common  # noqa: F401
from src.pipeline.config import load_pipeline_config
from src.pipeline.data.manifest import read_manifest, write_manifest
from src.pipeline.data.splits import assert_no_leakage, make_splits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", help="pipeline YAML (default configs/pipeline/pipeline.yaml)")
    ap.add_argument("--overlap-report", help="JSON from audit_overlap.py (adds the cross-dataset check)")
    args = ap.parse_args()

    cfg = load_pipeline_config(args.config)
    s = cfg["splits"]
    df = make_splits(read_manifest(args.manifest), s["development_dataset"], s["external_dataset"],
                     s["segmentation_dataset"], int(s["n_folds"]), float(s["calibration_fraction"]),
                     float(s["seg_val_fraction"]), s.get("stratify_on"), int(cfg.get("seed", 42)))
    groups = None
    if args.overlap_report:
        with open(args.overlap_report, encoding="utf-8") as fh:
            groups = json.load(fh)["groups"]
    assert_no_leakage(df, s["external_dataset"], groups)
    write_manifest(df, args.out)
    print(df.groupby(["dataset", "split"]).size().to_string())
    print(f"dev CV folds: {df.loc[df.split == 'dev', 'cv_fold'].value_counts().sort_index().to_dict()}")
    print(f"wrote {args.out} (leakage checks passed)")


if __name__ == "__main__":
    main()
