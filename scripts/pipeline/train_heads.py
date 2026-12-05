"""Internal CV of every model/baseline on the dev split, then fit the final bundle (dev) + calibration (calib).

Example:
  python scripts/pipeline/train_heads.py --features runs/features.csv --manifest splits.csv --out-dir runs/heads

External-test rows are dropped before anything else happens: this script cannot see them.
Outputs: <out-dir>/internal_cv_summary.json, <out-dir>/bundle.joblib, <out-dir>/bundle.joblib.sha256
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

import _common  # noqa: F401
from src.pipeline.config import load_pipeline_config
from src.pipeline.data.manifest import read_manifest
from src.pipeline.evaluation.report import write_summary
from src.pipeline.features.extract import join_features_labels
from src.pipeline.segmentation.export import sha256_file
from src.pipeline.workflow import fit_bundle, internal_cv_summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config")
    ap.add_argument("--n-bootstrap", type=int, help="override evaluation.n_bootstrap")
    args = ap.parse_args()

    cfg = load_pipeline_config(args.config)
    if args.n_bootstrap:
        cfg["evaluation"]["n_bootstrap"] = args.n_bootstrap
    manifest = read_manifest(args.manifest)
    manifest = manifest[manifest["split"].isin(["dev", "calib"])]
    features = pd.read_csv(args.features, dtype={"subject_id": str})
    features = features[features["subject_id"].isin(manifest["subject_id"])]
    table = join_features_labels(features, manifest)
    print(f"dev subjects: {(table.split == 'dev').sum()}, calib subjects: {(table.split == 'calib').sum()}")

    out = Path(args.out_dir)
    summary = internal_cv_summary(table, cfg)
    write_summary(summary, out / "internal_cv_summary.json")
    for task, block in summary["tasks"].items():
        for r in block["rows"]:
            if r["metric"] in ("auroc", "c_index"):
                print(f"{task:12s} {r['model']:9s} {r['feature_set']:12s} {r['metric']}: "
                      f"{r['value']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] n={r['n']}")
    bundle = fit_bundle(table, cfg)
    path = out / "bundle.joblib"
    joblib.dump(bundle, path)
    (out / "bundle.joblib.sha256").write_text(sha256_file(path))
    print(f"wrote {out / 'internal_cv_summary.json'} and {path}")


if __name__ == "__main__":
    main()
