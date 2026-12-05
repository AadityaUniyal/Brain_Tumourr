"""ONE-SHOT external test on the TCGA split, merged with the internal CV rows into summary.json.

Example:
  python scripts/pipeline/evaluate.py --features runs/features.csv --manifest splits.csv \
      --bundle runs/heads/bundle.joblib --internal-summary runs/heads/internal_cv_summary.json \
      --out reports/metrics/pipeline/summary.json

Refuses to run a second time (record file next to --out) unless --force; every forced re-run is
appended to the record. The record stores the sha256 of the external-test manifest rows and of the bundle.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

import _common  # noqa: F401
from src.pipeline.config import load_pipeline_config
from src.pipeline.data.manifest import read_manifest
from src.pipeline.evaluation.oneshot import claim_external_run, frame_sha256, sha256_of
from src.pipeline.evaluation.report import write_summary
from src.pipeline.features.extract import join_features_labels
from src.pipeline.workflow import evaluate_external


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--internal-summary", required=True)
    ap.add_argument("--out", required=True, help="summary.json (e.g. reports/metrics/pipeline/summary.json)")
    ap.add_argument("--record", help="one-shot record (default: <out dir>/external_test_record.json)")
    ap.add_argument("--config")
    ap.add_argument("--force", action="store_true", help="allow a re-run (recorded)")
    args = ap.parse_args()

    cfg = load_pipeline_config(args.config)
    manifest = read_manifest(args.manifest)
    ext_manifest = manifest[manifest["split"] == "external_test"]
    if ext_manifest.empty:
        raise SystemExit("no external_test rows in the manifest")
    digest = frame_sha256(ext_manifest)
    record = args.record or str(Path(args.out).parent / "external_test_record.json")
    entry = claim_external_run(record, digest, sha256_of(args.bundle), args.force)
    print(f"external test claimed: {entry}")

    features = pd.read_csv(args.features, dtype={"subject_id": str})
    features = features[features["subject_id"].isin(ext_manifest["subject_id"])]
    table = join_features_labels(features, ext_manifest)
    bundle = joblib.load(args.bundle)
    external = evaluate_external(bundle, table, cfg, digest)

    with open(args.internal_summary, encoding="utf-8") as fh:
        summary = json.load(fh)
    for task, block in external["tasks"].items():
        dst = summary["tasks"].setdefault(task, {"rows": []})
        dst["rows"] += block["rows"]
        for key in ("reliability", "decision_curve"):
            if key in block:
                dst.setdefault(key, {}).update(block[key])
    summary["subgroups"] += external["subgroups"]
    summary["conformal"].update(external["conformal"])
    summary["external_test"] = external["external_test"]
    summary["status"] = "external_test"
    summary["generated_at"] = external["generated_at"]
    summary["notes"] += external["notes"]
    print(f"wrote {write_summary(summary, args.out)}")


if __name__ == "__main__":
    main()
