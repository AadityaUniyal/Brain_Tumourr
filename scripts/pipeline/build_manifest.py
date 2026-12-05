"""Build a dataset manifest CSV from a downloaded dataset folder.

Example:
  python scripts/pipeline/build_manifest.py --dataset ucsf_pdgm --root D:/data/UCSF-PDGM-v3 --out data/pipeline/manifests/ucsf.csv

Run with --dry-run first and check the counts: the folder patterns in
configs/pipeline/dataset_layouts.yaml must be verified against your download.
"""
from __future__ import annotations

import argparse

import _common  # noqa: F401  (sys.path setup)
from src.pipeline.config import load_layouts
from src.pipeline.data.loaders import build_manifest, missing_file_report
from src.pipeline.data.manifest import write_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["brats2021", "ucsf_pdgm", "tcga"])
    ap.add_argument("--root", required=True, help="dataset root folder")
    ap.add_argument("--out", help="output manifest CSV")
    ap.add_argument("--layouts", help="layout YAML (default configs/pipeline/dataset_layouts.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="print counts only, write nothing")
    args = ap.parse_args()

    df = build_manifest(args.dataset, args.root, load_layouts(args.layouts))
    print(f"subjects found: {len(df)}")
    print(f"missing files per column: {missing_file_report(df)}")
    for col in ("idh", "codel_1p19q", "mgmt"):
        print(f"{col}: {df[col].value_counts(dropna=False).to_dict()}")
    print(f"survival known: {int(df['os_months'].notna().sum())}, age known: {int(df['age'].notna().sum())}")
    if args.dry_run:
        return
    if not args.out:
        ap.error("--out is required unless --dry-run")
    print(f"wrote {write_manifest(df, args.out)}")


if __name__ == "__main__":
    main()
