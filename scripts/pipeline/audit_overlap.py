"""Cross-dataset overlap audit: find subjects shared between datasets and exclude them from training.

Example:
  python scripts/pipeline/audit_overlap.py \
      --manifests brats.csv ucsf.csv tcga.csv \
      --mapping BraTS2021,TCGA,brats_tcga_mapping.csv \
      --mapping BraTS2021,UCSF-PDGM,ucsf_brats_mapping.csv,BraTS21_ID,ID \
      --out-report overlap_report.json --out-manifest combined.csv

Each --mapping is "DATASET_A,DATASET_B,path.csv[,column_a,column_b]"; without column names the first
two columns are used. Subjects linked to a protected (external test) dataset get split = "excluded".
"""
from __future__ import annotations

import argparse

import pandas as pd

import _common
from src.pipeline.data.manifest import read_manifest, write_manifest
from src.pipeline.data.overlap import apply_exclusions, audit_overlap


def parse_mapping(spec: str) -> tuple[str, str, pd.DataFrame]:
    parts = spec.split(",")
    if len(parts) not in (3, 5):
        raise SystemExit(f"bad --mapping {spec!r}")
    table = pd.read_csv(parts[2], dtype=str)
    if len(parts) == 5:
        table = table[[parts[3], parts[4]]]
    return parts[0], parts[1], table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--mapping", action="append", default=[])
    ap.add_argument("--protected", nargs="+", default=["TCGA"], help="external evaluation datasets")
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--out-manifest", required=True, help="combined manifest with exclusions applied")
    args = ap.parse_args()

    combined = pd.concat([read_manifest(p) for p in args.manifests], ignore_index=True)
    by_dataset = {ds: g for ds, g in combined.groupby("dataset")}
    if not args.mapping:
        print("[warn] no mapping tables given: only identical patient IDs across datasets can be detected")
    report = audit_overlap(by_dataset, [parse_mapping(m) for m in args.mapping], tuple(args.protected))
    combined = apply_exclusions(combined, report.exclusions)
    _common.dump(report.to_dict(), args.out_report)
    write_manifest(combined, args.out_manifest)
    print(f"overlapping groups: {len(report.groups)}; excluded subjects: {len(report.exclusions)}")
    print(f"wrote {args.out_report} and {args.out_manifest}")


if __name__ == "__main__":
    main()
