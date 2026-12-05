"""Preprocess manifest subjects to <out-dir>/<subject_id>.npz (1 mm, brain crop, per-sequence z-score).

Example:
  python scripts/pipeline/preprocess.py --manifest splits.csv --out-dir data/pipeline/processed
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _common
from src.pipeline.config import load_layouts, load_pipeline_config
from src.pipeline.data.manifest import read_manifest
from src.pipeline.data.preprocess import preprocess_subject, save_case

DATASET_TO_LAYOUT = {"BraTS2021": "brats2021", "UCSF-PDGM": "ucsf_pdgm", "TCGA": "tcga"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config")
    ap.add_argument("--layouts")
    ap.add_argument("--splits", nargs="*", help="only these splits (default: all except excluded)")
    ap.add_argument("--limit", type=int, help="process at most N subjects (for testing)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_pipeline_config(args.config)["preprocessing"]
    layouts = load_layouts(args.layouts)
    df = read_manifest(args.manifest)
    df = df[df["split"].isin(args.splits)] if args.splits else df[df["split"] != "excluded"]
    if args.limit:
        df = df.head(args.limit)
    failures = []
    for i, row in enumerate(df.to_dict("records")):
        out = Path(args.out_dir) / f"{row['subject_id']}.npz"
        if out.exists() and not args.overwrite:
            continue
        label_map = layouts.get(DATASET_TO_LAYOUT.get(row["dataset"], ""), {}).get("seg_label_map")
        try:
            case = preprocess_subject(row, label_map, cfg["target_spacing_mm"], int(cfg["crop_margin_vox"]))
            save_case(case, args.out_dir, bool(cfg.get("save_nifti", False)))
            print(f"[{i + 1}/{len(df)}] {row['subject_id']} -> {case.image.shape}")
        except Exception as exc:  # noqa: BLE001 - report and continue; failures are written out
            failures.append({"subject_id": row["subject_id"], "error": str(exc)})
            print(f"[{i + 1}/{len(df)}] {row['subject_id']} FAILED: {exc}")
    print(f"done; {len(failures)} failures")
    if failures:
        _common.dump(failures, Path(args.out_dir) / "preprocess_failures.json")


if __name__ == "__main__":
    main()
