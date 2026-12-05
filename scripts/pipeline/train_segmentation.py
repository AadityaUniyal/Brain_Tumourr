"""Train the Stage A SegResNet on preprocessed cases (split seg_train; validation on seg_val).

Examples:
  # real run (Kaggle GPU)
  python scripts/pipeline/train_segmentation.py --manifest splits.csv --data-dir processed --out-dir runs/seg
  # CPU smoke test on synthetic data (tiny network, 32^3 patches, 1 epoch)
  python scripts/pipeline/train_segmentation.py --manifest splits.csv --data-dir processed --out-dir runs/smoke --smoke
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _common
from src.pipeline.config import load_pipeline_config
from src.pipeline.data.manifest import read_manifest
from src.pipeline.data.splits import assert_training_rows_not_external
from src.pipeline.segmentation.train import train_segmentation

SMOKE = {"roi_size": [32, 32, 32], "init_filters": 8, "blocks_down": [1, 1, 1], "blocks_up": [1, 1],
         "epochs": 1, "batch_size": 2, "patches_per_volume": 1, "num_workers": 0, "sw_overlap": 0.25,
         "learning_rate": 1e-3}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-dir", required=True, help="folder of <subject_id>.npz from preprocess.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--device", help="cpu or cuda (default: cuda if available)")
    ap.add_argument("--max-steps-per-epoch", type=int)
    ap.add_argument("--smoke", action="store_true", help="tiny CPU configuration for a quick check")
    args = ap.parse_args()

    cfg = load_pipeline_config(args.config)
    seg_cfg = dict(cfg["segmentation"])
    if args.smoke:
        seg_cfg.update(SMOKE)
    if args.epochs:
        seg_cfg["epochs"] = args.epochs
    df = read_manifest(args.manifest)
    train_rows, val_rows = df[df["split"] == "seg_train"], df[df["split"] == "seg_val"]
    assert_training_rows_not_external(train_rows)
    assert_training_rows_not_external(val_rows)
    data = Path(args.data_dir)

    def paths(rows):
        found = [data / f"{s}.npz" for s in rows["subject_id"] if (data / f"{s}.npz").exists()]
        if len(found) < len(rows):
            print(f"[warn] {len(rows) - len(found)} preprocessed files missing in {data}")
        return found

    train_paths, val_paths = paths(train_rows), paths(val_rows)
    if not train_paths:
        raise SystemExit("no training cases found (split seg_train)")
    print(f"train cases: {len(train_paths)}, val cases: {len(val_paths)}, config: {seg_cfg}")
    log = train_segmentation(train_paths, val_paths, args.out_dir, seg_cfg, args.device, int(cfg.get("seed", 42)),
                             args.max_steps_per_epoch)
    print(f"best validation mean Dice: {log['best_mean_dice']:.4f}; checkpoint {log['best_checkpoint']}")


if __name__ == "__main__":
    main()
