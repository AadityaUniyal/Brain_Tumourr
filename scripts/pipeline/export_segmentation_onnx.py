"""Export a SegResNet checkpoint to ONNX and verify torch/ONNX parity on a random volume.

Example:
  python scripts/pipeline/export_segmentation_onnx.py --checkpoint runs/seg/segresnet_best.pt --out models/pipeline/segresnet.onnx
Writes <out>.json with the sha256, roi and parity numbers (fails if parity exceeds --tolerance).
"""
from __future__ import annotations

import argparse

import numpy as np

import _common
from src.pipeline.segmentation.export import export_onnx, parity_check, sha256_file
from src.pipeline.segmentation.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tolerance", type=float, default=1e-3)
    args = ap.parse_args()

    model, cfg = load_checkpoint(args.checkpoint)
    roi = [int(r) for r in cfg["roi_size"]]
    path = export_onnx(model, args.out, roi)
    rng = np.random.default_rng(0)
    image = rng.normal(size=(4, *[r + r // 4 for r in roi])).astype(np.float32)
    parity = parity_check(model, path, image, roi, float(cfg.get("sw_overlap", 0.5)))
    meta = {"onnx": str(path), "sha256": sha256_file(path), "roi_size": roi, "in_channels": 4,
            "inputs": ["t1", "t1ce", "t2", "flair"], "outputs": ["ET", "TC", "WT"], "parity": parity,
            "sw_overlap": cfg.get("sw_overlap", 0.5), "threshold": cfg.get("threshold", 0.5)}
    _common.dump(meta, f"{args.out}.json")
    print(meta)
    if max(parity.values()) > args.tolerance:
        raise SystemExit(f"parity check failed: {parity}")


if __name__ == "__main__":
    main()
