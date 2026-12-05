"""Write a small FAKE dataset (BraTS2021 / UCSF-PDGM / TCGA layouts) for an end-to-end CLI smoke run.

Example:
  python scripts/pipeline/make_synthetic_dataset.py --out C:/tmp/sulcus_synth

Everything is random. Use it only to check that the commands run; never report numbers from it.
"""
from __future__ import annotations

import argparse

import _common  # noqa: F401
from src.pipeline.config import load_layouts
from src.pipeline.data.synthetic import write_synthetic_layouts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-brats", type=int, default=6)
    ap.add_argument("--n-ucsf", type=int, default=24)
    ap.add_argument("--n-tcga", type=int, default=8)
    args = ap.parse_args()
    paths = write_synthetic_layouts(args.out, load_layouts(), args.n_brats, args.n_ucsf, args.n_tcga)
    for k, v in paths.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
