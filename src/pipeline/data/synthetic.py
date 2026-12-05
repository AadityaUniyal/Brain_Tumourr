"""Synthetic volumes for tests and smoke runs. NOT a model of real MRI; only exercises the code paths.

A subject is an ellipsoidal "brain" with a spherical tumour: necrotic core (1) inside an enhancing
rim (3) inside oedema (2). Each sequence gives each region a different mean intensity plus noise.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from .manifest import SEQUENCES

# Mean intensity per region (background, brain, NCR, oedema, enhancing) for t1, t1ce, t2, flair.
_MEANS = {
    "t1": (0, 100, 60, 80, 90),
    "t1ce": (0, 100, 50, 85, 220),
    "t2": (0, 100, 200, 170, 140),
    "flair": (0, 100, 120, 210, 150),
}


def make_subject(
    shape: tuple[int, int, int] = (48, 48, 40),
    center: tuple[float, float, float] | None = None,
    radius: float = 8.0,
    rng: np.random.Generator | None = None,
    noise: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (images (4, X, Y, Z) float32, seg (X, Y, Z) uint8 with labels 1/2/3)."""
    rng = rng or np.random.default_rng(0)
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"))
    mid = np.array(shape, dtype=float)[:, None, None, None] / 2.0
    semi = np.array(shape, dtype=float)[:, None, None, None] * 0.42
    brain = (((grid - mid) / semi) ** 2).sum(0) <= 1.0
    c = np.array(center if center is not None else np.array(shape) / 2 + np.array([4, 0, 0]), dtype=float)
    dist = np.sqrt(((grid - c[:, None, None, None]) ** 2).sum(0))
    seg = np.zeros(shape, dtype=np.uint8)
    seg[(dist <= radius) & brain] = 2
    seg[(dist <= 0.6 * radius) & brain] = 3
    seg[(dist <= 0.35 * radius) & brain] = 1
    region = np.where(brain, 1, 0)
    region = np.where(seg == 1, 2, region)
    region = np.where(seg == 2, 3, region)
    region = np.where(seg == 3, 4, region)
    images = []
    for seq in SEQUENCES:
        means = np.array(_MEANS[seq], dtype=np.float32)
        vol = means[region] + rng.normal(0, noise, shape).astype(np.float32)
        images.append(np.where(brain, vol, 0.0).astype(np.float32))
    return np.stack(images), seg


def write_brats_like_subject(root: Path, sid: str, seed: int = 0, shape=(40, 40, 32),
                             spacing=(1.0, 1.0, 1.0), suffixes: dict[str, str] | None = None) -> Path:
    """Write one subject folder with BraTS-style file names (label 4 = enhancing, as in BraTS 2021)."""
    suffixes = suffixes or {"t1": "t1", "t1ce": "t1ce", "t2": "t2", "flair": "flair", "seg": "seg"}
    images, seg = make_subject(shape, radius=6.0, rng=np.random.default_rng(seed))
    seg_brats = seg.copy()
    seg_brats[seg == 3] = 4
    folder = root / sid
    folder.mkdir(parents=True, exist_ok=True)
    affine = np.diag(list(spacing) + [1.0])
    for i, seq in enumerate(SEQUENCES):
        nib.save(nib.Nifti1Image(images[i], affine), str(folder / f"{sid}_{suffixes[seq]}.nii.gz"))
    nib.save(nib.Nifti1Image(seg_brats, affine), str(folder / f"{sid}_{suffixes['seg']}.nii.gz"))
    return folder


def write_synthetic_layouts(root: Path, layouts: dict, n_brats: int = 6, n_ucsf: int = 24, n_tcga: int = 8,
                            shape=(48, 48, 40), seed: int = 0) -> dict[str, Path]:
    """Write fake BraTS2021 / UCSF-PDGM / TCGA folders that follow the configured layouts, plus label
    tables and a BraTS->TCGA mapping (BraTS subject 0 = TCGA subject 0) for an end-to-end CLI smoke run.
    Labels are random: nothing learned from this data means anything."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    root = Path(root)
    out: dict[str, Path] = {}

    def write(folder: Path, sid: str, files: dict, s: int) -> None:
        images, seg = make_subject(shape, radius=float(rng.uniform(5, 9)), rng=np.random.default_rng(s),
                                   center=tuple(np.array(shape) / 2 + rng.uniform(-6, 6, 3)))
        seg_src = seg.copy()
        seg_src[seg == 3] = 4  # BraTS 2021 style enhancing label
        folder.mkdir(parents=True, exist_ok=True)
        for i, seq in enumerate(SEQUENCES):
            name = files[seq].format(sid=sid).replace("*", "_1999.01.01")
            nib.save(nib.Nifti1Image(images[i], np.eye(4)), str(folder / name))
        nib.save(nib.Nifti1Image(seg_src, np.eye(4)), str(folder / files["seg"].format(sid=sid).replace("*", "_1999.01.01")))

    b = layouts["brats2021"]
    brats_ids = [f"BraTS2021_{i:05d}" for i in range(n_brats)]
    for i, sid in enumerate(brats_ids):
        write(root / "brats" / sid, sid, b["files"], 1000 + i)
    out["brats2021"] = root / "brats"

    u = layouts["ucsf_pdgm"]
    ucsf_ids = [f"UCSF-PDGM-{i + 1:04d}" for i in range(n_ucsf)]
    for i, sid in enumerate(ucsf_ids):
        write(root / "ucsf" / f"{sid}_nifti", sid, u["files"], 2000 + i)
    c = u["columns"]
    idh = rng.choice(["mutant", "wildtype", ""], n_ucsf, p=[0.4, 0.5, 0.1])
    pd.DataFrame({c["subject_id"]: [f"UCSF-PDGM-{i + 1:03d}" for i in range(n_ucsf)],
                  c["age"]: rng.integers(20, 85, n_ucsf), c["sex"]: rng.choice(["M", "F"], n_ucsf), c["idh"]: idh,
                  c["codel_1p19q"]: np.where(idh == "mutant", rng.choice(["co-deleted", "intact"], n_ucsf), ""),
                  c["mgmt"]: rng.choice(["positive", "negative"], n_ucsf), c["os"]: rng.integers(60, 3000, n_ucsf),
                  c["deceased"]: rng.integers(0, 2, n_ucsf)}).to_csv(root / "ucsf" / u["metadata_csv"], index=False)
    out["ucsf_pdgm"] = root / "ucsf"

    t = layouts["tcga"]
    sites = ["02", "06", "HT", "DU"]
    tcga_ids = [f"TCGA-{sites[i % 4]}-{i:04d}" for i in range(n_tcga)]
    for i, sid in enumerate(tcga_ids):
        write(root / "tcga" / sid, sid, t["files"], 3000 + i)
    c = t["columns"]
    idh_t = rng.choice(["Mutant", "WT"], n_tcga)
    pd.DataFrame({c["patient_id"]: tcga_ids, c["age"]: rng.integers(20, 85, n_tcga), c["sex"]: rng.choice(["Male", "Female"], n_tcga),
                  c["idh"]: idh_t, c["codel_1p19q"]: np.where(idh_t == "Mutant", rng.choice(["codel", "non-codel"], n_tcga), ""),
                  c["mgmt"]: rng.choice(["Methylated", "Unmethylated"], n_tcga),
                  c["os"]: rng.uniform(2, 100, n_tcga).round(1),
                  c["os_status"]: rng.choice(["1:DECEASED", "0:LIVING"], n_tcga)}).to_csv(root / "tcga" / t["clinical_tsv"], sep="\t", index=False)
    out["tcga"] = root / "tcga"

    mapping = root / "brats_to_tcga.csv"
    pd.DataFrame({"brats_id": [brats_ids[0]], "tcga_id": [tcga_ids[0]]}).to_csv(mapping, index=False)
    out["mapping_brats_tcga"] = mapping
    return out
