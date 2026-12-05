"""Preprocessing: canonical orientation, 1 mm resampling, brain crop, per-sequence z-score.

Assumptions (check for each dataset):
- The four sequences of a subject are already co-registered on the same voxel grid and skull-stripped
  (true for the BraTS-style releases; VERIFY for UCSF-PDGM, which also ships a brain mask).
- The brain mask is the union of non-zero voxels over the sequences (holes filled), unless a mask
  array is given.
- Resampling uses the voxel sizes from the header after reorientation to the closest canonical (RAS+)
  orientation; oblique acquisitions keep their obliqueness (no rotation is removed).
- Images: trilinear (order 1). Segmentation/mask: nearest neighbour (order 0).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import nibabel as nib
import numpy as np
from scipy import ndimage

from .manifest import SEQUENCES


@dataclass
class Case:
    """A preprocessed subject. image: (C, X, Y, Z) float32 in RAS+ voxel order."""

    subject_id: str
    image: np.ndarray
    brain_mask: np.ndarray
    affine: np.ndarray
    spacing: tuple[float, float, float]
    seg: np.ndarray | None = None
    sequences: tuple[str, ...] = SEQUENCES


def load_canonical(path: str | Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Load a NIfTI, reorient to closest RAS+, return (data, affine, voxel spacing)."""
    img = nib.as_closest_canonical(nib.load(str(path)))
    data = np.asarray(img.dataobj)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"{path}: expected a 3D volume, got shape {data.shape}")
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    return data, img.affine.copy(), spacing  # type: ignore[return-value]


def resample(volume: np.ndarray, spacing: Sequence[float], target: Sequence[float], order: int) -> np.ndarray:
    """Resample a 3D array from `spacing` to `target` mm with scipy zoom."""
    factors = [s / t for s, t in zip(spacing, target)]
    if np.allclose(factors, 1.0):
        return volume.copy()
    return ndimage.zoom(volume, factors, order=order, mode="nearest", grid_mode=False)


def brain_mask_from_images(images: np.ndarray) -> np.ndarray:
    """Union of non-zero voxels across channels, holes filled. images: (C, X, Y, Z)."""
    mask = np.any(np.abs(images) > 1e-6, axis=0)
    return ndimage.binary_fill_holes(mask)


def bbox(mask: np.ndarray, margin: int = 0) -> tuple[slice, ...]:
    """Bounding box slices of a non-empty mask, padded by margin and clipped to the array."""
    idx = np.argwhere(mask)
    if idx.size == 0:
        raise ValueError("empty brain mask")
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + 1 + margin, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def zscore_in_mask(images: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-channel z-score using brain voxels only; voxels outside the mask set to 0."""
    out = np.zeros_like(images, dtype=np.float32)
    for c in range(images.shape[0]):
        vals = images[c][mask]
        mu, sd = float(vals.mean()), float(vals.std())
        out[c] = np.where(mask, (images[c] - mu) / (sd if sd > 1e-8 else 1.0), 0.0)
    return out


def map_seg_labels(seg: np.ndarray, label_map: Mapping[int, int]) -> np.ndarray:
    """Map source labels to the internal convention (1 NCR, 2 oedema, 3 enhancing). Unknown -> error."""
    seg = np.asarray(seg).astype(np.int64)
    unknown = set(np.unique(seg).tolist()) - {int(k) for k in label_map}
    if unknown:
        raise ValueError(f"segmentation has unmapped labels {sorted(unknown)}")
    out = np.zeros(seg.shape, dtype=np.uint8)
    for src, dst in label_map.items():
        out[seg == int(src)] = int(dst)
    return out


def preprocess_arrays(
    subject_id: str,
    images: np.ndarray,
    affine: np.ndarray,
    spacing: Sequence[float],
    seg: np.ndarray | None = None,
    target_spacing: Sequence[float] = (1.0, 1.0, 1.0),
    margin: int = 4,
    brain_mask: np.ndarray | None = None,
) -> Case:
    """Core preprocessing on in-memory arrays (images (C,X,Y,Z), canonical orientation)."""
    images = np.stack([resample(ch.astype(np.float32), spacing, target_spacing, 1) for ch in images])
    if brain_mask is not None:
        brain_mask = resample(brain_mask.astype(np.uint8), spacing, target_spacing, 0) > 0
    else:
        brain_mask = brain_mask_from_images(images)
    if seg is not None:
        seg = resample(seg.astype(np.uint8), spacing, target_spacing, 0).astype(np.uint8)
    box = bbox(brain_mask, margin)
    images = images[(slice(None), *box)]
    brain_mask = brain_mask[box]
    if seg is not None:
        seg = seg[box]
    scale = np.diag([t / s for s, t in zip(spacing, target_spacing)] + [1.0])
    new_affine = affine @ scale
    offset = np.array([b.start for b in box] + [1.0])
    new_affine[:3, 3] = (new_affine @ offset)[:3]
    return Case(
        subject_id=subject_id,
        image=zscore_in_mask(images, brain_mask),
        brain_mask=brain_mask.astype(np.uint8),
        affine=new_affine,
        spacing=tuple(float(t) for t in target_spacing),  # type: ignore[arg-type]
        seg=seg,
    )


def preprocess_subject(
    row: Mapping[str, object],
    label_map: Mapping[int, int] | None = None,
    target_spacing: Sequence[float] = (1.0, 1.0, 1.0),
    margin: int = 4,
) -> Case:
    """Load the four sequences (+ seg if present) of a manifest row and preprocess them."""
    vols, affine, spacing = [], None, None
    for seq in SEQUENCES:
        data, aff, sp = load_canonical(str(row[seq]))
        if affine is None:
            affine, spacing, shape = aff, sp, data.shape
        elif data.shape != shape or not np.allclose(aff, affine, atol=1e-3):
            raise ValueError(f"{row['subject_id']}: {seq} is not on the same grid as {SEQUENCES[0]}")
        vols.append(data)
    seg = None
    seg_path = row.get("seg")
    if isinstance(seg_path, str) and seg_path and Path(seg_path).exists():
        seg_raw, seg_aff, _ = load_canonical(seg_path)
        if seg_raw.shape != shape:
            raise ValueError(f"{row['subject_id']}: segmentation grid differs from images")
        seg = map_seg_labels(np.rint(seg_raw), label_map or {0: 0, 1: 1, 2: 2, 4: 3})
    return preprocess_arrays(str(row["subject_id"]), np.stack(vols), affine, spacing, seg,  # type: ignore[arg-type]
                             target_spacing, margin)


def save_case(case: Case, out_dir: str | Path, write_nifti: bool = False) -> Path:
    """Write <out_dir>/<subject_id>.npz (compressed); optionally NIfTI files in <out_dir>/<subject_id>/."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{case.subject_id}.npz"
    arrays = dict(image=case.image.astype(np.float32), brain_mask=case.brain_mask.astype(np.uint8),
                  affine=case.affine, spacing=np.array(case.spacing), subject_id=np.array(case.subject_id),
                  sequences=np.array(case.sequences))
    if case.seg is not None:
        arrays["seg"] = case.seg.astype(np.uint8)
    np.savez_compressed(path, **arrays)
    if write_nifti:
        sub = out_dir / case.subject_id
        sub.mkdir(exist_ok=True)
        for i, seq in enumerate(case.sequences):
            save_nifti(case.image[i], case.affine, sub / f"{seq}.nii.gz")
        if case.seg is not None:
            save_nifti(case.seg, case.affine, sub / "seg.nii.gz")
    return path


def load_case(path: str | Path) -> Case:
    """Read a case written by save_case."""
    with np.load(path, allow_pickle=False) as z:
        return Case(
            subject_id=str(z["subject_id"]),
            image=z["image"],
            brain_mask=z["brain_mask"],
            affine=z["affine"],
            spacing=tuple(float(s) for s in z["spacing"]),  # type: ignore[arg-type]
            seg=z["seg"] if "seg" in z.files else None,
            sequences=tuple(str(s) for s in z["sequences"]),
        )


def save_nifti(array: np.ndarray, affine: np.ndarray, path: str | Path) -> Path:
    """Write a 3D array as NIfTI (uint8 kept for label maps, else float32)."""
    data = array if array.dtype == np.uint8 else array.astype(np.float32)
    img = nib.Nifti1Image(data, affine)
    img.header.set_xyzt_units("mm")
    nib.save(img, str(path))
    return Path(path)
