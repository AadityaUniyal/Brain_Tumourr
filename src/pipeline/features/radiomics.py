"""Radiomics backends behind one interface: `extract(image, mask, spacing) -> {name: value}`.

- PyRadiomicsBackend: IBSI-aligned reference implementation. PyRadiomics did not build on
  Python 3.13 in our environment (no wheel; source build fails), so this path is UNTESTED here.
  Use it on Python <= 3.11 (e.g. a Kaggle image) if you need IBSI compliance.
- NumpyBackend: a small, documented subset implemented with numpy/scipy/scikit-image.
  It is NOT fully IBSI-compliant (no IBSI phantom validation; GLCM directions merged by averaging
  per-direction features as PyRadiomics does; first-order energy has no intensity shift; mesh-based
  surface from scikit-image marching cubes). Do not mix values from the two backends.

Discretisation (both backends): fixed bin width on the z-scored intensities,
bin = floor(x / w) - floor(min(x) / w) + 1 (the PyRadiomics formula).
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

# 13 unique 3D neighbour directions (the other 13 are their opposites; the GLCM is symmetrised).
DIRECTIONS = [
    (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1),
    (0, 1, 1), (0, 1, -1), (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
]

FIRST_ORDER_NAMES = ("mean", "median", "variance", "skewness", "kurtosis", "p10", "p90", "iqr", "range",
                     "mad", "rmad", "energy", "entropy", "uniformity")
GLCM_NAMES = ("contrast", "dissimilarity", "homogeneity", "idm", "joint_energy", "joint_entropy", "correlation")


def discretise(values: np.ndarray, bin_width: float) -> np.ndarray:
    """Fixed-bin-width discretisation to integer grey levels starting at 1."""
    return (np.floor(values / bin_width) - np.floor(values.min() / bin_width) + 1).astype(np.int64)


def first_order(values: np.ndarray, bin_width: float) -> dict[str, float]:
    """First-order statistics of the intensities inside the region."""
    v = values.astype(np.float64)
    q = discretise(v, bin_width)
    _, counts = np.unique(q, return_counts=True)
    p = counts / counts.sum()
    p10, p25, p50, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
    robust = v[(v >= p10) & (v <= p90)]
    return {
        "mean": float(v.mean()), "median": float(p50), "variance": float(v.var()),
        "skewness": float(stats.skew(v)) if v.std() > 0 else 0.0,
        "kurtosis": float(stats.kurtosis(v, fisher=False)) if v.std() > 0 else 0.0,
        "p10": float(p10), "p90": float(p90), "iqr": float(p75 - p25), "range": float(v.max() - v.min()),
        "mad": float(np.abs(v - v.mean()).mean()),
        "rmad": float(np.abs(robust - robust.mean()).mean()) if robust.size else 0.0,
        "energy": float((v ** 2).sum()),
        "entropy": float(-(p * np.log2(p)).sum()), "uniformity": float((p ** 2).sum()),
    }


def shape_features(mask: np.ndarray, spacing: Sequence[float]) -> dict[str, float]:
    """Volume (voxel count), mesh surface, sphericity and PCA axis lengths of a binary mask."""
    from skimage.measure import marching_cubes, mesh_surface_area

    sp = np.asarray(spacing, dtype=float)
    n = int(mask.sum())
    volume = n * float(np.prod(sp))
    out = {"voxel_volume_mm3": volume, "surface_area_mm2": np.nan, "sphericity": np.nan,
           "major_axis_mm": np.nan, "minor_axis_mm": np.nan, "least_axis_mm": np.nan,
           "elongation": np.nan, "flatness": np.nan}
    if n < 2:
        return out
    padded = np.pad(mask.astype(np.float32), 1)
    verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=tuple(sp))
    area = float(mesh_surface_area(verts, faces))
    out["surface_area_mm2"] = area
    out["sphericity"] = float((36 * np.pi * volume ** 2) ** (1 / 3) / area) if area > 0 else np.nan
    coords = np.argwhere(mask) * sp
    eig = np.sort(np.linalg.eigvalsh(np.cov(coords.T)))[::-1].clip(min=0)
    out["major_axis_mm"], out["minor_axis_mm"], out["least_axis_mm"] = (4 * np.sqrt(eig)).tolist()
    if eig[0] > 0:
        out["elongation"] = float(np.sqrt(eig[1] / eig[0]))
        out["flatness"] = float(np.sqrt(eig[2] / eig[0]))
    return out


def _glcm(q: np.ndarray, mask: np.ndarray, direction: tuple[int, int, int], distance: int, ng: int) -> np.ndarray:
    """Symmetric, unnormalised co-occurrence matrix for one direction (only pairs inside the mask)."""
    d = np.array(direction) * distance
    src = [slice(max(0, -k), q.shape[i] - max(0, k)) for i, k in enumerate(d)]
    dst = [slice(max(0, k), q.shape[i] - max(0, -k)) for i, k in enumerate(d)]
    a, b = q[tuple(src)], q[tuple(dst)]
    both = mask[tuple(src)] & mask[tuple(dst)]
    i, j = a[both] - 1, b[both] - 1
    m = np.bincount(i * ng + j, minlength=ng * ng).reshape(ng, ng).astype(np.float64)
    return m + m.T


def glcm_features(image: np.ndarray, mask: np.ndarray, bin_width: float, distance: int = 1) -> dict[str, float]:
    """Direction-averaged GLCM features (contrast, dissimilarity, homogeneity, idm, energy, entropy, correlation)."""
    idx = np.argwhere(mask)
    lo, hi = idx.min(0), idx.max(0) + 1
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    sub_mask = mask[box]
    sub = image[box]
    q = np.zeros(sub.shape, dtype=np.int64)
    q[sub_mask] = discretise(sub[sub_mask], bin_width)
    ng = int(q.max())
    lv = np.arange(1, ng + 1, dtype=np.float64)
    I, J = np.meshgrid(lv, lv, indexing="ij")
    per_dir = []
    for direction in DIRECTIONS:
        m = _glcm(q, sub_mask, direction, distance, ng)
        total = m.sum()
        if total == 0:
            continue
        p = m / total
        mu_i = (I * p).sum()
        sd_i = np.sqrt(((I - mu_i) ** 2 * p).sum())
        nz = p[p > 0]
        per_dir.append({
            "contrast": float(((I - J) ** 2 * p).sum()),
            "dissimilarity": float((np.abs(I - J) * p).sum()),
            "homogeneity": float((p / (1 + np.abs(I - J))).sum()),
            "idm": float((p / (1 + (I - J) ** 2)).sum()),
            "joint_energy": float((p ** 2).sum()),
            "joint_entropy": float(-(nz * np.log2(nz)).sum()),
            # symmetric GLCM: mu_j = mu_i, sd_j = sd_i; correlation = 1 for a single grey level
            "correlation": float((((I - mu_i) * (J - mu_i) * p).sum()) / sd_i ** 2) if sd_i > 0 else 1.0,
        })
    if not per_dir:
        return {k: np.nan for k in GLCM_NAMES}
    return {k: float(np.mean([d[k] for d in per_dir])) for k in per_dir[0]}


class NumpyBackend:
    """numpy/scikit-image subset (not fully IBSI-compliant; see module docstring)."""

    name = "numpy"

    def __init__(self, bin_width: float = 0.25, glcm_distance: int = 1, min_region_voxels: int = 27) -> None:
        self.bin_width = bin_width
        self.distance = glcm_distance
        self.min_voxels = min_region_voxels

    def shape(self, mask: np.ndarray, spacing: Sequence[float]) -> dict[str, float]:
        return shape_features(mask.astype(bool), spacing)

    def extract(self, image: np.ndarray, mask: np.ndarray, spacing: Sequence[float]) -> dict[str, float]:
        """First-order + GLCM features of `image` inside `mask` (NaN if the region is too small)."""
        mask = mask.astype(bool)
        if mask.sum() < self.min_voxels:
            return {**{f"firstorder_{n}": np.nan for n in FIRST_ORDER_NAMES},
                    **{f"glcm_{n}": np.nan for n in GLCM_NAMES}}
        fo = first_order(image[mask], self.bin_width)
        gl = glcm_features(image, mask, self.bin_width, self.distance)
        return {**{f"firstorder_{k}": v for k, v in fo.items()}, **{f"glcm_{k}": v for k, v in gl.items()}}


class PyRadiomicsBackend:
    """Thin wrapper around radiomics.featureextractor (UNTESTED here: PyRadiomics does not build on 3.13)."""

    name = "pyradiomics"

    def __init__(self, bin_width: float = 0.25, min_region_voxels: int = 27, **_: Any) -> None:
        import SimpleITK as sitk  # noqa: F401
        from radiomics import featureextractor

        settings = {"binWidth": bin_width, "force2D": False, "label": 1}
        self.ex = featureextractor.RadiomicsFeatureExtractor(**settings)
        self.ex.disableAllFeatures()
        self.ex.enableFeatureClassByName("firstorder")
        self.ex.enableFeatureClassByName("glcm")
        self.min_voxels = min_region_voxels

    @staticmethod
    def _to_sitk(arr: np.ndarray, spacing: Sequence[float]):
        import SimpleITK as sitk

        img = sitk.GetImageFromArray(np.transpose(arr, (2, 1, 0)))  # numpy (x,y,z) -> sitk (z,y,x)
        img.SetSpacing(tuple(float(s) for s in spacing))
        return img

    def shape(self, mask: np.ndarray, spacing: Sequence[float]) -> dict[str, float]:
        return shape_features(mask.astype(bool), spacing)

    def extract(self, image: np.ndarray, mask: np.ndarray, spacing: Sequence[float]) -> dict[str, float]:
        if mask.sum() < self.min_voxels:
            return {}
        res = self.ex.execute(self._to_sitk(image.astype(np.float32), spacing),
                              self._to_sitk(mask.astype(np.uint8), spacing))
        out = {}
        for k, v in res.items():
            if k.startswith("original_"):
                _, family, name = k.split("_", 2)
                out[f"{family}_{name}"] = float(v)
        return out


def make_backend(cfg: Mapping[str, Any]):
    """Pick a backend from the `features` config: auto -> PyRadiomics if importable, else numpy."""
    kind = cfg.get("backend", "auto")
    kwargs = dict(bin_width=float(cfg.get("bin_width", 0.25)), min_region_voxels=int(cfg.get("min_region_voxels", 27)))
    if kind in ("auto", "pyradiomics"):
        try:
            return PyRadiomicsBackend(**kwargs)
        except ImportError:
            if kind == "pyradiomics":
                raise
    return NumpyBackend(glcm_distance=int(cfg.get("glcm_distance", 1)), **kwargs)
