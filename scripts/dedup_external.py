"""Remove every image of an external 2D dataset that is, or is probably next to, a Figshare slice.

The Kaggle "Brain Tumor MRI Dataset" (Nickparvar, version 2, CC BY 4.0) combines Figshare (our training and test
data), SARTAJ and Br35H. A Figshare slice in the external set is one of our own training or test slices under
another name, and a neighbouring slice of a Figshare patient leaks that patient. Both are removed before any
external evaluation, in two stages.

Stage 1, whole-image copies. Each image is min-max normalised and INTER_AREA-resized like serving, shrunk to 64x64,
z-scored, and compared by Pearson correlation with every Figshare slice in all 8 orientations (4 rotations x
mirror). The orientations matter: the Figshare images in this Kaggle set are stored rotated 270 degrees or
transposed (the usual result of reading the MATLAB v7.3 files with h5py without transposing back), and many slices
appear in both orientations. A first version that tried only the original and its mirror found no copies at all.
- r >= 0.99 is a copy: a Figshare slice re-saved as JPEG with a gamma change stays >= 0.99, two different slices
  of one patient stay below.
- r >= 0.95 is also excluded: different Figshare patients rarely get that close, so it is most likely a neighbouring
  slice of the same patient.

Stage 2, re-cropped copies. Whole-image correlation misses copies that were cropped to the head or zoomed: by eye,
pairs at r = 0.8 were still the same slice. For every image stage 1 did not flag, the Figshare slices it most
resembles (top 4 by whole-image and by head-cropped signature, any orientation) are warped onto it with an ECC
affine alignment, and correlated again over the overlap.
- aligned r >= 0.95 is excluded. Measured on Figshare: re-cropped, rescaled, re-oriented JPEG copies all align at
  >= 0.98 and are matched to the right slice; the external images leave a gap below that (stored as
  "threshold_evidence" and drawn in reports/figures/external_dedup_pairs.png). Different Figshare patients can align
  above 0.95 because they share one scanner and protocol, so the cut-off may drop a few genuine external images:
  that costs sample size, not validity.

Same-patient slices that are not in Figshare cannot be found without patient IDs; that limit is stated in the
results. Copies inside the external set itself (the same image twice in any orientation, stage-1 r >= 0.99) are
collapsed so no image counts twice. The zip is read in place and never extracted.

    python scripts/dedup_external.py --zip data/external/archive.zip     # about 30 minutes on a laptop CPU
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CACHE_256 = ROOT / "data/processed/slices_256.npz"
SPLITS_CSV = ROOT / "data/splits/patient_stratified_5folds.csv"
OUT_JSON = ROOT / "reports/metrics/external/kaggle_v2_dedup.json"
OUT_CSV = ROOT / "reports/metrics/external/kaggle_v2_manifest.csv"
OUT_FIG = ROOT / "reports/figures/external_dedup_pairs.png"

GRID = 64           # stage-1 signature size
ALIGN = 128         # stage-2 alignment size
TOP_K = 4           # stage-2 candidates per signature kind
COPY_R = 0.99       # stage 1: same image
NEAR_R = 0.95       # stage 1: same image or, most likely, another slice of the same Figshare patient
ALIGNED_R = 0.95    # stage 2: re-cropped copy
CLASS_DIRS = {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary", "notumor": "No tumour"}
FIGSHARE_NAMES = {0: "Meningioma", 1: "Glioma", 2: "Pituitary"}
IMAGE_RE = re.compile(r"(?:^|/)(Training|Testing)/(glioma|meningioma|pituitary|notumor)/[^/]+\.(?:jpe?g|png)$", re.I)
THREADS = max(1, (os.cpu_count() or 2) - 1)

# The 8 orientations of an image. Each acts on the last two axes, so it applies to one image or a stack.
ORIENTATIONS = {
    "identity": lambda a: a,
    "mirror": lambda a: a[..., :, ::-1],
    "flip_ud": lambda a: a[..., ::-1, :],
    "rot180": lambda a: a[..., ::-1, ::-1],
    "rot90": lambda a: np.rot90(a, 1, axes=(-2, -1)),
    "rot270": lambda a: np.rot90(a, 3, axes=(-2, -1)),
    "transpose": lambda a: np.swapaxes(a, -2, -1),
    "anti_transpose": lambda a: np.rot90(np.swapaxes(a, -2, -1), 2, axes=(-2, -1)),
}


# ------------------------------------------------------------------------------------------------ primitives
def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def signature(img01: np.ndarray) -> np.ndarray:
    """64x64, zero mean, unit norm: the dot product of two signatures is their Pearson correlation."""
    small = cv2.resize(img01.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA).ravel()
    small = small - small.mean()
    n = np.linalg.norm(small)
    return (small / n if n > 1e-8 else small).astype(np.float32)


def oriented(sig: np.ndarray, name: str) -> np.ndarray:
    """A stack of signatures (N, 64*64) in another orientation. Mean and norm do not change."""
    grid = sig.reshape(-1, GRID, GRID)
    return np.ascontiguousarray(ORIENTATIONS[name](grid)).reshape(len(sig), -1)


def head_crop(img01: np.ndarray) -> np.ndarray:
    """Crop to the bounding box of the largest bright region (the head), which removes margins."""
    m = (cv2.GaussianBlur(img01.astype(np.float32), (0, 0), 2) > 0.1).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h = stats[k, :4]
        if w >= 16 and h >= 16:
            return img01[y:y + h, x:x + w]
    return img01


def aligned_r(a: np.ndarray, b: np.ndarray) -> float:
    """Warp b onto a (both ALIGN x ALIGN) with an ECC affine fit; Pearson r over the overlap."""
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
        _, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_AFFINE, criteria, None, 5)
    except cv2.error:
        pass  # no convergence: score the unwarped pair
    flags = cv2.WARP_INVERSE_MAP
    bw = cv2.warpAffine(b, warp, (ALIGN, ALIGN), flags=cv2.INTER_LINEAR + flags)
    overlap = cv2.warpAffine(np.ones_like(b), warp, (ALIGN, ALIGN), flags=cv2.INTER_NEAREST + flags) > 0.5
    if overlap.sum() < 0.5 * ALIGN * ALIGN:
        return -1.0
    x, y = a[overlap] - a[overlap].mean(), bw[overlap] - bw[overlap].mean()
    den = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 1e-8 else -1.0


def describe(img01: np.ndarray) -> dict:
    crop = head_crop(img01)
    return {
        "full": signature(img01), "crop": signature(crop),
        "a_full": cv2.resize(img01, (ALIGN, ALIGN), interpolation=cv2.INTER_AREA).astype(np.float32),
        "a_crop": cv2.resize(crop, (ALIGN, ALIGN), interpolation=cv2.INTER_AREA).astype(np.float32),
    }


class AlignedMatcher:
    """Stage 2: shortlist Figshare slices by signature, then score each by ECC-aligned correlation."""

    def __init__(self, imgs: np.ndarray):
        d = [describe(im) for im in imgs]
        self.n = len(d)
        self.sig = {k: {o: oriented(np.stack([x[k] for x in d]), o) for o in ORIENTATIONS} for k in ("full", "crop")}
        self.aligned = {k: np.stack([x[k] for x in d]) for k in ("a_full", "a_crop")}

    def best(self, q: dict, exclude: np.ndarray | None = None):
        shortlist = set()
        for kind in ("full", "crop"):
            best = np.full(self.n, -2.0, np.float32)
            how = np.empty(self.n, object)
            for o, m in self.sig[kind].items():
                c = m @ q[kind]
                better = c > best
                best[better], how[better] = c[better], o
            if exclude is not None:
                best[exclude] = -2.0
            shortlist.update((int(j), how[j]) for j in np.argsort(-best)[:TOP_K])
        out = (-1.0, -1, "")
        for j, o in shortlist:
            for kind in ("a_full", "a_crop"):
                r = aligned_r(q[kind], np.ascontiguousarray(ORIENTATIONS[o](self.aligned[kind][j])))
                if r > out[0]:
                    out = (r, j, o)
        return out


def best_match(query: np.ndarray, ref: np.ndarray):
    """Stage 1: for each query, the highest whole-image correlation with any reference in any orientation."""
    best = np.full(len(query), -2.0, np.float32)
    idx = np.zeros(len(query), np.int64)
    how = np.empty(len(query), object)
    for name in ORIENTATIONS:
        c = query @ oriented(ref, name).T
        j = c.argmax(1)
        v = c[np.arange(len(query)), j]
        better = v > best
        best[better], idx[better], how[better] = v[better], j[better], name
    return best, idx, how


def degraded_copy(img: np.ndarray, rng: np.random.Generator, recrop: bool) -> np.ndarray:
    """A Figshare slice as a careless export might store it: JPEG, gamma, and optionally re-cropped and turned."""
    c = img
    if recrop:
        c = head_crop(img)
        pad = rng.integers(0, 12, 4)
        c = np.pad(c, ((pad[0], pad[1]), (pad[2], pad[3])))
        c = cv2.resize(c, (int(300 * rng.uniform(0.9, 1.1)), 300), interpolation=cv2.INTER_AREA)
        c = ORIENTATIONS[list(ORIENTATIONS)[rng.integers(0, 8)]](c)
    else:
        c = cv2.resize(c, (512, 512), interpolation=cv2.INTER_CUBIC)
    u8 = (np.clip(c, 0, 1) ** rng.uniform(0.75, 1.3) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(u8)).save(buf, "JPEG", quality=75)
    return minmax(np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("L"), np.float32))


# ------------------------------------------------------------------------------------------------ data
def read_image(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(zf.read(name))).convert("L"), dtype=np.float32)


def load_external(zip_path: Path):
    rows, sigs, thumbs = [], [], []
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(n for n in zf.namelist() if IMAGE_RE.search(n))
        for i, name in enumerate(names):
            m = IMAGE_RE.search(name)
            img = read_image(zf, name)
            img01 = minmax(img)
            sigs.append(signature(img01))
            thumbs.append(cv2.resize(img01, (128, 128), interpolation=cv2.INTER_AREA))
            rows.append({"path": name, "split": m.group(1), "label": CLASS_DIRS[m.group(2).lower()],
                         "height": img.shape[0], "width": img.shape[1]})
            if i % 1000 == 0:
                print(f"  read {i}/{len(names)}", flush=True)
    return pd.DataFrame(rows), np.stack(sigs), np.stack(thumbs)


def load_figshare():
    z = np.load(CACHE_256)
    df = pd.read_csv(SPLITS_CSV)
    if not (z["files"] == df["file_name"].to_numpy()).all():
        raise SystemExit("slices_256.npz is out of step with the split CSV; rebuild it with train_slice_gpu.py")
    return df, z["labels"], z["images"].astype(np.float32)


# ------------------------------------------------------------------------------------------------ evidence
def pct(v, q=(50, 99, 99.9, 100)) -> list:
    return np.round(np.percentile(np.asarray(v, dtype=np.float64), q), 4).tolist()


def threshold_evidence(df, imgs, sig, matcher: AlignedMatcher) -> dict:
    """How alike genuinely different Figshare slices get, and how alike degraded copies stay, in both stages."""
    rng = np.random.default_rng(0)
    pid = df["patient_id"].to_numpy()
    c = np.full((len(sig), len(sig)), -2.0, np.float32)
    for name in ORIENTATIONS:
        np.maximum(c, sig @ oriented(sig, name).T, out=c)
    np.fill_diagonal(c, -2)
    same = pid[:, None] == pid[None, :]
    same_best = np.where(same, c, -2).max(1)
    stage1_copy = [float(signature(degraded_copy(imgs[k], rng, False)) @ sig[k]) for k in range(0, len(imgs), 25)]

    t0 = time.time()
    sample = np.arange(0, len(imgs), 4)

    def other_patient(i):
        return matcher.best(describe(imgs[i]), exclude=(pid == pid[i]))[0]

    def recropped(k):
        r, j, _ = matcher.best(describe(degraded_copy(imgs[k], np.random.default_rng(k), True)))
        return r, j == k

    with ThreadPoolExecutor(THREADS) as ex:
        other = list(ex.map(other_patient, sample))
        copies = list(ex.map(recropped, range(0, len(imgs), 25)))
    print(f"  stage-2 calibration {time.time() - t0:.0f}s", flush=True)
    return {
        "stage1": {
            "orientations_compared": len(ORIENTATIONS),
            "different_slice_same_patient_max_r_p50_p99_p999_max": pct(same_best[same_best > -2]),
            "different_patient_max_r_p50_p99_p999_max": pct(np.where(~same, c, -2).max(1)),
            "jpeg_gamma_copy_min_r": round(min(stage1_copy), 4),
            "copies_tested": len(stage1_copy),
        },
        "stage2": {
            "different_patient_aligned_r_p50_p99_p999_max": pct(other),
            "different_patient_slices_tested": int(len(sample)),
            "recropped_copy_aligned_r_min_p5": [round(min(r for r, _ in copies), 4),
                                                round(float(np.percentile([r for r, _ in copies], 5)), 4)],
            "recropped_copy_matched_right_slice": round(float(np.mean([ok for _, ok in copies])), 4),
            "copies_tested": len(copies),
        },
    }


def pair_sheet(pairs, path: Path, title: str):
    """Rows of (external | matched Figshare slice, turned to match) thumbnails, for checking cut-offs by eye."""
    cols, t, gap, label_h, title_h = 4, 128, 12, 18, 40
    rows = int(np.ceil(len(pairs) / cols))
    sheet = np.full((title_h + rows * (t + label_h + gap), cols * (2 * t + gap) + gap), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for line, text in enumerate(title.split("\n")):
        cv2.putText(sheet, text, (gap, 16 + 16 * line), font, 0.42, 0, 1, cv2.LINE_AA)
    for k, (ext_img, fig_img, caption) in enumerate(pairs):
        r, c = divmod(k, cols)
        y = title_h + r * (t + label_h + gap) + label_h
        x = gap + c * (2 * t + gap)
        for dx, im in ((0, ext_img), (t, fig_img)):
            small = cv2.resize(np.ascontiguousarray(im), (t, t), interpolation=cv2.INTER_AREA)
            sheet[y:y + t, x + dx:x + dx + t] = (np.clip(small, 0, 1) * 255).astype(np.uint8)
        cv2.putText(sheet, caption, (x + 2, y - 5), font, 0.38, 0, 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)


def collapse_internal_copies(sig: np.ndarray, threshold: float) -> np.ndarray:
    """Union-find over pairs with r >= threshold in any orientation; returns each image's group root."""
    parent = np.arange(len(sig))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    variants = [oriented(sig, name) for name in ORIENTATIONS]
    for start in range(0, len(sig), 1024):
        block = sig[start:start + 1024]
        hit = np.zeros((len(block), len(sig)), bool)
        for v in variants:
            hit |= block @ v.T >= threshold
        for i, j in zip(*np.nonzero(hit)):
            i += start
            if i < j:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(len(sig))])


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=ROOT / "data/external/archive.zip")
    args = ap.parse_args()
    cv2.setNumThreads(1)  # parallelism comes from the thread pool; OpenCV releases the GIL

    print("Reading Figshare slices ...", flush=True)
    fdf, flabels, fimgs = load_figshare()
    f_sig = np.stack([signature(im) for im in fimgs])
    matcher = AlignedMatcher(fimgs)
    print("Measuring thresholds on Figshare ...", flush=True)
    evidence = threshold_evidence(fdf, fimgs, f_sig, matcher)
    print(json.dumps(evidence, indent=2))
    print("Reading external images ...", flush=True)
    ext, e_sig, e_thumbs = load_external(args.zip)
    print(f"  {len(ext)} images", flush=True)

    # Stage 1: whole-image copies.
    corr, idx, how = best_match(e_sig, f_sig)
    hist, edges = np.histogram(corr, bins=np.arange(0.5, 1.0001, 0.01))
    print("\nStage 1: max correlation with any Figshare slice, any orientation (images per bin):")
    for h, lo in zip(hist, edges[:-1]):
        if h:
            print(f"  {lo:.2f}-{lo + 0.01:.2f}  {h:5d}  {'#' * min(80, int(np.ceil(h / 25)))}")
    ext["figshare_r"] = corr.round(4)

    # Stage 2: re-cropped copies, for everything stage 1 did not call a copy.
    todo = np.flatnonzero(corr < COPY_R)
    print(f"\nStage 2: aligning {len(todo)} images against their closest Figshare slices ...", flush=True)
    zf = zipfile.ZipFile(args.zip)
    t0 = time.time()

    def stage2(i):
        return matcher.best(describe(minmax(read_image(zf, ext.at[i, "path"]))))

    aligned = np.full(len(ext), np.nan)
    a_idx = np.full(len(ext), -1)
    a_how = np.empty(len(ext), object)
    with ThreadPoolExecutor(THREADS) as ex:
        for n, (i, (r, j, o)) in enumerate(zip(todo, ex.map(stage2, todo))):
            aligned[i], a_idx[i], a_how[i] = r, j, o
            if n % 300 == 0:
                print(f"  {n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    ext["aligned_r"] = np.round(aligned, 4)

    is_copy = corr >= COPY_R
    is_aligned = ~is_copy & (np.nan_to_num(aligned, nan=-1) >= ALIGNED_R)
    is_near = ~is_copy & ~is_aligned & (corr >= NEAR_R)
    ext["figshare_match"] = np.select([is_copy, is_aligned, is_near], ["copy", "recropped", "near"], "")
    matched = is_copy | is_aligned | is_near
    j = np.where(is_aligned, a_idx, idx)
    o = np.where(is_aligned, a_how, how)
    ext["figshare_file"] = np.where(matched, fdf["file_name"].to_numpy()[j], "")
    ext["figshare_patient"] = np.where(matched, fdf["patient_id"].to_numpy()[j].astype(str), "")
    ext["figshare_split"] = np.where(matched, fdf["split"].to_numpy()[j], "")
    ext["figshare_label"] = np.where(matched, np.array([FIGSHARE_NAMES[int(flabels[k])] for k in j]), "")
    ext["figshare_orientation"] = np.where(matched, o, "")

    rest = np.flatnonzero(~matched)
    root = collapse_internal_copies(e_sig[rest], COPY_R)
    ext["internal_copy_of"] = ""
    ext["keep"] = False
    conflicting = 0
    for k, i in enumerate(rest):
        if root[k] == k:
            ext.at[i, "keep"] = True
        else:
            ext.at[i, "internal_copy_of"] = ext.at[rest[root[k]], "path"]
    for r in np.unique(root):
        members = rest[root == r]
        conflicting += int(len(members) > 1 and ext.loc[members, "label"].nunique() > 1)

    # Pair sheet: the weakest stage-1 copies, the weakest re-cropped copies, the closest images that were kept.
    def pair(i, fig_index, orientation, caption):
        ext_img = minmax(read_image(zf, ext.at[i, "path"]))
        return ext_img, ORIENTATIONS[orientation](fimgs[fig_index]), caption

    weak1 = ext[is_copy].nsmallest(4, "figshare_r").index
    weak2 = ext[is_aligned].nsmallest(8, "aligned_r").index
    close = ext[~matched].nlargest(8, "aligned_r").index
    pairs = ([pair(i, idx[i], how[i], f"copy r={corr[i]:.3f}") for i in weak1]
             + [pair(i, a_idx[i], a_how[i], f"recropped aligned r={aligned[i]:.3f}") for i in weak2]
             + [pair(i, a_idx[i], a_how[i], f"KEPT aligned r={aligned[i]:.3f}") for i in close])
    pair_sheet(pairs, OUT_FIG,
               "Each pair: external image (left), matched Figshare slice turned to match (right). Row 1: weakest "
               "whole-image copies.\nRows 2-3: weakest re-cropped copies (aligned r >= "
               f"{ALIGNED_R}). Rows 4-5: the kept images that align best with any Figshare slice.")

    copies = ext[ext["figshare_match"].isin(["copy", "recropped"])]
    agree = copies["label"] == copies["figshare_label"]
    summary = {
        "dataset": "Kaggle 'Brain Tumor MRI Dataset' by Masoud Nickparvar, version 2 (CC BY 4.0)",
        "source_zip_sha256": hashlib.sha256(args.zip.read_bytes()).hexdigest(),
        "method": {
            "stage1": f"min-max normalised, INTER_AREA {GRID}x{GRID}, z-scored, Pearson r against all 3064 Figshare "
                      f"slices in 8 orientations; copy at r >= {COPY_R}, excluded at r >= {NEAR_R}",
            "stage2": f"top {TOP_K} Figshare slices by whole-image and head-cropped signature, ECC affine alignment "
                      f"at {ALIGN}x{ALIGN}, Pearson r over the overlap; excluded at aligned r >= {ALIGNED_R}",
            "internal_copies_collapsed_at_stage1_r": COPY_R,
        },
        "threshold_evidence": evidence,
        "stage1_max_r_histogram": {f"{lo:.2f}": int(h) for h, lo in zip(hist, edges[:-1]) if h},
        "stage2_aligned_r_histogram": {
            f"{lo:.2f}": int(h) for h, lo in zip(*np.histogram(aligned[~np.isnan(aligned)],
                                                               bins=np.arange(0.5, 1.0001, 0.05))) if h},
        "figshare_orientations_found": copies["figshare_orientation"].value_counts().to_dict(),
        "figshare_slices_in_dataset": int(copies["figshare_file"].nunique()),
        "figshare_slices_in_dataset_more_than_once": int((copies["figshare_file"].value_counts() >= 2).sum()),
        "figshare_copy_images": int(len(copies)),
        "figshare_copies_label_agreement": round(float(agree.mean()), 4) if len(copies) else None,
        "figshare_copies_label_mismatches": int((~agree).sum()),
        "internal_copy_groups_with_conflicting_labels": conflicting,
        "internal_copies_across_kaggle_train_test": int(
            ((ext["internal_copy_of"] != "")
             & (ext["split"] != ext["internal_copy_of"].str.split("/").str[0])).sum()),
        "per_class": {},
    }
    for cls, g in ext.groupby("label"):
        m = g[g["figshare_match"] != ""]
        summary["per_class"][cls] = {
            "images": int(len(g)),
            "figshare_copies": int((g["figshare_match"] == "copy").sum()),
            "figshare_recropped_copies": int((g["figshare_match"] == "recropped").sum()),
            "figshare_near_copies": int((g["figshare_match"] == "near").sum()),
            "matched_our_train_slices": int((m["figshare_split"] == "train").sum()),
            "matched_our_test_slices": int((m["figshare_split"] == "test").sum()),
            "figshare_patients_matched": int(m["figshare_patient"].nunique()),
            "internal_copies": int((g["internal_copy_of"] != "").sum()),
            "kept": int(g["keep"].sum()),
        }
    summary["kept_total"] = int(ext["keep"].sum())

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    ext.to_csv(OUT_CSV, index=False)
    print(json.dumps({k: summary[k] for k in ("stage2_aligned_r_histogram", "per_class")}, indent=2))
    print(f"Figshare slices in the dataset: {summary['figshare_slices_in_dataset']} of {len(fdf)}; "
          f"label agreement on copies: {summary['figshare_copies_label_agreement']}"
          f" ({summary['figshare_copies_label_mismatches']} mismatches)")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}, {OUT_CSV.relative_to(ROOT)}, {OUT_FIG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
