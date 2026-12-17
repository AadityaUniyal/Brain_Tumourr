"""Remove every image of an external 2D dataset that is, or is probably next to, a Figshare slice.

The Kaggle "Brain Tumor MRI Dataset" (Nickparvar, version 2, CC BY 4.0) combines Figshare (our training and test
data), SARTAJ and Br35H. Its data card says the glioma class was rebuilt from Figshare. A Figshare slice in the
external set is one of our own training or test slices under another name, and a neighbouring slice of a Figshare
patient leaks that patient. Both are removed before any external evaluation.

Match: each image is min-max normalised and INTER_AREA-resized like serving, shrunk to 64x64, z-scored, and
compared by Pearson correlation with every Figshare slice and its left-right mirror. Correlation ignores the
linear intensity rescaling a .mat -> JPEG export applies.

Thresholds, measured on Figshare itself (printed and stored as "threshold_evidence"):
- A Figshare slice re-saved as JPEG (quality 75, gamma 0.8) still correlates >= 0.995 with its original, while
  two different slices of one patient never exceed ~0.98. So r >= 0.99 is a copy.
- No two Figshare slices from different patients exceed ~0.95. So r >= 0.95 means a copy or, most likely, another
  slice of the same Figshare patient. Everything at r >= 0.95 is excluded; this may drop a few genuine external
  images that happen to look alike, which costs sample size, not validity.
Same-patient slices below 0.95 cannot be told apart from new patients without patient IDs; that limit is stated
in the results.

Copies inside the external set itself (the same image twice, r >= 0.99) are collapsed so no image counts twice.
The zip is read in place and never extracted. The pairs nearest each threshold are drawn in
reports/figures/external_dedup_pairs.png so the cut-offs can be checked by eye.

    python scripts/dedup_external.py --zip data/external/archive.zip
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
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

GRID = 64
COPY_R = 0.99       # same image
NEAR_R = 0.95       # same image or, most likely, another slice of the same Figshare patient
CLASS_DIRS = {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary", "notumor": "No tumour"}
FIGSHARE_NAMES = {0: "Meningioma", 1: "Glioma", 2: "Pituitary"}
IMAGE_RE = re.compile(r"(?:^|/)(Training|Testing)/(glioma|meningioma|pituitary|notumor)/[^/]+\.(?:jpe?g|png)$", re.I)


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def signature(img01: np.ndarray) -> np.ndarray:
    """64x64, zero mean, unit norm: the dot product of two signatures is their Pearson correlation."""
    small = cv2.resize(img01.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA).ravel()
    small = small - small.mean()
    n = np.linalg.norm(small)
    return (small / n if n > 1e-8 else small).astype(np.float32)


def load_external(zip_path: Path):
    rows, sigs, thumbs = [], [], []
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(n for n in zf.namelist() if IMAGE_RE.search(n))
        for i, name in enumerate(names):
            m = IMAGE_RE.search(name)
            img = np.asarray(Image.open(io.BytesIO(zf.read(name))).convert("L"), dtype=np.float32)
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
    imgs = z["images"].astype(np.float32)
    sig = np.stack([signature(im) for im in imgs])
    sig_flip = np.stack([signature(im[:, ::-1]) for im in imgs])
    thumbs = np.stack([cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA) for im in imgs])
    return df, z["labels"], imgs, sig, sig_flip, thumbs


def threshold_evidence(df, imgs, sig, sig_flip) -> dict:
    """How alike genuinely different Figshare slices get, and how alike a degraded copy stays."""
    c = np.maximum(sig @ sig.T, sig @ sig_flip.T)
    np.fill_diagonal(c, -1)
    pid = df["patient_id"].to_numpy()
    same = pid[:, None] == pid[None, :]
    best_same = np.where(same, c, -1).max(1)
    best_same = best_same[best_same > -1]
    best_other = np.where(~same, c, -1).max(1)
    copy_r = []
    for k in range(0, len(imgs), 50):
        u8 = (np.clip(imgs[k], 0, 1) ** 0.8 * 255).astype(np.uint8)
        u8 = cv2.resize(u8, (512, 512), interpolation=cv2.INTER_CUBIC)
        buf = io.BytesIO()
        Image.fromarray(u8).save(buf, "JPEG", quality=75)
        back = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("L"), np.float32)
        copy_r.append(float(signature(minmax(back)) @ sig[k]))
    pct = [50, 99, 100]
    return {
        "different_slice_same_patient_max_r_percentiles_50_99_100": np.round(np.percentile(best_same, pct), 4).tolist(),
        "different_patient_max_r_percentiles_50_99_100": np.round(np.percentile(best_other, pct), 4).tolist(),
        "jpeg_q75_gamma08_copy_min_r": round(min(copy_r), 4),
        "jpeg_copies_tested": len(copy_r),
    }


def pair_sheet(pairs, ext_thumbs, fig_thumbs, path: Path, title: str):
    """Rows of (external | nearest Figshare) thumbnails with their correlation, for checking a cut-off by eye."""
    cols, t, gap, label_h, title_h = 4, 128, 12, 18, 40
    rows = int(np.ceil(len(pairs) / cols))
    w = cols * (2 * t + gap) + gap
    sheet = np.full((title_h + rows * (t + label_h + gap), w), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for line, text in enumerate(title.split("\n")):
        cv2.putText(sheet, text, (gap, 16 + 16 * line), font, 0.42, 0, 1, cv2.LINE_AA)
    for k, (ei, fi, corr, flipped) in enumerate(pairs):
        r, c = divmod(k, cols)
        y = title_h + r * (t + label_h + gap) + label_h
        x = gap + c * (2 * t + gap)
        f = fig_thumbs[fi][:, ::-1] if flipped else fig_thumbs[fi]
        sheet[y:y + t, x:x + t] = (np.clip(ext_thumbs[ei], 0, 1) * 255).astype(np.uint8)
        sheet[y:y + t, x + t:x + 2 * t] = (np.clip(f, 0, 1) * 255).astype(np.uint8)
        cv2.putText(sheet, f"r={corr:.3f}" + (" mirrored" if flipped else ""), (x + 2, y - 5), font, 0.4, 0, 1,
                    cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)


def collapse_internal_copies(sig: np.ndarray, threshold: float) -> np.ndarray:
    """Union-find over r >= threshold; returns each image's group root (the first image of its group)."""
    parent = np.arange(len(sig))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for start in range(0, len(sig), 1024):
        ii, jj = np.nonzero(sig[start:start + 1024] @ sig.T >= threshold)
        for i, j in zip(ii + start, jj):
            if i < j:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(len(sig))])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=ROOT / "data/external/archive.zip")
    args = ap.parse_args()

    print("Reading Figshare slices ...", flush=True)
    fdf, flabels, fimgs, f_sig, f_sig_flip, f_thumbs = load_figshare()
    evidence = threshold_evidence(fdf, fimgs, f_sig, f_sig_flip)
    print(json.dumps(evidence, indent=2))
    print("Reading external images ...", flush=True)
    ext, e_sig, e_thumbs = load_external(args.zip)
    print(f"  {len(ext)} images", flush=True)

    c, c_flip = e_sig @ f_sig.T, e_sig @ f_sig_flip.T
    flipped = c_flip.max(1) > c.max(1)
    idx = np.where(flipped, c_flip.argmax(1), c.argmax(1))
    corr = np.maximum(c.max(1), c_flip.max(1))

    hist, edges = np.histogram(corr, bins=np.arange(0.5, 1.0001, 0.01))
    print("\nMax correlation with any Figshare slice (images per bin):")
    for h, lo in zip(hist, edges[:-1]):
        if h:
            print(f"  {lo:.2f}-{lo + 0.01:.2f}  {h:5d}  {'#' * min(80, int(np.ceil(h / 25)))}")

    ext["figshare_r"] = corr.round(4)
    ext["figshare_match"] = np.select([corr >= COPY_R, corr >= NEAR_R], ["copy", "near"], "")
    matched = corr >= NEAR_R
    ext["figshare_file"] = np.where(matched, fdf["file_name"].to_numpy()[idx], "")
    ext["figshare_patient"] = np.where(matched, fdf["patient_id"].to_numpy()[idx].astype(str), "")
    ext["figshare_split"] = np.where(matched, fdf["split"].to_numpy()[idx], "")
    ext["figshare_label"] = np.where(matched, np.array([FIGSHARE_NAMES[int(flabels[i])] for i in idx]), "")
    ext["figshare_mirrored"] = matched & flipped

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

    near = lambda t: np.argsort(np.abs(corr - t))[:12]  # noqa: E731
    order = np.concatenate([near(COPY_R), near(NEAR_R)])
    pair_sheet([(int(i), int(idx[i]), float(corr[i]), bool(flipped[i])) for i in order], e_thumbs, f_thumbs, OUT_FIG,
               f"Each pair: external image (left), nearest Figshare slice (right).\n"
               f"Rows 1-3: the 12 pairs nearest r = {COPY_R} (copy). Rows 4-6: nearest r = {NEAR_R} (excluded at or above).")

    copies = ext[ext["figshare_match"] == "copy"]
    agree = copies["label"] == copies["figshare_label"]
    summary = {
        "dataset": "Kaggle 'Brain Tumor MRI Dataset' by Masoud Nickparvar, version 2 (CC BY 4.0)",
        "source_zip_sha256": hashlib.sha256(args.zip.read_bytes()).hexdigest(),
        "method": {
            "signature": f"min-max normalised, INTER_AREA {GRID}x{GRID}, z-scored; Pearson correlation",
            "reference": "all 3064 Figshare slices (data/processed/slices_256.npz) and their left-right mirrors",
            "copy_r": COPY_R,
            "excluded_at_or_above_r": NEAR_R,
            "internal_copies_collapsed_at_r": COPY_R,
        },
        "threshold_evidence": evidence,
        "max_r_histogram": {f"{lo:.2f}": int(h) for h, lo in zip(hist, edges[:-1]) if h},
        "per_class": {},
        "figshare_copies_label_agreement": round(float(agree.mean()), 4) if len(copies) else None,
        "figshare_copies_label_mismatches": int((~agree).sum()),
        "internal_copy_groups_with_conflicting_labels": conflicting,
    }
    for cls, g in ext.groupby("label"):
        m = g[g["figshare_match"] != ""]
        summary["per_class"][cls] = {
            "images": int(len(g)),
            "figshare_copies": int((g["figshare_match"] == "copy").sum()),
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
    print(json.dumps(summary["per_class"], indent=2))
    print(f"label agreement on Figshare copies: {summary['figshare_copies_label_agreement']}"
          f" ({summary['figshare_copies_label_mismatches']} mismatches)")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}, {OUT_CSV.relative_to(ROOT)}, {OUT_FIG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
