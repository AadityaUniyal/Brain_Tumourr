"""Out-of-distribution benchmark for the 2D slice model, run through the exported ONNX serving bundle.

In-distribution (ID): the Figshare T1-CE slices. Embedding statistics are fitted on training folds 1-4, every
threshold on validation fold 0, and the test split only measures how many genuine slices get rejected.

OOD sets are PROXIES built offline (no downloads): images bundled with scikit-image / scikit-learn, procedural
shapes, noise and textures, and severely corrupted test slices. No other MRI sequence, other organ MRI or other
scanner data is included, so near-OOD performance on real clinical inputs is NOT measured here.

Scores (higher = more unusual): 1 - max softmax prob, energy, Mahalanobis distance in embedding space, and the
combination (energy OR Mahalanobis). The deployed rule is Mahalanobis alone (validation 95th percentile).

    python scripts/evaluate_ood.py                 # writes reports/metrics/ood_evaluation.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.preprocessor import MedicalImagePreprocessor  # noqa: E402
from src.serving.ood import fit_mahalanobis, mahalanobis_score  # noqa: E402
from src.serving.slice_service import to_model_input  # noqa: E402

BUNDLE = ROOT / "models" / "serving"
SPLITS_CSV = ROOT / "data/splits/patient_stratified_5folds.csv"
OUT = ROOT / "reports/metrics/ood_evaluation.json"
CACHE = ROOT / "data" / "processed" / "ood_embeddings_cache.npz"
LABEL_MAP = {1: 0, 2: 1, 3: 2}
_MANIFEST = json.loads((ROOT / "models/serving/slice_manifest.json").read_text(encoding="utf-8"))
SIZE = tuple(_MANIFEST["input_size"])  # the deployed bundle's own grid
PREPROCESSING_VERSION = int(_MANIFEST.get("preprocessing_version", 1))
VAL_QUANTILE = 0.95

# Bundled with scikit-image (no network). eagle / human_mitosis are fetched on demand, so they are excluded.
SKIMAGE_NATURAL = ["camera", "astronaut", "coins", "moon", "clock", "horse", "chelsea", "coffee", "rocket",
                   "hubble_deep_field", "colorwheel", "logo"]
SKIMAGE_TEXT = ["page", "text"]
SKIMAGE_TEXTURE = ["grass", "gravel", "brick", "checkerboard"]
SKIMAGE_MEDICAL = ["retina", "cell", "immunohistochemistry", "microaneurysms"]


# ------------------------------------------------------------------------------------------------ preprocessing
def to_gray(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 3:
        img = img[..., :3] @ np.array([0.2989, 0.5870, 0.1140], dtype=np.float32)
    return img


def as_input(raw: np.ndarray, prep: MedicalImagePreprocessor) -> np.ndarray:
    """Exactly the serving path: min-max normalise, INTER_AREA to the model grid, training normalisation."""
    img01 = cv2.resize(prep.normalize(to_gray(raw)), SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    return to_model_input(img01, PREPROCESSING_VERSION)[0]


def random_crops(img: np.ndarray, n: int, rng: np.random.Generator) -> list:
    h, w = img.shape[:2]
    out = []
    for _ in range(n):
        s = rng.uniform(0.45, 1.0)
        ch, cw = max(16, int(h * s)), max(16, int(w * s))
        y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
        crop = img[y:y + ch, x:x + cw]
        if rng.random() < 0.5:
            crop = crop[:, ::-1]
        out.append(np.ascontiguousarray(crop))
    return out


# ------------------------------------------------------------------------------------------------- OOD sets
def ood_sets(test_raw: list, rng: np.random.Generator) -> dict:
    import skimage.data as skd
    from sklearn.datasets import load_digits, load_sample_images

    sets: dict = {}
    natural = [getattr(skd, n)() for n in SKIMAGE_NATURAL] + list(load_sample_images().images)
    sets["natural_photos"] = [c for im in natural for c in random_crops(im, 10, rng)]

    text = [getattr(skd, n)() for n in SKIMAGE_TEXT]
    digits = [cv2.resize(d.astype(np.float32), (128, 128), interpolation=cv2.INTER_NEAREST) for d in load_digits().images[:80]]
    sets["documents_and_digits"] = [c for im in text for c in random_crops(im, 20, rng)] + digits

    textures = [getattr(skd, n)() for n in SKIMAGE_TEXTURE] + [skd.binary_blobs(length=256, rng=int(s)).astype(np.float32) for s in range(10)]
    sets["textures"] = [c for im in textures for c in random_crops(im, 8, rng)]

    medical = [getattr(skd, n)() for n in SKIMAGE_MEDICAL]
    sets["other_medical_images"] = [c for im in medical for c in random_crops(im, 25, rng)]

    shapes = []
    for _ in range(150):
        img = np.zeros((256, 256), np.float32)
        for _ in range(rng.integers(1, 4)):
            centre = tuple(int(v) for v in rng.integers(40, 216, 2))
            axes = tuple(int(v) for v in rng.integers(15, 110, 2))
            cv2.ellipse(img, centre, axes, float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(60, 255)), -1)
        if rng.random() < 0.3:
            cv2.rectangle(img, tuple(int(v) for v in rng.integers(0, 128, 2)), tuple(int(v) for v in rng.integers(128, 256, 2)), float(rng.uniform(60, 255)), -1)
        shapes.append(img)
    sets["synthetic_shapes"] = shapes

    noise = []
    for i in range(100):
        kind = i % 4
        if kind == 0:
            noise.append(rng.normal(0, 1, (256, 256)).astype(np.float32))
        elif kind == 1:
            noise.append(rng.uniform(0, 1, (256, 256)).astype(np.float32))
        elif kind == 2:
            noise.append(np.tile(np.linspace(0, 1, 256, dtype=np.float32), (256, 1)) * rng.uniform(0.2, 1))
        else:
            noise.append(cv2.GaussianBlur(rng.normal(0, 1, (256, 256)).astype(np.float32), (0, 0), float(rng.uniform(2, 12))))
    sets["noise_and_gradients"] = noise

    corrupted = []
    for i, im in enumerate(test_raw[:200]):
        im = im.astype(np.float32)
        im = (im - im.min()) / max(im.max() - im.min(), 1e-6)
        kind = i % 4
        if kind == 0:
            im = im + rng.normal(0, 0.5, im.shape).astype(np.float32)
        elif kind == 1:
            im = cv2.GaussianBlur(im, (0, 0), 12)
        elif kind == 2:
            im = 1.0 - im
        else:
            h, w = im.shape
            blocks = [im[y:y + h // 4, x:x + w // 4] for y in range(0, h - h % 4, h // 4) for x in range(0, w - w % 4, w // 4)]
            order = rng.permutation(len(blocks))
            im = np.vstack([np.hstack([blocks[order[r * 4 + c]] for c in range(4)]) for r in range(4)])
        corrupted.append(im)
    sets["corrupted_mri_near_ood"] = corrupted
    return sets


# ------------------------------------------------------------------------------------------------- scoring
def run_bundle(sess, x: np.ndarray, batch: int = 64):
    logits, emb = [], []
    for i in range(0, len(x), batch):
        lo, _, e, _ = sess.run(None, {"mri_tensor": x[i:i + batch]})
        logits.append(lo)
        emb.append(e)
    return np.concatenate(logits).astype(np.float64), np.concatenate(emb)


def scores(logits: np.ndarray, emb: np.ndarray, t: float, maha_stats: dict) -> dict:
    z = logits / t
    zmax = z.max(axis=1, keepdims=True)
    lse = (zmax + np.log(np.exp(z - zmax).sum(axis=1, keepdims=True)))[:, 0]
    probs = np.exp(z - lse[:, None])
    return {"msp": 1.0 - probs.max(axis=1), "energy": -t * lse, "mahalanobis": mahalanobis_score(emb, maha_stats)}


def auroc(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.r_[np.zeros(len(id_scores)), np.ones(len(ood_scores))]
    return float(roc_auc_score(y, np.r_[id_scores, ood_scores]))


def load_id(prep, df):
    xs, ys, raws = [], [], []
    for _, row in df.iterrows():
        raw, _, label, _ = prep.load_mat(str(ROOT / row["file_path"].replace("\\", "/")))
        raws.append(raw)
        xs.append(as_input(raw, prep))
        ys.append(LABEL_MAP[int(label)])
    return np.stack(xs), np.array(ys), raws


def main() -> int:
    import onnxruntime as ort

    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    manifest = json.loads((BUNDLE / "slice_manifest.json").read_text(encoding="utf-8"))
    cal = manifest["calibration"]
    temperature = float(cal["temperature"])
    sess = ort.InferenceSession(str(BUNDLE / "slice_model.onnx"), providers=["CPUExecutionProvider"])
    prep = MedicalImagePreprocessor(target_size=SIZE)
    rng = np.random.default_rng(2026)

    df = pd.read_csv(SPLITS_CSV)
    parts = {
        "train": df[(df["split"] != "test") & (df["fold"] != 0)],
        "val": df[(df["split"] != "test") & (df["fold"] == 0)],
        "test": df[df["split"] == "test"],
    }
    # Embeddings are a function of the weights and the input pipeline, not of the exported ONNX bytes (re-exporting
    # the same checkpoint changes the file hash but not the outputs, max diff ~1e-5). Never reuse them across models.
    model_key = f"{manifest['checkpoint_sha256']}|{tuple(manifest.get('input_size', SIZE))}|v{PREPROCESSING_VERSION}"
    cache_ok = False
    if CACHE.exists() and not args.no_cache:
        c = np.load(CACHE, allow_pickle=False)
        cache_ok = "model_key" in c.files and str(c["model_key"]) == model_key
    if cache_ok:
        id_out = {k: (c[f"{k}_logits"], c[f"{k}_emb"], c[f"{k}_y"]) for k in parts}
        test_raw = None
    else:
        id_out, test_raw = {}, None
        for k, part in parts.items():
            x, y, raws = load_id(prep, part)
            if k == "test":
                test_raw = raws
            lo, em = run_bundle(sess, x)
            id_out[k] = (lo, em, y)
            print(f"{k}: {len(y)} slices embedded ({time.time() - t0:.0f}s)")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, model_key=np.array(model_key), onnx_sha256=np.array(manifest["onnx_sha256"]),
                            **{f"{k}_{n}": v for k, (lo, em, y) in id_out.items() for n, v in (("logits", lo), ("emb", em), ("y", y))})
    if test_raw is None:
        _, _, test_raw = load_id(prep, parts["test"].iloc[:200])

    # Mahalanobis stats: the deployed ones if the bundle has them, else fitted here on training folds only.
    maha_path = BUNDLE / "slice_ood.npz"
    if maha_path.exists():
        maha = dict(np.load(maha_path))
        maha_source = "deployed bundle (fitted on training folds 1-4)"
    else:
        maha = fit_mahalanobis(id_out["train"][1], id_out["train"][2], num_classes=3)
        maha_source = "fitted here on training folds 1-4 (exploratory; not deployed)"

    s = {k: scores(lo, em, temperature, maha) for k, (lo, em, _) in id_out.items()}
    thr = {name: float(np.quantile(s["val"][name], VAL_QUANTILE)) for name in ("msp", "energy", "mahalanobis")}
    if "ood" in cal and "mahalanobis_threshold" in cal["ood"]:
        thr["mahalanobis"] = float(cal["ood"]["mahalanobis_threshold"])
    # Energy threshold: the reference value from calibration (older bundles stored it as "threshold").
    thr["energy"] = float(cal["ood"].get("energy_threshold_reference", cal["ood"].get("threshold", thr["energy"])))

    def flag(sc):
        return {
            "msp": sc["msp"] > thr["msp"],
            "energy": sc["energy"] > thr["energy"],
            "mahalanobis": sc["mahalanobis"] > thr["mahalanobis"],
            "energy_or_mahalanobis": (sc["energy"] > thr["energy"]) | (sc["mahalanobis"] > thr["mahalanobis"]),
        }

    report = {
        "description": "OOD detection for the 2D slice model on offline proxy OOD sets (see scripts/evaluate_ood.py)",
        "thresholds_fitted_on": {
            "mahalanobis_and_energy": f"deployed calibration: {cal.get('fitted_on', 'validation fold 0')} (95th percentile)",
            "msp": "validation fold 0, 95th percentile (reference baseline only; not used by serving)",
        },
        "mahalanobis_stats": maha_source,
        "thresholds": {k: round(v, 4) for k, v in thr.items()},
        "in_distribution_false_rejection": {},
        "ood_sets": {},
        "caveats": [
            "OOD sets are proxies generated offline; no other MRI sequence, organ or scanner is included.",
            "Detection rates on real-world inputs (e.g. T2/FLAIR slices, CT, non-brain MRI) are unknown.",
        ],
    }
    for k in ("val", "test"):
        f = flag(s[k])
        report["in_distribution_false_rejection"][k] = {m: round(float(v.mean()), 4) for m, v in f.items()}

    sets = ood_sets(test_raw, rng)
    for name, imgs in sets.items():
        x = np.stack([as_input(im, prep) for im in imgs])
        lo, em = run_bundle(sess, x)
        so = scores(lo, em, temperature, maha)
        f = flag(so)
        probs_top = np.exp(lo / temperature - (lo / temperature).max(1, keepdims=True))
        probs_top = (probs_top / probs_top.sum(1, keepdims=True)).max(1)
        report["ood_sets"][name] = {
            "n": len(imgs),
            "auroc_vs_test_id": {m: round(auroc(s["test"][m], so[m]), 4) for m in ("msp", "energy", "mahalanobis")},
            "detection_rate": {m: round(float(v.mean()), 4) for m, v in f.items()},
            "median_top_class_probability": round(float(np.median(probs_top)), 4),
        }
        print(f"{name:26s} n={len(imgs):3d}  detected: " + "  ".join(f"{m}={v.mean():.2f}" for m, v in f.items()))

    report["runtime_seconds"] = round(time.time() - t0, 1)
    print("ID false rejection:", json.dumps(report["in_distribution_false_rejection"]))
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
