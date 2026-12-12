"""
GPU training recipe for the 2D dual-head slice model (v3).

What changed from scripts/train_benchmark.py (v2, a CPU-constrained run):
- Input scaling bug fixed. v2 fed (img01 / 255 - mean) / std, i.e. an image already in [0, 1] was divided by
  255 again, so the network saw intensities squeezed into [0, 0.004]. v3 feeds (img01 - mean) / std.
- 256 x 256 input instead of 128 x 128 (the source slices are 512 x 512).
- The whole ResNet-34 encoder is fine-tuned (v2 froze stages 0-2), for 40 epochs instead of 8.
- On-GPU augmentation: random affine (rotation, scale, shift, horizontal flip) applied identically to image
  and mask, plus gamma / contrast / noise on the image only.
- bf16 autocast, AdamW with warm-up + cosine, and an exponential moving average (EMA) of the weights.

Protocol (no test-set data is read anywhere in this script):
- `--cv`     5-fold patient-level cross-validation on the training pool. Each fold trains on the other four
             and reports validation accuracy / macro-F1 / Dice per epoch, so the epoch count is chosen from
             validation curves only.
- `--final`  trains one model on folds 1-4 for a fixed number of epochs and saves the EMA weights. Fold 0 stays
             untouched for calibration (scripts/calibrate_slice_model.py), which is also the first and only
             place the test split is evaluated.

Usage:
  python scripts/train_slice_gpu.py --cv --epochs 40
  python scripts/train_slice_gpu.py --final --epochs 40
  # v3.1: refit folds 1-4 and keep their weights for out-of-fold calibration (fold 0's model is the final model:
  # same training folds, same seed). Writes reports/metrics/cv_v31_refit.json, leaves cv_v3.json alone.
  python scripts/train_slice_gpu.py --cv --folds 1,2,3,4 --save-dir models/cv --out reports/metrics/cv_v31_refit.json
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.preprocessor import MedicalImagePreprocessor  # noqa: E402
from src.models.dual_head_net import DualHeadBrainTumorNet  # noqa: E402

SPLITS_CSV = ROOT / "data/splits/patient_stratified_5folds.csv"
CACHE = ROOT / "data/processed/slices_{size}.npz"
CHECKPOINT = ROOT / "models/checkpoints/neurovision_dualhead_best.pt"
CV_OUT = ROOT / "reports/metrics/cv_v3.json"
FINAL_OUT = ROOT / "reports/metrics/train_v3_final.json"
LABEL_MAP = {1: 0, 2: 1, 3: 2}
CLASS_NAMES = ["Meningioma", "Glioma", "Pituitary"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_cache(size: int):
    """All 3064 slices, min-max normalised and INTER_AREA-resized exactly like serving, cached as float16."""
    path = Path(str(CACHE).format(size=size))
    df = pd.read_csv(SPLITS_CSV)
    if path.exists():
        z = np.load(path)
        if len(z["files"]) == len(df) and (z["files"] == df["file_name"].to_numpy()).all():
            return df, z["images"], z["masks"], z["labels"]
    prep = MedicalImagePreprocessor(target_size=(size, size))
    images = np.zeros((len(df), size, size), np.float16)
    masks = np.zeros((len(df), size, size), np.uint8)
    labels = np.zeros(len(df), np.int64)
    t0 = time.time()
    for i, row in enumerate(df.itertuples()):
        raw_img, raw_mask, raw_label, _ = prep.load_mat(str(ROOT / row.file_path.replace("\\", "/")))
        images[i] = cv2.resize(prep.normalize(raw_img).astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
        masks[i] = cv2.resize(raw_mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
        labels[i] = LABEL_MAP[int(raw_label)]
        if i % 500 == 0:
            print(f"  cached {i}/{len(df)} ({time.time() - t0:.0f}s)", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, images=images, masks=masks, labels=labels, files=df["file_name"].to_numpy().astype(str))
    return df, images, masks, labels


def to_input(img01: torch.Tensor) -> torch.Tensor:
    """[B, 1, H, W] in [0, 1] -> ImageNet-normalised [B, 3, H, W]."""
    return (img01.repeat(1, 3, 1, 1) - MEAN.to(img01.device)) / STD.to(img01.device)


def augment(img: torch.Tensor, mask: torch.Tensor):
    """Same random affine for image and mask; intensity changes on the image only. Tensors [B, 1, H, W]."""
    b, dev = img.shape[0], img.device
    angle = (torch.rand(b, device=dev) * 2 - 1) * math.radians(15)
    scale = 1.0 / (0.85 + torch.rand(b, device=dev) * 0.30)
    shift = (torch.rand(b, 2, device=dev) * 2 - 1) * 0.08
    flip = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack([torch.stack([cos * flip, -sin, shift[:, 0]], 1),
                         torch.stack([sin * flip, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, img.shape, align_corners=False)
    img = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mask = (F.grid_sample(mask, grid, mode="bilinear", padding_mode="zeros", align_corners=False) > 0.5).float()

    gamma = torch.exp((torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.35)
    img = img.clamp(0, 1) ** gamma
    contrast = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.15
    bright = (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.08
    img = (img - 0.5) * contrast + 0.5 + bright
    noisy = (torch.rand(b, 1, 1, 1, device=dev) < 0.3).float()
    img = img + noisy * torch.randn_like(img) * torch.rand(b, 1, 1, 1, device=dev) * 0.03
    return img.clamp(0, 1), mask


def seg_loss(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """BCE + soft Dice. `weight` [B] reweights slices; None (or all ones) is exactly the v3 loss."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean((1, 2, 3))
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    per_slice = bce + dice
    return per_slice.mean() if weight is None else (per_slice * weight).mean()


def lesion_contrast(images: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Mean input intensity inside the expert mask / mean of a 7 px tissue ring around it (as in
    scripts/analyze_lesion_failures.py). NaN where the mask is empty."""
    ring_k = np.ones((15, 15), np.uint8)
    out = np.full(len(images), np.nan, np.float32)
    for i, (im, m) in enumerate(zip(images, masks)):
        gt = m > 0
        if not gt.any():
            continue
        im = im.astype(np.float32)
        ring = (cv2.dilate(gt.astype(np.uint8), ring_k) > 0) & ~gt & (im > 0.02)
        if ring.any():
            out[i] = im[gt].mean() / max(float(im[ring].mean()), 1e-6)
    return out


NON_ENHANCING_BELOW = 1.15  # contrast < 1.15 = darker than or similar to the surrounding tissue


@torch.no_grad()
def evaluate(model, images, masks, labels, batch=64):
    model.eval()
    preds, dices = [], []
    for i in range(0, len(images), batch):
        x = images[i:i + batch].float().unsqueeze(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(to_input(x))
        preds.append(out["logits"].float().argmax(1).cpu())
        pm = torch.sigmoid(out["seg_mask"].float()) > 0.5
        gm = masks[i:i + batch].unsqueeze(1) > 0
        inter = (pm & gm).sum((1, 2, 3)).float()
        den = (pm.sum((1, 2, 3)) + gm.sum((1, 2, 3))).float()
        dices.append(torch.where(den > 0, 2 * inter / den.clamp(min=1), torch.ones_like(den)).cpu())
    y = labels.cpu().numpy()
    p = torch.cat(preds).numpy()
    recalls = [float((p[y == c] == c).mean()) for c in range(3)]
    return {"accuracy": float((p == y).mean()), "macro_f1": float(f1_score(y, p, average="macro")),
            "balanced_accuracy": float(np.mean(recalls)), "recall": dict(zip(CLASS_NAMES, recalls)),
            "dice": float(torch.cat(dices).mean())}


def train_one(tr_idx, va_idx, data, epochs, batch, seed, log_prefix="", seg_w_nonenh=1.0):
    images, masks, labels = data[:3]
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    Xtr, Mtr, Ytr = images[tr_idx], masks[tr_idx], labels[tr_idx]
    model = DualHeadBrainTumorNet(num_classes=3, pretrained=True).to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    seg_w = None
    if seg_w_nonenh != 1.0:  # per-slice outline-loss weight from the training slices' own expert masks
        nonenh = torch.as_tensor(data[3][tr_idx] < NON_ENHANCING_BELOW)
        w = torch.where(nonenh, seg_w_nonenh, 1.0).float()
        seg_w = (w / w.mean()).to(dev)  # average weight 1 over the training set
        print(f"{log_prefix}non-enhancing training slices: {int(nonenh.sum())}/{len(nonenh)}, weight {seg_w_nonenh}", flush=True)
    freq = torch.bincount(Ytr, minlength=3).float()
    class_w = (freq.sum() / freq) ** 0.5
    class_w = (class_w / class_w.mean()).to(dev)
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder_")]
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder_")]
    opt = torch.optim.AdamW([{"params": enc, "lr": 2e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-2)
    steps_per_epoch = len(tr_idx) // batch
    total, warm = epochs * steps_per_epoch, steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    ema_decay = 0.998

    history, step = [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        perm = torch.randperm(len(tr_idx), device=dev)
        for k in range(steps_per_epoch):
            idx = perm[k * batch:(k + 1) * batch]
            x, m = augment(Xtr[idx].float().unsqueeze(1), Mtr[idx].float().unsqueeze(1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(to_input(x))
                loss = F.cross_entropy(out["logits"].float(), Ytr[idx], weight=class_w, label_smoothing=0.05) \
                    + seg_loss(out["seg_mask"].float(), m, None if seg_w is None else seg_w[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            step += 1
            d = min(ema_decay, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            run_loss += loss.item()
        rec = {"epoch": epoch, "train_loss": round(run_loss / steps_per_epoch, 4), "seconds": round(time.time() - t0, 1)}
        if va_idx is not None and (epoch % 2 == 0 or epoch == epochs or epoch <= 2):
            rec.update({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in evaluate(ema, images[va_idx], masks[va_idx], labels[va_idx]).items()})
        history.append(rec)
        print(f"{log_prefix}epoch {epoch:02d} loss {rec['train_loss']:.4f} "
              + (f"val acc {rec['accuracy']:.4f} f1 {rec['macro_f1']:.4f} dice {rec['dice']:.4f} " if "accuracy" in rec else "")
              + f"[{rec['seconds']}s]", flush=True)
    return ema, history


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cv", action="store_true")
    mode.add_argument("--final", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-dir", type=str, default=None, help="--cv only: save each fold's EMA weights here")
    ap.add_argument("--out", type=str, default=str(CV_OUT), help="--cv only: metrics file")
    ap.add_argument("--seg-weight-nonenhancing", type=float, default=1.0,
                    help="outline-loss weight for slices whose lesion is darker than or similar to its surroundings "
                         "(contrast < 1.15); 1.0 = the v3 recipe")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "this recipe expects a CUDA GPU"
    torch.backends.cudnn.benchmark = True

    df, images, masks, labels = load_cache(args.size)
    pool = df["split"].to_numpy() != "test"
    fold = df["fold"].to_numpy()
    data = (torch.from_numpy(images).cuda(), torch.from_numpy(masks).cuda(), torch.from_numpy(labels).cuda(),
            lesion_contrast(images, masks) if args.seg_weight_nonenhancing != 1.0 else None)
    recipe = {"size": args.size, "epochs": args.epochs, "batch": args.batch, "seed": args.seed,
              "input": "(img01 - imagenet_mean) / imagenet_std", "encoder": "ResNet-34 (ImageNet), fully fine-tuned",
              "optimiser": "AdamW enc 2e-4 / heads 1e-3, wd 1e-2, 1-epoch warm-up + cosine, EMA 0.998, bf16",
              "loss": "CE (sqrt inverse-frequency weights, label smoothing 0.05) + BCE + soft Dice",
              "augmentation": "affine (rot 15 deg, scale 0.85-1.15, shift 8%, h-flip) + gamma / contrast / noise"}
    if args.seg_weight_nonenhancing != 1.0:
        recipe["loss"] += (f"; outline loss x{args.seg_weight_nonenhancing:g} for non-enhancing lesions "
                           f"(contrast < {NON_ENHANCING_BELOW}), weights rescaled to mean 1")

    if args.cv:
        results = []
        for k in [int(f) for f in args.folds.split(",")]:
            tr = np.flatnonzero(pool & (fold != k))
            va = np.flatnonzero(pool & (fold == k))
            print(f"=== fold {k}: train {len(tr)} / val {len(va)} slices ===", flush=True)
            ema, hist = train_one(tr, va, data, args.epochs, args.batch, args.seed + k, f"[fold {k}] ", args.seg_weight_nonenhancing)
            if args.save_dir:
                out_dir = ROOT / args.save_dir
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"model_state_dict": {n: v.float().cpu() for n, v in ema.state_dict().items()},
                            "target_size": (args.size, args.size), "preprocessing_version": 2, "recipe": recipe,
                            "fold": k, "trained_on_folds": sorted(set(range(5)) - {k})}, out_dir / f"fold{k}.pt")
            del ema
            results.append({"fold": k, "train_slices": int(len(tr)), "val_slices": int(len(va)),
                            "val_patients": int(df.iloc[va]["patient_id"].nunique()), "history": hist,
                            "final": {m: hist[-1][m] for m in ("accuracy", "macro_f1", "balanced_accuracy", "dice")}})
            torch.cuda.empty_cache()
        summary = {m: {"mean": round(float(np.mean([r["final"][m] for r in results])), 4),
                       "sd": round(float(np.std([r["final"][m] for r in results], ddof=1)), 4) if len(results) > 1 else None}
                   for m in ("accuracy", "macro_f1", "balanced_accuracy", "dice")}
        Path(args.out).write_text(json.dumps({"description": "5-fold patient-level CV on the training pool (test split not read)",
                                      "recipe": recipe, "summary_at_final_epoch": summary, "folds": results}, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
    else:
        tr = np.flatnonzero(pool & (fold != 0))
        print(f"=== final: train on folds 1-4 ({len(tr)} slices), fold 0 held for calibration ===", flush=True)
        ema, hist = train_one(tr, None, data, args.epochs, args.batch, args.seed, "[final] ", args.seg_weight_nonenhancing)
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": {k: v.float().cpu() for k, v in ema.state_dict().items()},
                    "target_size": (args.size, args.size), "preprocessing_version": 2, "recipe": recipe}, CHECKPOINT)
        FINAL_OUT.write_text(json.dumps({"recipe": recipe, "train_slices": int(len(tr)), "history": hist}, indent=2) + "\n")
        print(f"saved {CHECKPOINT}")


if __name__ == "__main__":
    main()
