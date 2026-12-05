"""Stage A training: SegResNet on random patches of preprocessed cases (.npz from data/preprocess.py).

Loss: Dice (sigmoid, per region) + binary cross-entropy on the ET/TC/WT channels.
Validation: full-volume sliding-window inference (MONAI) and mean region Dice; best checkpoint kept.
Runs on CPU for smoke tests (tiny roi, 1 epoch) and on a single GPU (Kaggle) for real training.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .._monai import DiceLoss, sliding_window_inference
from ..data.preprocess import load_case
from .metrics import region_metrics
from .model import build_model, divisor, save_checkpoint
from .regions import labels_to_regions, regions_to_labels


def pad_to(arr: np.ndarray, min_shape: Sequence[int]) -> np.ndarray:
    """Zero-pad the last 3 axes of arr up to at least min_shape."""
    spatial = arr.shape[-3:]
    pads = [max(m - s, 0) for m, s in zip(min_shape, spatial)]
    if not any(pads):
        return arr
    width = [(0, 0)] * (arr.ndim - 3) + [(p // 2, p - p // 2) for p in pads]
    return np.pad(arr, width)


class PatchDataset(Dataset):
    """Random roi-sized patches; a share `fg_prob` is centred on a random tumour voxel; random flips."""

    def __init__(self, paths: Sequence[str | Path], roi: Sequence[int], patches_per_volume: int = 2,
                 fg_prob: float = 0.67, seed: int = 0, augment: bool = True) -> None:
        self.paths = [Path(p) for p in paths]
        self.roi = tuple(int(r) for r in roi)
        self.ppv = patches_per_volume
        self.fg_prob = fg_prob
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.paths) * self.ppv

    def __getitem__(self, idx: int):
        case = load_case(self.paths[idx // self.ppv])
        if case.seg is None:
            raise ValueError(f"{case.subject_id}: no segmentation, cannot train")
        image = pad_to(case.image, self.roi)
        seg = pad_to(case.seg, self.roi)
        shape = np.array(seg.shape)
        roi = np.array(self.roi)
        fg = np.argwhere(seg > 0)
        if len(fg) and self.rng.random() < self.fg_prob:
            centre = fg[self.rng.integers(len(fg))]
            start = np.clip(centre - roi // 2, 0, shape - roi)
        else:
            start = np.array([self.rng.integers(0, s - r + 1) for s, r in zip(shape, roi)])
        sl = tuple(slice(int(a), int(a + r)) for a, r in zip(start, roi))
        x = image[(slice(None), *sl)]
        y = labels_to_regions(seg[sl])
        if self.augment:
            for ax in range(3):
                if self.rng.random() < 0.5:
                    x, y = np.flip(x, ax + 1), np.flip(y, ax + 1)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), torch.from_numpy(np.ascontiguousarray(y))


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def validate(model: torch.nn.Module, paths: Sequence[Path], roi: Sequence[int], overlap: float,
             threshold: float, device: str, div: int) -> dict[str, Any]:
    """Mean ET/TC/WT Dice and HD95 over validation cases (full-volume sliding window)."""
    model.eval()
    per_case = []
    for p in paths:
        case = load_case(p)
        if case.seg is None:
            continue
        x = torch.from_numpy(case.image[None]).float().to(device)
        logits = sliding_window_inference(x, roi_size=tuple(roi), sw_batch_size=1, predictor=model,
                                          overlap=overlap, mode="constant")
        probs = torch.sigmoid(logits)[0].cpu().numpy()
        per_case.append(region_metrics(regions_to_labels(probs, threshold), case.seg, case.spacing))
    if not per_case:
        return {"mean_dice": float("nan"), "n": 0}
    summary: dict[str, Any] = {"n": len(per_case)}
    for region in per_case[0]:
        summary[f"dice_{region}"] = float(np.mean([c[region]["dice"] for c in per_case]))
        summary[f"hd95_{region}"] = float(np.nanmean([c[region]["hd95"] for c in per_case]))
    summary["mean_dice"] = float(np.mean([summary[f"dice_{r}"] for r in per_case[0]]))
    return summary


def train_segmentation(
    train_paths: Sequence[str | Path],
    val_paths: Sequence[str | Path],
    out_dir: str | Path,
    cfg: Mapping[str, Any],
    device: str | None = None,
    seed: int = 42,
    max_steps_per_epoch: int | None = None,
) -> dict[str, Any]:
    """Train and keep the best checkpoint (by validation mean Dice). Returns the training log."""
    _seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    roi = tuple(int(r) for r in cfg["roi_size"])
    div = divisor(cfg)
    if any(r % div for r in roi):
        raise ValueError(f"roi_size {roi} must be divisible by {div}")

    model = build_model(cfg).to(device)
    ds = PatchDataset(train_paths, roi, int(cfg.get("patches_per_volume", 2)),
                      float(cfg.get("foreground_patch_prob", 0.67)), seed)
    loader = DataLoader(ds, batch_size=int(cfg.get("batch_size", 1)), shuffle=True,
                        num_workers=int(cfg.get("num_workers", 0)), pin_memory=device == "cuda")
    epochs = int(cfg.get("epochs", 1))
    optim = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("learning_rate", 1e-4)),
                              weight_decay=float(cfg.get("weight_decay", 1e-5)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(epochs, 1))
    dice_loss = DiceLoss(sigmoid=True, smooth_nr=1e-5, smooth_dr=1e-5)
    bce = torch.nn.BCEWithLogitsLoss()
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log: dict[str, Any] = {"epochs": [], "best_mean_dice": -1.0, "device": device, "roi": list(roi)}
    best_path = out_dir / "segresnet_best.pt"
    for epoch in range(epochs):
        model.train()
        t0, losses = time.time(), []
        for step, (x, y) in enumerate(loader):
            if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
                break
            x, y = x.to(device), y.to(device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x)
                loss = dice_loss(logits, y) + bce(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        sched.step()
        val = validate(model, [Path(p) for p in val_paths], roi, float(cfg.get("sw_overlap", 0.5)),
                       float(cfg.get("threshold", 0.5)), device, div)
        entry = {"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else float("nan"),
                 "seconds": round(time.time() - t0, 1), **{f"val_{k}": v for k, v in val.items()}}
        log["epochs"].append(entry)
        print(json.dumps(entry))
        score = val.get("mean_dice", float("nan"))
        if not np.isfinite(score):
            score = -entry["train_loss"] if np.isfinite(entry["train_loss"]) else 0.0
        if score > log["best_mean_dice"] or not best_path.exists():
            log["best_mean_dice"] = float(score)
            save_checkpoint(model, cfg, best_path, {"epoch": epoch, "val": val})
    save_checkpoint(model, cfg, out_dir / "segresnet_last.pt", {"epoch": epochs - 1})
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2))
    log["best_checkpoint"] = str(best_path)
    return log
