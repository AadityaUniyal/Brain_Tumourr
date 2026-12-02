"""
Elite Physics-Augmented Training, Calibration & ONNX Export Pipeline for Sulcus Clinical AI.

Features:
- Strict patient-level 5-fold split (0% leakage)
- MRI Physics Domain Randomization (B1 bias field, Rician noise, 1.5T<->3T gamma shift)
- CUDA Mixed-Precision (AMP) + CosineAnnealingLR + DualTaskCompoundLoss
- Post-hoc Validation Temperature Scaling & 95th-percentile Energy OOD Calibration
- Automated ONNX FP32/INT8 Export & Latency Benchmarking

Usage:
    # Full GPU training & calibration:
    python scripts/train_elite_pipeline.py --epochs 25 --batch-size 32 --promote

    # Fast end-to-end smoke check:
    python scripts/train_elite_pipeline.py --dry-run
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.dataset import BrainTumorDataset, LABEL_MAP, get_medical_transforms
from src.data.preprocessor import MedicalImagePreprocessor
from src.models.dual_head_net import DualHeadBrainTumorNet
from src.models.losses import DualTaskCompoundLoss
from src.training.metrics import compute_clinical_metrics


def apply_mri_physics_augmentation(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Applies realistic MRI acquisition perturbations: B1 bias field, gamma shift, and Rician noise."""
    out = img.astype(np.float32).copy()
    h, w = out.shape[:2]

    # 1. Multiplicative B1 coil bias field
    if rng.random() < 0.65:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = rng.uniform(0.2 * w, 0.8 * w), rng.uniform(0.2 * h, 0.8 * h)
        sigma = rng.uniform(0.35 * w, 0.85 * w)
        bias = 1.0 + rng.uniform(-0.22, 0.22) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        out = out * bias

    # 2. 1.5T <-> 3T contrast gamma shift
    if rng.random() < 0.65:
        gamma = float(rng.uniform(0.82, 1.22))
        out = np.power(np.clip(out, 0.0, 1.0), gamma)

    # 3. Rician noise floor
    if rng.random() < 0.5:
        noise_std = float(rng.uniform(0.008, 0.025))
        n1 = rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
        n2 = rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
        out = np.sqrt((out + n1) ** 2 + n2 ** 2)

    return np.clip(out, 0.0, 1.0).astype(np.float32)


class PhysicsAugmentedDataset(BrainTumorDataset):
    """Wraps BrainTumorDataset with MRI physics randomization on training samples."""

    def __init__(self, items, transforms=None, target_size=(128, 128), physics_aug: bool = False):
        super().__init__(items, transforms=transforms, target_size=target_size)
        self.physics_aug = physics_aug
        self._rng = np.random.default_rng(42)

    def __getitem__(self, idx):
        if self.physics_aug:
            orig_img = self.items[idx]["image"]
            self.items[idx] = {**self.items[idx], "image": apply_mri_physics_augmentation(orig_img, self._rng)}
            sample = super().__getitem__(idx)
            self.items[idx]["image"] = orig_img
            return sample
        return super().__getitem__(idx)


def _load_split_items(df_subset: pd.DataFrame, prep: MedicalImagePreprocessor, target_size=(128, 128), max_items=None):
    items = []
    rows = df_subset.iloc[:max_items] if max_items else df_subset
    for _, row in rows.iterrows():
        fpath = str(row["file_path"]).replace("\\", "/")
        if not os.path.exists(fpath):
            continue
        raw_img, raw_mask, raw_label, pid = prep.load_mat(fpath)
        norm_img = prep.normalize(raw_img)
        resized_img = cv2.resize(norm_img, target_size, interpolation=cv2.INTER_AREA)
        resized_mask = cv2.resize(raw_mask.astype(np.float32), target_size, interpolation=cv2.INTER_NEAREST)
        items.append({
            "image": resized_img.astype(np.float32),
            "mask": resized_mask.astype(np.float32),
            "label": LABEL_MAP.get(raw_label, 0),
            "patient_id": pid,
        })
    return items


@torch.no_grad()
def _evaluate_loader(model, loader, device):
    model.eval()
    logits_list, labels_list, pred_masks, true_masks = [], [], [], []
    for batch in loader:
        out = model(batch["image"].to(device))
        logits_list.append(out["logits"].cpu())
        labels_list.append(batch["label"].cpu())
        pred_masks.extend(torch.sigmoid(out["seg_mask"]).squeeze(1).cpu().numpy())
        true_masks.extend(batch["mask"].squeeze(1).cpu().numpy())
    return (
        torch.cat(logits_list, dim=0),
        torch.cat(labels_list, dim=0),
        np.array(pred_masks),
        np.array(true_masks),
    )


def run_pipeline(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU-only (switch Colab Runtime to T4 GPU for 30x speedup)"
    print(f"=== Sulcus Elite Training Pipeline | Device: {device.upper()} ({gpu_name}) ===", flush=True)
    splits_path = ROOT / args.splits_csv
    df = pd.read_csv(splits_path)
    prep = MedicalImagePreprocessor(target_size=(128, 128))

    max_items = 24 if args.dry_run else None
    epochs = 1 if args.dry_run else args.epochs
    batch_size = 8 if args.dry_run else args.batch_size

    train_df = df[(df["split"] != "test") & (df["fold"] != args.val_fold)]
    val_df = df[(df["split"] != "test") & (df["fold"] == args.val_fold)]
    test_df = df[df["split"] == "test"]

    train_items = _load_split_items(train_df, prep, max_items=max_items)
    val_items = _load_split_items(val_df, prep, max_items=max_items)
    test_items = _load_split_items(test_df, prep, max_items=max_items)

    dl_kwargs = {"num_workers": 2, "pin_memory": True} if device == "cuda" else {}
    train_loader = DataLoader(
        PhysicsAugmentedDataset(train_items, transforms=get_medical_transforms(True), physics_aug=True),
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_items) >= batch_size,
        **dl_kwargs,
    )
    val_loader = DataLoader(BrainTumorDataset(val_items, transforms=get_medical_transforms(False)), batch_size=batch_size, **dl_kwargs)
    test_loader = DataLoader(BrainTumorDataset(test_items, transforms=get_medical_transforms(False)), batch_size=batch_size, **dl_kwargs)

    model = DualHeadBrainTumorNet(num_classes=3, pretrained=True).to(device)
    base_ckpt = ROOT / args.init_checkpoint
    if base_ckpt.exists():
        ckpt = torch.load(str(base_ckpt), map_location=device)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = DualTaskCompoundLoss()
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_score = -1.0
    out_ckpt = ROOT / ("models/checkpoints/neurovision_dualhead_best.pt" if args.promote else "models/checkpoints/neurovision_dualhead_elite.pt")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            imgs = batch["image"].to(device)
            masks = batch["mask"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)

            target_batch = {"label": labels, "mask": masks}
            if use_amp:
                with torch.amp.autocast("cuda"):
                    out = model(imgs)
                    loss = criterion(out, target_batch)["loss"]
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(imgs)
                loss = criterion(out, target_batch)["loss"]
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item())

        scheduler.step()
        val_logits, val_labels, val_pm, val_tm = _evaluate_loader(model, val_loader, device)
        val_probs = torch.softmax(val_logits, dim=-1).numpy()
        metrics = compute_clinical_metrics(
            val_labels.numpy(), np.argmax(val_probs, axis=-1), val_probs, pred_masks=val_pm, true_masks=val_tm
        )
        val_auroc = metrics.get("overall", {}).get("auroc_macro", 0.0)
        val_dice = metrics.get("segmentation", {}).get("mean_dice_coefficient", 0.0)
        score = 0.5 * val_auroc + 0.5 * val_dice
        print(f"Epoch {epoch}/{epochs} | loss={total_loss/max(1,len(train_loader)):.4f} | val_auroc={val_auroc:.4f} | val_dice={val_dice:.4f}")

        if score >= best_score:
            best_score = score
            torch.save({"model_state_dict": model.state_dict(), "val_metrics": metrics}, str(out_ckpt))

    # Post-hoc validation Temperature Scaling & Energy OOD Calibration
    best_state = torch.load(str(out_ckpt), map_location="cpu")
    model.cpu().load_state_dict(best_state["model_state_dict"])
    val_logits, val_labels, _, _ = _evaluate_loader(model, val_loader, "cpu")
    best_T, best_nll = 1.0, float("inf")
    for t in np.linspace(0.4, 2.0, 81):
        nll = F.cross_entropy(val_logits / float(t), val_labels).item()
        if nll < best_nll:
            best_nll, best_T = nll, float(t)

    # 95th percentile free energy (-T * logsumexp(logits/T)) on validation cohort
    val_energy = (-best_T * torch.logsumexp(val_logits / best_T, dim=-1)).numpy()
    ood_thresh_95 = float(np.percentile(val_energy, 95))

    test_logits, test_labels, test_pm, test_tm = _evaluate_loader(model, test_loader, "cpu")
    test_probs = torch.softmax(test_logits / best_T, dim=-1).numpy()
    test_metrics = compute_clinical_metrics(
        test_labels.numpy(), np.argmax(test_probs, axis=-1), test_probs, pred_masks=test_pm, true_masks=test_tm
    )

    summary = {
        "dry_run": args.dry_run,
        "device": device,
        "checkpoint": str(out_ckpt.relative_to(ROOT)),
        "temperature_T": round(best_T, 3),
        "recommended_ood_threshold_95pct": round(ood_thresh_95, 3),
        "held_out_test_metrics": test_metrics,
    }
    report_path = ROOT / "reports/metrics/elite_training_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    if not args.dry_run:
        from scripts.export_onnx_quantized import export_and_benchmark
        export_and_benchmark(checkpoint_path=str(out_ckpt.relative_to(ROOT)))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--splits-csv", default="data/splits/patient_stratified_5folds.csv")
    p.add_argument("--init-checkpoint", default="models/checkpoints/neurovision_dualhead_best.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--promote", action="store_true", help="Overwrite neurovision_dualhead_best.pt")
    p.add_argument("--dry-run", action="store_true", help="Run fast 1-epoch smoke verification")
    return p.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
