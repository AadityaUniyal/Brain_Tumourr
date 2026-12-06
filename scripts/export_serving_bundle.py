"""
Builds the torch-free serving bundle for the 2D slice model (models/serving/):

  slice_model.onnx        FP32 ONNX with four outputs: logits, seg_logits, embeddings, last_conv
  slice_head.npz          weights of the MLP classification head (for Grad-CAM gradients in numpy)
  slice_ood.npz           embedding class means + precision for the Mahalanobis OOD check (copied, sha-checked)
  slice_manifest.json     checkpoint/ONNX sha256, calibration (copied from the .calibration.json), parity checks

Run inside the Docker build stage (torch-cpu) or locally. The script refuses to write a bundle whose ONNX logits or
numpy Grad-CAM differ from PyTorch beyond tolerance, so serving cannot silently drift from the checkpoint.

    python scripts/export_serving_bundle.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.dual_head_net import DualHeadBrainTumorNet  # noqa: E402
from src.serving.gradcam import grad_cam_from_activations  # noqa: E402

CHECKPOINT = ROOT / "models/checkpoints/neurovision_dualhead_best.pt"
CALIBRATION = ROOT / "models/checkpoints/neurovision_dualhead_best.calibration.json"
OOD_STATS = ROOT / "models/checkpoints/neurovision_dualhead_best.ood.npz"
OUT_DIR = ROOT / "models/serving"


class FourOutputWrapper(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base

    def forward(self, x):
        out = self.base(x)
        return out["logits"], out["seg_mask"], out["features"], out["last_conv"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def torch_grad_cam(model: nn.Module, x: torch.Tensor, cls: int) -> np.ndarray:
    """Reference Grad-CAM on encoder_stage4 with autograd (what the old torch predictor computed)."""
    acts = {}
    h = model.encoder_stage4.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    x = x.clone().requires_grad_(False)
    out = model(x)
    a = acts["a"]
    grad = torch.autograd.grad(out["logits"][0, cls], a)[0]
    h.remove()
    w = grad[0].mean(dim=(1, 2))
    cam = torch.relu((w[:, None, None] * a[0]).sum(0)).detach().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def main() -> None:
    import onnxruntime as ort

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = OUT_DIR / "slice_model.onnx"
    head_path = OUT_DIR / "slice_head.npz"

    ckpt = torch.load(str(CHECKPOINT), map_location="cpu", weights_only=False)
    model = DualHeadBrainTumorNet(num_classes=3, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    h, w = (int(v) for v in ckpt.get("target_size", (128, 128)))
    preprocessing_version = int(ckpt.get("preprocessing_version", 1))

    torch.onnx.export(
        FourOutputWrapper(model).eval(),
        torch.randn(1, 3, h, w),
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["mri_tensor"],
        output_names=["logits", "seg_logits", "embeddings", "last_conv"],
        dynamic_axes={k: {0: "batch"} for k in ["mri_tensor", "logits", "seg_logits", "embeddings", "last_conv"]},
        dynamo=False,
    )

    cls = model.classifier
    np.savez(
        head_path,
        w1=cls[0].weight.detach().numpy(), b1=cls[0].bias.detach().numpy(),
        ln_g=cls[1].weight.detach().numpy(), ln_b=cls[1].bias.detach().numpy(), ln_eps=np.float32(cls[1].eps),
        w2=cls[4].weight.detach().numpy(), b2=cls[4].bias.detach().numpy(),
    )

    # Parity: ONNX outputs vs torch, and numpy Grad-CAM vs autograd Grad-CAM, on random and structured inputs.
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    head = dict(np.load(head_path))
    rng = np.random.default_rng(0)
    max_logit_diff, max_seg_diff, max_cam_diff = 0.0, 0.0, 0.0
    for i in range(6):
        x = rng.normal(size=(1, 3, h, w)).astype(np.float32) * (0.5 + i * 0.3)
        logits, seg, emb, conv = sess.run(None, {"mri_tensor": x})
        with torch.no_grad():
            ref = model(torch.from_numpy(x))
        max_logit_diff = max(max_logit_diff, float(np.abs(logits - ref["logits"].numpy()).max()))
        max_seg_diff = max(max_seg_diff, float(np.abs(seg - ref["seg_mask"].numpy()).max()))
        c = int(np.argmax(logits[0]))
        cam_np = grad_cam_from_activations(head, emb[0], conv[0], c)
        cam_t = torch_grad_cam(model, torch.from_numpy(x), c)
        max_cam_diff = max(max_cam_diff, float(np.abs(cam_np - cam_t).max()))

    parity = {
        "max_abs_logit_diff": round(max_logit_diff, 6),
        "max_abs_seg_logit_diff": round(max_seg_diff, 6),
        "max_abs_gradcam_diff": round(max_cam_diff, 6),
    }
    print(json.dumps(parity, indent=2))
    if max_logit_diff > 1e-3 or max_seg_diff > 1e-2 or max_cam_diff > 1e-3:
        onnx_path.unlink(missing_ok=True)
        raise SystemExit(f"Parity check failed: {parity}")

    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    ckpt_sha = sha256(CHECKPOINT)
    if calibration.get("checkpoint_sha256") != ckpt_sha:
        raise SystemExit("Calibration file was fitted on a different checkpoint; rerun scripts/calibrate_slice_model.py")
    if calibration["ood"].get("ood_stats_sha256") != sha256(OOD_STATS):
        raise SystemExit("OOD statistics do not match the calibration file; rerun scripts/calibrate_slice_model.py")
    import shutil

    shutil.copyfile(OOD_STATS, OUT_DIR / "slice_ood.npz")

    manifest = {
        "model_id": "neurovision-dualhead-v3" if preprocessing_version >= 2 else "neurovision-dualhead-v2",
        "class_names": ["Meningioma", "Glioma", "Pituitary"],
        "input_size": [h, w],
        "preprocessing_version": preprocessing_version,
        "checkpoint_sha256": ckpt_sha,
        "onnx_sha256": sha256(onnx_path),
        "head_sha256": sha256(head_path),
        "calibration": calibration,
        "parity_vs_pytorch": parity,
    }
    (OUT_DIR / "slice_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote serving bundle to {OUT_DIR}")


if __name__ == "__main__":
    main()
