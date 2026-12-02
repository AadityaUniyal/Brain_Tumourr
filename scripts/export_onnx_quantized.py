"""
Exports DualHeadBrainTumorNet to ONNX FP32 and ONNX Runtime INT8 (dynamic quantization),
then benchmarks CPU inference latency, model size, and numerical parity.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.dual_head_net import DualHeadBrainTumorNet


class ONNXDualHeadWrapper(nn.Module):
    """Adapts DualHeadBrainTumorNet dict output to a tuple (logits, seg_mask) for ONNX export."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor):
        out = self.base_model(x)
        return out["logits"], out["seg_mask"]


def _bench_latency(fn, runs: int = 20, warmup: int = 3):
    for _ in range(warmup):
        fn()
    times_ms = []
    last_out = None
    for _ in range(runs):
        t0 = time.perf_counter()
        last_out = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
    }, last_out


def export_and_benchmark(
    checkpoint_path: str = "models/checkpoints/neurovision_dualhead_best.pt",
    out_dir: str = "models/onnx",
    runs: int = 20,
):
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_path = ROOT / out_dir
    out_path.mkdir(parents=True, exist_ok=True)
    fp32_path = out_path / "sulcus_dualhead_fp32.onnx"
    int8_path = out_path / "sulcus_dualhead_int8.onnx"

    base_model = DualHeadBrainTumorNet(num_classes=3, pretrained=False)
    ckpt_file = ROOT / checkpoint_path
    if ckpt_file.exists():
        ckpt = torch.load(str(ckpt_file), map_location="cpu")
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        base_model.load_state_dict(state)
    base_model.eval()
    wrapper = ONNXDualHeadWrapper(base_model).eval()

    dummy = torch.randn(1, 3, 128, 128, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["mri_tensor"],
        output_names=["logits", "seg_mask"],
        dynamic_axes={"mri_tensor": {0: "batch"}, "logits": {0: "batch"}, "seg_mask": {0: "batch"}},
        dynamo=False,
    )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    # Measure sizes
    pt_size_mb = round(ckpt_file.stat().st_size / (1024 * 1024), 2) if ckpt_file.exists() else round(
        sum(p.numel() * p.element_size() for p in base_model.parameters()) / (1024 * 1024), 2
    )
    fp32_size_mb = round(fp32_path.stat().st_size / (1024 * 1024), 2)
    int8_size_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)

    # Benchmark PyTorch FP32
    def run_pt():
        with torch.no_grad():
            l, s = wrapper(dummy)
            return l.numpy(), s.numpy()

    pt_stats, (pt_logits, pt_mask) = _bench_latency(run_pt, runs=runs)

    # Benchmark ONNX FP32 & INT8
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
    ort_fp32 = ort.InferenceSession(str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_int8 = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    np_in = dummy.numpy()

    fp32_stats, (fp32_logits, fp32_mask) = _bench_latency(
        lambda: ort_fp32.run(None, {"mri_tensor": np_in}), runs=runs
    )
    int8_stats, (int8_logits, int8_mask) = _bench_latency(
        lambda: ort_int8.run(None, {"mri_tensor": np_in}), runs=runs
    )

    report = {
        "input_shape": [1, 3, 128, 128],
        "runs": runs,
        "pytorch_fp32": {"size_mb": pt_size_mb, **pt_stats},
        "onnx_fp32": {
            "size_mb": fp32_size_mb,
            **fp32_stats,
            "max_logit_mae": round(float(np.mean(np.abs(pt_logits - fp32_logits))), 6),
        },
        "onnx_int8": {
            "size_mb": int8_size_mb,
            **int8_stats,
            "size_reduction_pct": round((1.0 - int8_size_mb / max(fp32_size_mb, 0.01)) * 100.0, 1),
            "speedup_vs_pytorch": round(pt_stats["p50_ms"] / max(int8_stats["p50_ms"], 0.01), 2),
            "top1_agreement": bool(int(np.argmax(pt_logits)) == int(np.argmax(int8_logits))),
            "logit_mae": round(float(np.mean(np.abs(pt_logits - int8_logits))), 5),
            "mask_mae": round(float(np.mean(np.abs(pt_mask - int8_mask))), 5),
        },
    }

    bench_dir = ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "onnx_benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    export_and_benchmark()
