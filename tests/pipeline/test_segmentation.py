"""Stage A: training smoke test (1 epoch, 32^3, CPU), ONNX parity, sliding window, QC score, metrics."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")
pytest.importorskip("onnxruntime")

from src.pipeline._monai import sliding_window_inference  # noqa: E402
from src.pipeline.data.preprocess import preprocess_arrays, save_case  # noqa: E402
from src.pipeline.data.synthetic import make_subject  # noqa: E402
from src.pipeline.segmentation.export import export_onnx, parity_check  # noqa: E402
from src.pipeline.segmentation.metrics import hd95, region_metrics  # noqa: E402
from src.pipeline.segmentation.model import build_model, load_checkpoint, torch_predict_fn  # noqa: E402
from src.pipeline.segmentation.onnx_inference import OnnxSegmenter  # noqa: E402
from src.pipeline.segmentation.qc import tta_flip_qc  # noqa: E402
from src.pipeline.segmentation.regions import labels_to_regions, regions_to_labels  # noqa: E402
from src.pipeline.segmentation.sliding_window import sliding_window_predict  # noqa: E402
from src.pipeline.segmentation.train import train_segmentation  # noqa: E402

TINY = {"roi_size": [32, 32, 32], "init_filters": 8, "blocks_down": [1, 1, 1], "blocks_up": [1, 1],
        "dropout_prob": 0.0, "batch_size": 2, "epochs": 1, "learning_rate": 1e-3, "patches_per_volume": 1,
        "num_workers": 0, "sw_overlap": 0.25}


def test_regions_round_trip():
    seg = np.zeros((8, 8, 8), np.uint8)
    seg[1:7, 1:7, 1:7] = 2
    seg[2:6, 2:6, 2:6] = 3
    seg[3:5, 3:5, 3:5] = 1
    assert (regions_to_labels(labels_to_regions(seg)) == seg).all()


def test_dice_hd95_metrics():
    a = np.zeros((20, 20, 20), bool)
    a[5:15, 5:15, 5:15] = True
    b = np.roll(a, 2, axis=0)
    assert hd95(a, a) == 0.0 and np.isnan(hd95(a, np.zeros_like(a)))
    assert 1.5 <= hd95(a, b) <= 2.5
    m = region_metrics(a.astype(np.uint8) * 2, a.astype(np.uint8) * 2)
    assert m["WT"]["dice"] == 1.0 and m["ET"]["dice"] == 1.0  # both empty ET -> 1


def test_training_smoke_one_epoch_cpu(tmp_path):
    paths = []
    for i in range(3):
        images, seg = make_subject((36, 36, 34), radius=7, rng=np.random.default_rng(i))
        paths.append(save_case(preprocess_arrays(f"s{i}", images, np.eye(4), (1, 1, 1), seg), tmp_path / "data"))
    log = train_segmentation(paths[:2], paths[2:], tmp_path / "run", TINY, device="cpu", seed=0)
    assert len(log["epochs"]) == 1 and np.isfinite(log["epochs"][0]["train_loss"])
    assert "val_dice_WT" in log["epochs"][0]
    model, cfg = load_checkpoint(tmp_path / "run" / "segresnet_best.pt")
    assert cfg["init_filters"] == 8 and isinstance(model, torch.nn.Module)


def test_numpy_sliding_window_matches_monai():
    torch.manual_seed(0)
    model = build_model(TINY).eval()
    image = np.random.default_rng(0).normal(size=(4, 40, 36, 30)).astype(np.float32)
    ours = sliding_window_predict(image, torch_predict_fn(model), (32, 32, 32), overlap=0.25)
    with torch.no_grad():
        ref = sliding_window_inference(torch.from_numpy(image[None]), (32, 32, 32), 1, model, overlap=0.25,
                                       mode="constant")[0].numpy()
    assert ours.shape == ref.shape == (3, 40, 36, 30)
    assert np.abs(ours - ref).max() < 1e-4


def test_onnx_parity_with_torch(tmp_path):
    torch.manual_seed(0)
    model = build_model(TINY).eval()  # random weights
    path = export_onnx(model, tmp_path / "seg.onnx", (32, 32, 32))
    image = np.random.default_rng(1).normal(size=(4, 40, 34, 32)).astype(np.float32)
    diff = parity_check(model, path, image, (32, 32, 32), overlap=0.25)
    assert diff["patch_max_abs_diff"] < 1e-4 and diff["sliding_window_max_abs_diff"] < 1e-4
    out = OnnxSegmenter(path, roi=(32, 32, 32), overlap=0.25).segment(image, with_qc=True)
    assert out["labels"].shape == (40, 34, 32) and 0.0 <= out["qc"]["score"] <= 1.0


def _sphere_probs(image):
    """A flip-equivariant 'model': thresholds channel 0 -> all three regions."""
    m = (image[0] > 0.5).astype(np.float32)
    return np.stack([m, m, m])


def _biased_probs(image):
    """Not flip-equivariant: always marks the low-index half of axis 0 as tumour (where channel 0 > -1)."""
    m = np.zeros(image.shape[1:], np.float32)
    m[: image.shape[1] // 2] = 1.0
    m *= image[0] > -1
    return np.stack([m, m, m])


def test_qc_score_behaviour():
    g = np.stack(np.meshgrid(*[np.arange(24)] * 3, indexing="ij"))
    ball = (np.sqrt(((g - 11.5) ** 2).sum(0)) < 6).astype(np.float32)
    image = np.stack([ball] * 4)
    good = tta_flip_qc(image, _sphere_probs)
    assert good["score"] == pytest.approx(1.0) and not good["empty"] and good["n_predictions"] == 4
    bad = tta_flip_qc(image, _biased_probs)
    assert bad["score"] < 0.8
    empty = tta_flip_qc(np.zeros_like(image), _sphere_probs)
    assert empty["empty"] and empty["score"] == 0.0
