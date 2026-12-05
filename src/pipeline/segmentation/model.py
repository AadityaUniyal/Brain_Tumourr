"""SegResNet construction and checkpoint I/O (torch side)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .._monai import SegResNet

IN_CHANNELS = 4   # t1, t1ce, t2, flair (in that order)
OUT_CHANNELS = 3  # ET, TC, WT sigmoid channels


def model_kwargs(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """SegResNet keyword arguments from the `segmentation` config section."""
    return dict(
        spatial_dims=3,
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS,
        init_filters=int(cfg.get("init_filters", 16)),
        blocks_down=tuple(cfg.get("blocks_down", (1, 2, 2, 4))),
        blocks_up=tuple(cfg.get("blocks_up", (1, 1, 1))),
        dropout_prob=float(cfg.get("dropout_prob", 0.0)),
    )


def build_model(cfg: Mapping[str, Any]) -> torch.nn.Module:
    """SegResNet. init_filters must be a multiple of 8 (GroupNorm with 8 groups)."""
    return SegResNet(**model_kwargs(cfg))


def divisor(cfg: Mapping[str, Any]) -> int:
    """Spatial size divisor required by the network (2 ** number of downsamplings)."""
    return 2 ** (len(tuple(cfg.get("blocks_down", (1, 2, 2, 4)))) - 1)


def save_checkpoint(model: torch.nn.Module, cfg: Mapping[str, Any], path: str | Path, extra: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "model_cfg": dict(cfg), "extra": extra or {}}, path)
    return path


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[torch.nn.Module, dict]:
    """Rebuild the model from a checkpoint written by save_checkpoint; returns (model in eval mode, cfg)."""
    ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
    model = build_model(ckpt["model_cfg"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["model_cfg"]


def torch_predict_fn(model: torch.nn.Module, device: str = "cpu"):
    """numpy-in/numpy-out batch predictor for sliding_window.sliding_window_predict."""
    model = model.to(device).eval()

    @torch.no_grad()
    def fn(batch: np.ndarray) -> np.ndarray:
        return model(torch.from_numpy(np.ascontiguousarray(batch)).float().to(device)).cpu().numpy()

    return fn
