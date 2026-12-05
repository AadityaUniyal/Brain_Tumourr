"""Grad-CAM for the slice model without torch.

The classifier is logits = MLP(GAP(s4)) with MLP = Linear(512,256) -> LayerNorm -> GELU(erf) -> [Dropout] -> Linear(256,3).
Because GAP averages s4 over its H*W positions, d logit_k / d s4[c, i, j] = (d logit_k / d e_c) / (H*W) for every (i, j),
so the Grad-CAM channel weights are the head's input gradient (up to the constant 1/(H*W), which the max-normalisation
removes). That gradient is computed analytically here from the exported head weights.
"""
from __future__ import annotations

import math

import numpy as np

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _erf(x: np.ndarray) -> np.ndarray:
    return np.vectorize(math.erf, otypes=[np.float64])(x)


def head_input_gradient(head: dict, embedding: np.ndarray, cls: int) -> np.ndarray:
    """d logit_cls / d embedding for the exported MLP head (float64 for accuracy)."""
    e = embedding.astype(np.float64)
    w1, b1 = head["w1"].astype(np.float64), head["b1"].astype(np.float64)
    g, eps = head["ln_g"].astype(np.float64), float(head["ln_eps"])
    w2 = head["w2"].astype(np.float64)

    h = w1 @ e + b1
    mu = h.mean()
    var = ((h - mu) ** 2).mean()
    sigma = math.sqrt(var + eps)
    xhat = (h - mu) / sigma
    y = g * xhat + head["ln_b"].astype(np.float64)
    gelu_prime = 0.5 * (1.0 + _erf(y / _SQRT2)) + y * _INV_SQRT_2PI * np.exp(-0.5 * y * y)

    v = w2[cls] * gelu_prime * g  # d logit / d xhat
    grad_h = (v - v.mean() - xhat * (v * xhat).mean()) / sigma
    return w1.T @ grad_h


def grad_cam_from_activations(head: dict, embedding: np.ndarray, last_conv: np.ndarray, cls: int) -> np.ndarray:
    """Grad-CAM map at last_conv resolution [H, W], scaled to [0, 1]."""
    weights = head_input_gradient(head, embedding, cls)
    cam = np.maximum(np.tensordot(weights, last_conv.astype(np.float64), axes=(0, 0)), 0.0)
    peak = cam.max()
    return (cam / peak if peak > 1e-12 else cam).astype(np.float32)
