"""
Inference engine, XAI, conformal uncertainty, and OOD detection.

Exports resolve lazily (PEP 562) so that numpy-only modules such as tumor_quantification can be imported in the
torch-free serving image.
"""
import importlib

_EXPORTS = {
    "ClinicalPredictor": "src.inference.predictor",
    "GradCAM": "src.inference.explainability",
    "EnergyOODDetector": "src.inference.ood_detector",
    "ConformalPredictor": "src.inference.conformal",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
