"""
Data processing, patient grouping, and dataset loaders.

Exports resolve lazily (PEP 562): the dataset/transforms pull in torch and albumentations, which the torch-free
serving image does not install, so `import src.data.preprocessor` must not import them.
"""
import importlib

_EXPORTS = {
    "MedicalImagePreprocessor": "src.data.preprocessor",
    "BrainTumorDataset": "src.data.dataset",
    "get_medical_transforms": "src.data.dataset",
    "generate_patient_stratified_splits": "src.data.split",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
