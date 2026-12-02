"""
Data processing, patient grouping, and dataset loaders.
"""
from src.data.preprocessor import MedicalImagePreprocessor
from src.data.dataset import BrainTumorDataset, get_medical_transforms

__all__ = [
    "MedicalImagePreprocessor",
    "BrainTumorDataset",
    "get_medical_transforms",
    "generate_patient_stratified_splits",
]


def __getattr__(name):
    # The split helpers pull in pandas + scikit-learn (~90 MB). Only training needs them, so the
    # inference server imports them lazily (PEP 562) instead of on `import src.data`.
    if name == "generate_patient_stratified_splits":
        from src.data.split import generate_patient_stratified_splits
        return generate_patient_stratified_splits
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
