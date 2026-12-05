"""Patient-matched 3D glioma workup pipeline (see docs/PIPELINE.md).

Stages: data (manifests, leakage guards, preprocessing) -> segmentation -> features
-> models (hierarchical WHO CNS5 heads, survival) -> uncertainty -> evaluation -> cases.

Design rule: model inputs are built only from MRI-derived features plus age and sex of the
*same subject*, joined by subject_id. Post-surgical information (grade, histology, cohort
label such as LGG/GBM) can never reach a model: see data/labels.py and models/feature_sets.py.
"""
