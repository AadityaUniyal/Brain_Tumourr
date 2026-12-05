# Withdrawn results: TCGA radiogenomics and survival

These files are kept for transparency only. **Do not cite or reuse these numbers.**

## Why they are invalid

`scripts/train_multimodal_survival.py` (and the `_stratified` variant) built the training data like this:

1. Molecular labels (IDH, 1p/19q) and survival came from TCGA LGG/GBM patients (cBioPortal).
2. Imaging features came from the Figshare dataset, which holds **different patients** from a different hospital.
3. Each TCGA patient got the features of a randomly chosen Figshare patient, plus 5% noise.
   Because Figshare label 1 is meningioma, "GBM" patients were given meningioma features.
4. The model also received `is_gbm` as an input. The curation script set every GBM patient to IDH-wildtype and
   non-codeleted, and filled missing labels with 0, so part of the target was given as a feature.

So the imaging inputs carried no information about the patient they were attached to, and the reported
performance (C-index 0.819, IDH AUROC 0.918, 1p/19q AUROC 0.750) came from age and the cohort label.
The repo's own outputs show this: SHAP ranks age and grade far above every imaging feature, and the
age/grade-driven classical baselines matched or beat the deep model.

## What replaces it

A patient-matched pipeline (multi-sequence 3D MRI and molecular labels from the same patients, external test
on a different institution), described in `docs/REBUILD_PLAN.md`.
