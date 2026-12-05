# Patient-matched 3D glioma pipeline (`src/pipeline`)

Status (2026-12-05): **code complete and tested on synthetic volumes only. No model has been trained on real
data, and there are no results.** Nothing in this document is a performance claim.

The pipeline implements Stages A to D of `docs/REBUILD_PLAN.md`: 3D segmentation, features, hierarchical
WHO CNS5 prediction with survival, uncertainty with abstention, and evaluation. It writes the
`pipeline_3d` summary and the demo case folders described in `docs/API_V2_CONTRACT.md`.

## 1. How it prevents the mistake that sank the previous model

`reports/metrics/withdrawn/README.md` describes the failure: imaging features came from *different
patients* than the labels, and the GBM cohort label was a model input. The code is built so neither
can happen:

| Rule | Where it is enforced |
|---|---|
| Features and labels come from the same subject | `features/extract.py`: each feature row carries the `subject_id` stored *inside* the preprocessed file; `join_features_labels` joins one-to-one on `subject_id` and raises on duplicates or unknown subjects. `extract_features.py` asserts the file's ID equals the manifest ID. No code path pairs subjects any other way. |
| No post-surgical inputs (grade, histology, LGG/GBM cohort) | `data/labels.py` `assert_no_forbidden_columns`: a manifest with such a column is rejected; `dataset` may not be `TCGA-GBM`/`TCGA-LGG`. `models/feature_sets.py` builds model inputs from a whitelist (`age`, `sex_male`, `vol__*`, `loc__*`, `rad__*`) and re-checks the forbidden list. |
| Missing labels stay missing | `data/labels.py`: unknown or blank values become NaN, never a class. IDH-missing subjects are left out of the IDH head. |
| 1p/19q only for IDH-mutant | `codel_target` is NaN unless IDH-mutant; `HierarchicalWHOClassifier.fit` asserts it. |
| Patient-level splits; external set never trained on | `data/splits.py` (`make_splits`, `assert_no_leakage`, `assert_training_rows_not_external`, called by every trainer). `train_heads.py` drops external rows before anything else. |
| Cross-dataset overlap (BraTS contains TCGA cases) | `data/overlap.py`: union-find over mapping tables; subjects linked to the external set are marked `excluded`. |
| Preprocessing fit inside training folds | sklearn `Pipeline` (imputer, scaler, feature selection, classifier); thresholds from inner CV on training rows; conformal and OOD calibrated on the separate `calib` split. |
| One-shot external test | `evaluation/oneshot.py`: `evaluate.py` refuses a second run unless `--force`, and records every run with the sha256 of the external manifest rows and the model bundle. |

All of these are covered by tests in `tests/pipeline/`.

## 2. Getting data access (you have to do this yourself)

Nothing is downloaded by this code. Each dataset has its own terms; **verify the current terms, licence and
citation requirements on the hosting site before downloading**, and never redistribute the images publicly
(keep any Kaggle dataset you make from them private).

| Dataset | Role | Hosted at (verify) | Notes to verify |
|---|---|---|---|
| BraTS 2021 (Task 1 training data) | Stage A segmentation training | The RSNA-ASNR-MICCAI BraTS 2021 challenge data was distributed through Synapse (registration required); community copies exist on Kaggle (check their licence) | Labels 1/2/4 (NCR/ED/ET). A mapping from BraTS 2021 IDs to earlier BraTS / TCGA IDs is needed for the overlap audit; earlier releases shipped this as `name_mapping.csv`. Find the 2021 equivalent. |
| UCSF-PDGM | Development (internal CV + calibration) | The Cancer Imaging Archive (TCIA), collection "UCSF-PDGM" | Licence/DUA, metadata file name and column names, ID zero-padding, OS unit (days?), whether a "BraTS21 ID" column exists (useful as the BraTS mapping table). |
| TCGA-GBM and TCGA-LGG pre-operative MRI with expert segmentations | External test only | TCIA analysis result for the pre-operative TCGA-GBM/LGG scans with segmentations (Bakas et al., Scientific Data 2017) | File naming (`_t1Gd`, `_GlistrBoost_ManuallyCorrected`), which cases have manually corrected masks. |
| TCGA molecular and survival labels | External test labels | cBioPortal (TCGA LGG and GBM studies; export a clinical TSV) or published TCGA glioma tables | Column names, IDH/1p19q encoding. Merge both studies into one TSV keyed by patient barcode, and **drop the study/cohort column**: the loader would reject a cohort column anyway. |

## 3. Folder-layout assumptions you must check

All path patterns and column names live in `configs/pipeline/dataset_layouts.yaml`. They were written from
memory, not checked against the files. Run each `build_manifest.py` with `--dry-run` and confirm the subject
count, the missing-file counts and the label value counts before going further.

- BraTS 2021: `<root>/BraTS2021_XXXXX/BraTS2021_XXXXX_{t1,t1ce,t2,flair,seg}.nii.gz`, label 4 = enhancing.
- UCSF-PDGM: `<root>/UCSF-PDGM-XXXX_nifti/UCSF-PDGM-XXXX_{T1,T1c,T2,FLAIR,tumor_segmentation}.nii.gz`;
  metadata `<root>/UCSF-PDGM-metadata_v2.csv` with columns `ID, Age at MRI, Sex, IDH, 1p/19q, MGMT status, OS,
  1-dead 0-alive`; OS in days; metadata IDs may use 3-digit padding (normalised before the join).
- TCGA: `<root>/TCGA-XX-XXXX/TCGA-XX-XXXX_<date>_{t1,t1Gd,t2,flair,GlistrBoost_ManuallyCorrected}.nii.gz`;
  labels `<root>/tcga_clinical.tsv` with columns `Patient ID, Diagnosis Age, Sex, IDH status, 1p/19q status,
  MGMT status, Overall Survival (Months), Overall Survival Status`.
- Value vocabularies (`label_vocab`): any spelling not listed becomes *missing*. Add the spellings you see.
- Preprocessing assumes the four sequences of a subject are co-registered on one voxel grid and skull-stripped
  (it checks the grid and refuses otherwise).

## 4. Commands

Install: `pip install -r requirements-train.txt` (plus torch; CPU wheel locally, preinstalled on Kaggle).

### 4.1 Synthetic smoke run (no data needed, about 5-10 minutes on CPU)

```bash
P=scripts/pipeline; S=/tmp/sulcus_synth      # any scratch folder outside the repo
python $P/make_synthetic_dataset.py --out $S/raw --n-ucsf 40 --n-tcga 10
```
then run 4.2 with `--root $S/raw/{brats,ucsf,tcga}`, the mapping `$S/raw/brats_to_tcga.csv`,
`train_segmentation.py --smoke --device cpu`, `train_heads.py --n-bootstrap 50`, and all outputs under `$S`.
Numbers from this run are meaningless (random labels, a 1-epoch model) and must not be reported.

### 4.2 Real run

```bash
P=scripts/pipeline; W=data/pipeline     # data/ is the local working area; do not commit images
# 1. manifests (check --dry-run output first)
python $P/build_manifest.py --dataset brats2021 --root <BRATS_ROOT> --out $W/manifests/brats.csv
python $P/build_manifest.py --dataset ucsf_pdgm --root <UCSF_ROOT>  --out $W/manifests/ucsf.csv
python $P/build_manifest.py --dataset tcga      --root <TCGA_ROOT>  --out $W/manifests/tcga.csv
# 2. overlap audit (mapping tables: BraTS<->TCGA, BraTS<->UCSF)
python $P/audit_overlap.py --manifests $W/manifests/brats.csv $W/manifests/ucsf.csv $W/manifests/tcga.csv \
  --mapping BraTS2021,TCGA,<brats_tcga_mapping.csv>[,<brats_col>,<tcga_col>] \
  --mapping BraTS2021,UCSF-PDGM,<ucsf_metadata.csv>,<BraTS21 ID column>,<ID column> \
  --out-report $W/overlap_report.json --out-manifest $W/combined.csv
# 3. patient-level splits (+ leakage checks)
python $P/make_splits.py --manifest $W/combined.csv --overlap-report $W/overlap_report.json --out $W/splits.csv
# 4. preprocessing (local CPU, once)
python $P/preprocess.py --manifest $W/splits.csv --out-dir $W/processed
# 5. Stage A on Kaggle: upload $W/processed/*.npz for seg_train/seg_val subjects + splits.csv as a PRIVATE
#    Kaggle dataset, run notebooks/kaggle_train_segmentation.ipynb, download segresnet.onnx(.json)
# 6. segmentation + features for dev / calib / external_test (local CPU, ONNX Runtime)
python $P/extract_features.py --manifest $W/splits.csv --data-dir $W/processed \
  --onnx models/pipeline/segresnet.onnx --pred-dir $W/pred --out $W/features.csv
# 7. internal CV of all models and baselines + final bundle (never sees external rows)
python $P/train_heads.py --features $W/features.csv --manifest $W/splits.csv --out-dir $W/heads
# 8. ONE-SHOT external test (refuses a second run unless --force, which is recorded)
python $P/evaluate.py --features $W/features.csv --manifest $W/splits.csv --bundle $W/heads/bundle.joblib \
  --internal-summary $W/heads/internal_cv_summary.json --out reports/metrics/pipeline/summary.json
# 9. demo cases for the web app (external-test subjects only)
python $P/export_demo_cases.py --manifest $W/splits.csv --features $W/features.csv --data-dir $W/processed \
  --pred-dir $W/pred --bundle $W/heads/bundle.joblib --onnx-meta models/pipeline/segresnet.onnx.json \
  --cases-dir cases --n 10
```

Stage A also runs locally with `--device cpu`, but full 128^3 training is only practical on a GPU.

### 4.3 Outputs

| Step | Output |
|---|---|
| build_manifest | manifest CSV (schema in `src/pipeline/data/manifest.py`) |
| audit_overlap | `overlap_report.json` (groups, exclusions), combined manifest with `split = excluded` |
| make_splits | manifest with `split` (seg_train, seg_val, dev, calib, external_test, excluded) and `cv_fold` |
| preprocess | `<subject_id>.npz` (image (4,X,Y,Z) float32, brain_mask, seg, affine, spacing, subject_id) |
| train_segmentation | `segresnet_best.pt`, `segresnet_last.pt`, `train_log.json` (per-epoch loss, Dice/HD95 for ET/TC/WT) |
| export_segmentation_onnx | `segresnet.onnx`, `segresnet.onnx.json` (sha256, roi, parity numbers) |
| extract_features | `features.csv` (vol__, loc__, rad__, qc__, prov__ columns); predicted label maps + QC in `--pred-dir` |
| train_heads | `internal_cv_summary.json`, `bundle.joblib` (+ `.sha256`) |
| evaluate | `reports/metrics/pipeline/summary.json` (the `pipeline_3d` shape, validated by `evaluation/report.validate_summary`), `external_test_record.json` |
| export_demo_cases | `cases/<case_id>/case.json` + `t1,t1ce,t2,flair,seg.nii.gz` (validated by `src/pipeline/cases.validate_case_json`) |

Every result table contains the required baselines: age+sex logistic, volumetrics-only logistic, full logistic,
full gradient boosting; and Cox age+sex vs Cox full.

## 5. What is implemented, stubbed, or untested

**Implemented and unit-tested on synthetic data:** manifests and loaders, label curation, forbidden-feature
guard, overlap audit, patient-level splits and leakage assertions, preprocessing, SegResNet training loop
(1-epoch CPU smoke test), numpy sliding window (matches MONAI's), ONNX export with torch/ONNX parity,
TTA-flip QC score, Dice/HD95, volumetrics, location, numpy radiomics subset (sphere volume vs analytic value),
hierarchical heads, Cox survival, Mondrian conformal (coverage test), Mahalanobis OOD, abstention, bootstrap CIs,
ECE/reliability, decision curves, C-index, time-dependent AUC, subgroup tables, summary.json writer, one-shot
guard, case.json writer and validator. The full CLI chain was run end to end on the synthetic dataset.

**Untested on real data (all of it).** In particular: the layout patterns, the label vocabularies, memory/time
on full-size volumes, whether 128^3 SegResNet fits a Kaggle GPU with the configured batch size, whether TTA-flip
QC correlates with true Dice (check this on seg_val before trusting the QC threshold of 0.80), the OOD threshold,
and conformal coverage under the UCSF to TCGA shift.

**Not implemented / stubbed:**
- PyRadiomics backend: written but untested (PyRadiomics did not build on Python 3.13 here). The default numpy
  backend implements first-order, shape and GLCM only (no GLRLM/GLSZM) and is not IBSI-validated.
- Location: no atlas registration, so no lobe assignment and no distance to ventricles; the midline is the
  sagittal plane through the brain-mask centroid.
- Deep encoder features, nnU-Net, DeepSurv, LightGBM (sklearn HistGradientBoosting is used), MGMT head.
- Explanations only for the logistic model (coefficient x standardised value), not SHAP.
- Subgroups by site; no field-strength column yet. The `/api/v2/cases` list thumbnail is not produced.
- Survival internal CV pools out-of-fold risks across folds (risk scales differ slightly between folds).
- Failure analysis of the worst external errors and the model card are manual steps.
- DICOM input: NIfTI only.

## 6. Configuration

`configs/pipeline/pipeline.yaml` (splits, preprocessing, segmentation, feature, model, uncertainty, evaluation
settings) and `configs/pipeline/dataset_layouts.yaml` (paths and vocabularies). Values are starting points,
not tuned results.

## 7. Tests

```bash
python -m pytest tests/pipeline -q -p no:cacheprovider
```
Synthetic data only. Most of the runtime is importing torch and MONAI. `src/pipeline/_monai.py` hides
optional MONAI integrations (transformers, tensorflow, mlflow) during import, because importing them took
30 to 60 s on the development machine.
