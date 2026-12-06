# Model Card: Sulcus DualHead 2D Slice Classifier

Format after Mitchell et al. (2019), *Model Cards for Model Reporting*.

## 1. Model details
- **Model:** `neurovision-dualhead-v3` (`DualHeadBrainTumorNet`), checkpoint `models/checkpoints/neurovision_dualhead_best.pt` (SHA-256 in [model_registry.json](../models/model_registry.json)). Supersedes v2 (128 px, CPU-trained); the v2 → v3 comparison is in [model_history.json](../reports/metrics/model_history.json).
- **Architecture:** ImageNet-pretrained ResNet-34 encoder, attention-gated U-Net decoder (tumour mask), MLP classification head. Input: one 3×256×256 slice.
- **Training:** [train_slice_gpu.py](../scripts/train_slice_gpu.py): full fine-tuning, 40 epochs, AdamW + warm-up/cosine, EMA weights, bf16, on-GPU affine + intensity augmentation; CE (sqrt inverse-frequency weights, label smoothing) + BCE + soft Dice. Trained on folds 1-4; fold 0 held out for calibration.
- **Developer:** Aaditya Uniyal. **Date:** December 2026. **License:** MIT.
- **Withdrawn companion model:** `neurovision-radiogenomics-deepsurv-v3` (IDH, 1p/19q, survival). Its training data paired TCGA labels with imaging features from different patients, so it is not valid and is not served. See [reports/metrics/withdrawn/README.md](../reports/metrics/withdrawn/README.md).

## 2. Intended use
- **Use:** research and teaching on leakage-free evaluation, segmentation + classification, and selective prediction for brain MRI.
- **Not for:** any clinical decision, patient care, molecular or prognostic inference, non-brain images, paediatric tumours, sequences other than T1-contrast.
- **Status:** research prototype, not a medical device.

## 3. Data
- **Source:** Figshare brain tumour dataset (Cheng et al.): 3,064 T1-contrast axial slices, 233 patients, one hospital; labels meningioma / glioma / pituitary; expert tumour masks.
- **Splits:** `StratifiedGroupKFold` by patient. Held-out test set: 474 slices, 35 patients, no overlap with training patients ([leakage audit](../reports/metrics/leakage_audit_comparison.json)).
- **Preprocessing:** min-max intensity scaling, `INTER_AREA` resize to 256×256, ImageNet normalisation `(x - mean) / std` (manifest `preprocessing_version: 2`). v1 divided the [0, 1] image by 255 a second time; that bug is fixed and versioned in serving.

## 4. Performance

**5-fold patient-level cross-validation** (training pool only; [cv_v3.json](../reports/metrics/cv_v3.json)): accuracy 95.9% (SD 2.3%), macro F1 0.948 (SD 0.033), Dice 0.783 (SD 0.038). Fold accuracies 92.0-97.3%.

**Held-out test set** (measured once, [benchmark_results.json](../reports/metrics/benchmark_results.json)):

| Metric | v3 | v2 |
|---|---|---|
| Accuracy | 91.1% (CI 84.0-96.7%) | 88.2% |
| Balanced accuracy | 90.4% (CI 81.4-96.9%) | 86.9% |
| Macro F1 | 0.907 | 0.873 |
| Macro AUROC | 0.985 | 0.978 |
| ECE after temperature | 0.053 (CI 0.015-0.118) | 0.045 |
| Mean Dice / IoU | 0.781 (CI 0.712-0.841) / 0.693 | 0.528 / 0.403 |

| Class | Precision | Recall | F1 | n |
|---|---|---|---|---|
| Meningioma | 0.871 | 0.863 | 0.867 | 117 |
| Glioma | 0.907 | 0.940 | 0.923 | 217 |
| Pituitary | 0.955 | 0.907 | 0.930 | 140 |

CIs: patient-level bootstrap, 2,000 replicates ([slice_calibration.json](../reports/metrics/slice_calibration.json)); with 35 test patients they are wide. Test accuracy (91.1%) is below cross-validation (95.9%): performance varies between patient groups, and one CV fold also scored 92.0%.

**Uncertainty (fitted on validation fold 0 only, measured once on test):** temperature 0.92; class-conditional (Mondrian) split-conformal sets (LAC, α = 0.05) cover the true class on 92.2% of test slices (CI 85.2-97.4%; target 95%, not met; meningioma 86.3%, glioma 96.3%, pituitary 90.7%), mean set size 1.00; accepting only confident, single-class, in-distribution slices gives **95.1% accuracy (CI 90.0-98.6%; target 95%, met)** at 90.1% coverage. ECE is 0.042 before and 0.053 after temperature scaling: the temperature, fitted on an easy validation fold (about 97% accuracy), slightly over-sharpens on test.

**Why the guarantees fall short:** every threshold is fitted on fold 0 (488 slices, 40 patients), which is easier than the test patients. Conformal and OOD guarantees assume the two are exchangeable; here they are not quite. A better protocol, calibrating on out-of-fold predictions from all five folds, is the next step and would be reported as a post-hoc change.

**Robustness (simulated):** see [physics_robustness_results.json](../reports/metrics/physics_robustness_results.json).

## 5. Limitations and risks
- Single sequence, single slice, single institution: no external validation.
- Meningioma remains the weakest class (13.7% missed, mostly called glioma).
- Dice 0.78: masks are estimates; RANO diameters and volume also depend on pixel spacing / slice thickness when the upload is not DICOM.
- The "eloquent cortex resectability" score uses fixed 2D coordinates without atlas registration and is not validated.
- OOD check: Mahalanobis distance on the 512-d embedding (training-fold statistics, validation 95th-percentile threshold); it rejects 9.9% of genuine test slices (v2: 3.8%). Detection on offline proxy OOD sets is in [ood_evaluation.json](../reports/metrics/ood_evaluation.json). Never tested on T2/FLAIR, CT or other-organ MRI.

## 6. Governance
- CI regression gate ([scripts/ci_regression_gate.py](../scripts/ci_regression_gate.py)): leakage = 0, macro AUROC ≥ 0.95, accuracy ≥ 0.85, ECE ≤ 0.05, selective accuracy ≥ 0.90 and conformal coverage ≥ 0.90 (regression floors, not clinical targets), B1 robustness AUROC ≥ 0.95. `scripts/verify_serving_parity.py` replays the test split through the production ONNX service and must reproduce these numbers. A missing metric file fails the gate.
- The Docker build refuses to export from a checkpoint whose hash does not match the registry, and fails if the ONNX logits or numpy Grad-CAM differ from PyTorch (max diff 1e-6 at export time). The runtime image has no torch.
- Sessions: guest (read-only) or attending (access code, 8-hour signed sessions); audit log in Azure Table Storage.
