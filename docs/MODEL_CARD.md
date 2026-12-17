# Model Card: Sulcus DualHead 2D Slice Classifier

Format after Mitchell et al. (2019), *Model Cards for Model Reporting*.

## 1. Model details
- **Model:** `neurovision-dualhead-v3` (`DualHeadBrainTumorNet`), checkpoint `models/checkpoints/neurovision_dualhead_best.pt` (SHA-256 in [model_registry.json](../models/model_registry.json)). Supersedes v2 (128 px, CPU-trained). Calibration version **v3.1**: same weights as v3, thresholds refitted on out-of-fold scores (section 4). The v2 → v3 → v3.1 comparison is in [model_history.json](../reports/metrics/model_history.json).
- **Architecture:** ImageNet-pretrained ResNet-34 encoder, attention-gated U-Net decoder (tumour mask), MLP classification head. Input: one 3×256×256 slice.
- **Training:** [train_slice_gpu.py](../scripts/train_slice_gpu.py): full fine-tuning, 40 epochs, AdamW + warm-up/cosine, EMA weights, bf16, on-GPU affine + intensity augmentation; CE (sqrt inverse-frequency weights, label smoothing) + BCE + soft Dice. Trained on folds 1-4. Calibration (v3.1) uses out-of-fold scores: fold 0 from this model, folds 1-4 from same-recipe models trained on the other four folds.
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
| Balanced accuracy | 90.3% (CI 81.4-96.9%) | 86.9% |
| Macro F1 | 0.907 | 0.873 |
| Macro AUROC | 0.985 | 0.978 |
| ECE after temperature (v3.1) | 0.049 (CI 0.017-0.114) | 0.045 |
| Mean Dice / IoU | 0.781 (CI 0.712-0.841) / 0.693 | 0.528 / 0.403 |

| Class | Precision | Recall | F1 | n |
|---|---|---|---|---|
| Meningioma | 0.871 | 0.863 | 0.867 | 117 |
| Glioma | 0.907 | 0.940 | 0.923 | 217 |
| Pituitary | 0.955 | 0.907 | 0.930 | 140 |

CIs: patient-level bootstrap, 2,000 replicates ([slice_calibration.json](../reports/metrics/slice_calibration.json)); with 35 test patients they are wide. Test accuracy (91.1%) is below cross-validation (95.9%): performance varies between patient groups, and one CV fold also scored 92.0%.

**Uncertainty, v3.1 (fitted on out-of-fold scores of all 2,590 training-pool slices / 198 patients, measured once on test):** temperature 0.95; class-conditional (Mondrian) split-conformal sets (LAC, α = 0.05) always include the top class, and cover the true class on 93.5% of test slices (CI 87.4-97.7%; target 95%, not met; meningioma 95.7%, glioma 94.0%, pituitary 90.7%), mean set size 1.07. The Mahalanobis OOD check rejects 4.9% of genuine test slices (CI 2.5-8.0%; design rate 5%). Accepting only confident, single-class, in-distribution slices gives **95.5% accuracy (CI 91.3-98.5%; target 95%, met)** at 89.5% coverage. ECE is 0.042 before and 0.049 after temperature scaling.

**v3 → v3.1 (post-hoc, disclosed):** v3 fitted every threshold on fold 0 alone (488 slices, 40 patients). That fold was easier than the test patients (97% vs 91% accuracy), so on test v3 rejected 9.9% of genuine slices, covered meningioma on only 86.3%, and had ECE 0.053. v3.1 refits the same rules on out-of-fold scores. Fold 0 is scored by the deployed model; each other fold is scored by a model trained without it, using its own Mahalanobis statistics. The change was made after reading v3's test results. The protocol was fixed before the run, and nothing was tuned on test. v3.1 also fixes a set-construction bug that a unit test caught: with per-class thresholds the top class could be missing from its own set (e.g. answer Glioma, set {Meningioma}). The top class is now always included. The test split was read once before and once after that fix; the first read gave coverage 92.8% and selective accuracy 94.7%. Because the thresholds come from fold models rather than the deployed model itself, the conformal guarantee is approximate, and overall coverage is still below 95%.

**Robustness (simulated):** see [physics_robustness_results.json](../reports/metrics/physics_robustness_results.json).

## 5. Limitations and risks
- Single sequence, single slice, trained on one institution's data. **External test** (Kaggle "Brain Tumor MRI Dataset" v2 after removing the 3,038 Figshare slices it contains, read once; [kaggle_v2_results.json](../reports/metrics/external/kaggle_v2_results.json)): on 222 tumour images from other sources, top-1 accuracy 63.1% (CI 56.3-69.4%), ECE 0.274, conformal coverage 75.2% against a 95% target. The OOD check flags 88.7% as unfamiliar; of the 25 it answers, 21 are right. Calibration and conformal sets do not transfer to other sources. CIs are image-level (no patient IDs).
- No "no tumour" class: of 428 tumour-free scans in the external set, 95.6% are refused as unfamiliar and the 19 answered are all reported as glioma (mean confidence 0.96).
- Meningioma remains the weakest class (13.7% missed, mostly called glioma).
- Dice 0.78: masks are estimates; RANO diameters and volume also depend on pixel spacing / slice thickness when the upload is not DICOM.
- The "eloquent cortex resectability" score uses fixed 2D coordinates without atlas registration and is not validated.
- OOD check: Mahalanobis distance on the 512-d embedding (statistics from training folds 1-4; threshold = 95th percentile of out-of-fold scores); it rejects 4.9% of genuine test slices (v3 with fold-0 threshold: 9.9%; v2: 3.8%). Detection on offline proxy OOD sets is in [ood_evaluation.json](../reports/metrics/ood_evaluation.json). On the external test's real T2, FLAIR and CT brain scans it refuses 95.6%, but it also refuses 88.7% of external tumour images, including clean post-contrast T1 slices: it flags a different source, not only a wrong input. Never tested on other-organ MRI.

## 6. Governance
- CI regression gate ([scripts/ci_regression_gate.py](../scripts/ci_regression_gate.py)): leakage = 0, macro AUROC ≥ 0.95, accuracy ≥ 0.85, ECE ≤ 0.05, selective accuracy ≥ 0.90 and conformal coverage ≥ 0.90 (regression floors, not clinical targets), OOD false rejection ≤ 0.08 and worst-case proxy OOD detection ≥ 0.55, B1 robustness AUROC ≥ 0.95. `scripts/verify_serving_parity.py` replays the test split through the production ONNX service and must reproduce these numbers. A missing metric file fails the gate.
- The Docker build refuses to export from a checkpoint whose hash does not match the registry, and fails if the ONNX logits or numpy Grad-CAM differ from PyTorch (max diff 1e-6 at export time). The runtime image has no torch.
- Sessions: guest (read-only) or attending (access code, 8-hour signed sessions); audit log in Azure Table Storage.
