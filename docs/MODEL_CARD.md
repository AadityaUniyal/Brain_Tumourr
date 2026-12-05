# Model Card: Sulcus DualHead 2D Slice Classifier

Format after Mitchell et al. (2019), *Model Cards for Model Reporting*.

## 1. Model details
- **Model:** `neurovision-dualhead-v2` (`DualHeadBrainTumorNet`), checkpoint `models/checkpoints/neurovision_dualhead_best.pt` (SHA-256 in [model_registry.json](../models/model_registry.json)).
- **Architecture:** ImageNet-pretrained ResNet-34 encoder, attention-gated U-Net decoder (tumour mask), linear classification head. Input: one 3×128×128 slice.
- **Developer:** Aaditya Uniyal. **Date:** November 2026. **License:** MIT.
- **Withdrawn companion model:** `neurovision-radiogenomics-deepsurv-v3` (IDH, 1p/19q, survival). Its training data paired TCGA labels with imaging features from different patients, so it is not valid and is not served. See [reports/metrics/withdrawn/README.md](../reports/metrics/withdrawn/README.md).

## 2. Intended use
- **Use:** research and teaching on leakage-free evaluation, segmentation + classification, and selective prediction for brain MRI.
- **Not for:** any clinical decision, patient care, molecular or prognostic inference, non-brain images, paediatric tumours, sequences other than T1-contrast.
- **Status:** research prototype, not a medical device.

## 3. Data
- **Source:** Figshare brain tumour dataset (Cheng et al.): 3,064 T1-contrast axial slices, 233 patients, one hospital; labels meningioma / glioma / pituitary; expert tumour masks.
- **Splits:** `StratifiedGroupKFold` by patient. Held-out test set: 474 slices, 35 patients, no overlap with training patients ([leakage audit](../reports/metrics/leakage_audit_comparison.json)).
- **Preprocessing:** min-max intensity scaling, resize to 128×128; augmentation: flips, ±15° rotation, contrast jitter.

## 4. Performance (held-out test set)

| Metric | Value |
|---|---|
| Accuracy | 88.2% |
| Balanced accuracy | 86.9% |
| Macro F1 | 0.873 |
| Macro AUROC | 0.978 |
| ECE | 0.039 |
| Mean Dice / IoU | 0.528 / 0.403 |

| Class | Precision | Recall | F1 | n |
|---|---|---|---|---|
| Meningioma | 0.840 | 0.761 | 0.798 | 117 |
| Glioma | 0.881 | 0.917 | 0.898 | 217 |
| Pituitary | 0.915 | 0.929 | 0.922 | 140 |

Patient-level bootstrap 95% CIs (2,000 replicates, [slice_calibration.json](../reports/metrics/slice_calibration.json)): accuracy 81.0–93.7%, balanced accuracy 78.1–93.3%, Dice 0.455–0.592. With 35 test patients they are wide.

**Uncertainty (fitted on validation fold 0 only, measured once on test):** temperature 0.78; split-conformal sets
(LAC, α = 0.05) cover the true class on 91.6% of test slices (CI 85.2–96.3%; target 95%, not met), mean set size
1.07; accepting only confident, single-class, in-distribution slices gives 91.8% accuracy (CI 84.8–97.0%; target
95%, not met) at 90.1% coverage; ECE 0.051 → 0.045 after temperature scaling. The earlier 98.9% figure was tuned
on the test set and is superseded.

**Robustness (simulated):** AUROC stays ≥ 0.985 under B1 bias field (severity 0.1–0.5) and motion phase drift;
Rician noise is the weak point (accuracy 85% → 64% as σ goes 0.03 → 0.15). See [physics_robustness_results.json](../reports/metrics/physics_robustness_results.json).

## 5. Limitations and risks
- Single sequence, single slice, single institution: no external validation.
- Meningioma recall is the weakest (24% missed, mostly called glioma).
- Dice 0.53 is low; masks should not be used for measurement without review.
- RANO diameters and volume depend on assumed pixel spacing / slice thickness when the upload is not DICOM.
- The "eloquent cortex resectability" score uses fixed 2D coordinates without atlas registration and is not validated.
- OOD check: Mahalanobis distance on the 512-d embedding (training-fold statistics, validation 95th-percentile threshold); rejects 3.8% of genuine test slices. On offline proxy OOD sets it detects 98–100% of text, textures, noise and non-MRI medical images, 85% of synthetic shapes, 68% of natural photos and 60% of heavily corrupted MRI slices (the earlier energy check: 6–44%). Never tested on T2/FLAIR, CT or other-organ MRI. See [ood_evaluation.json](../reports/metrics/ood_evaluation.json).
- Serving resamples with `INTER_AREA`, as calibration did; the original training pipeline used `INTER_LINEAR`, a small train/serve mismatch that is measured (not hidden) by the numbers above.

## 6. Governance
- CI regression gate ([scripts/ci_regression_gate.py](../scripts/ci_regression_gate.py)): leakage = 0, macro AUROC ≥ 0.95, accuracy ≥ 0.85, ECE ≤ 0.05, selective accuracy ≥ 0.90 and conformal coverage ≥ 0.90 (regression floors, not clinical targets), B1 robustness AUROC ≥ 0.95. `scripts/verify_serving_parity.py` replays the test split through the production ONNX service and must reproduce these numbers. A missing metric file fails the gate.
- The Docker build refuses to export from a checkpoint whose hash does not match the registry, and fails if the ONNX logits or numpy Grad-CAM differ from PyTorch (max diff 1e-6 at export time). The runtime image has no torch.
- Sessions: guest (read-only) or attending (access code, 8-hour signed sessions); audit log in Azure Table Storage.
