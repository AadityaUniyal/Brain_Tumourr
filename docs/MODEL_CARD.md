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

Confidence intervals are not yet reported; with 35 test patients they are wide.

**Selective prediction:** 98.9% accuracy at 58.2% coverage, intercepting 94.4% of errors. The threshold was tuned
on the test set itself, so this is optimistic; it must be re-tuned on validation data.

**Robustness (simulated):** AUROC stays ≥ 0.985 under B1 bias field (severity 0.1–0.5) and motion phase drift;
Rician noise is the weak point (accuracy 85% → 64% as σ goes 0.03 → 0.15). See [physics_robustness_results.json](../reports/metrics/physics_robustness_results.json).

## 5. Limitations and risks
- Single sequence, single slice, single institution: no external validation.
- Meningioma recall is the weakest (24% missed, mostly called glioma).
- Dice 0.53 is low; masks should not be used for measurement without review.
- RANO diameters and volume depend on assumed pixel spacing / slice thickness when the upload is not DICOM.
- The "eloquent cortex resectability" score uses fixed 2D coordinates without atlas registration and is not validated.
- OOD energy threshold (−1.60) was not validated against a curated set of non-brain or corrupted images.

## 6. Governance
- CI regression gate ([scripts/ci_regression_gate.py](../scripts/ci_regression_gate.py)): leakage = 0, macro AUROC ≥ 0.95, accuracy ≥ 0.85, ECE ≤ 0.05, selective accuracy ≥ 0.95, B1 robustness AUROC ≥ 0.95. A missing metric file fails the gate.
- Docker build refuses to start if the checkpoint hash does not match the registry.
- Sessions: guest (read-only) or attending (access code, 8-hour signed sessions); audit log in Azure Table Storage.
