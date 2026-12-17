# CLAIM Checklist: Sulcus 2D Slice Classifier
*(Checklist for Artificial Intelligence in Medical Imaging, Mongan et al., Radiology: AI 2020)*

Scope: the served DualHead 2D slice model only. The radiogenomics/survival model is withdrawn and not covered.
✅ = met, ⚠️ = partial, ❌ = not yet met.

| Section | # | Topic | Status |
| :--- | :--- | :--- | :--- |
| Title / Abstract | 1 | Identified as AI in medical imaging | ✅ Research prototype for 2D brain MRI segmentation + 3-class classification. |
| | 2 | Structured summary | ✅ README and model card. |
| Introduction | 3 | Clinical problem and population | ⚠️ Adult brain tumours (meningioma, glioma, pituitary) on one T1-contrast slice; this is a simplified version of the real pre-operative question. |
| | 4 | Intended role | ✅ Research only; not for clinical decisions. |
| Data | 5 | Sources | ✅ Figshare (Cheng et al.): 233 patients, 3,064 slices, one institution. |
| | 6 | Eligibility | ⚠️ Inherited from the public dataset; no further criteria applied. |
| | 7 | De-identification | ✅ Public de-identified data; DICOM uploads scrubbed of PHI tags before archival. |
| | 8 | Ground truth | ✅ Dataset-provided labels and expert tumour masks. |
| | 9 | Partitioning and leakage | ✅ Patient-level `StratifiedGroupKFold`; 0 patients shared between train and test. |
| Model | 10 | Architecture | ✅ ResNet-34 encoder + attention-gated U-Net decoder + classification head. |
| | 11 | Inputs, outputs, losses | ✅ 3×256×256 slice; class + mask; cross-entropy + Dice-based losses. |
| | 12 | Software / hardware | ✅ PyTorch 2, Python 3.10–3.13, `requirements.txt`. |
| Evaluation | 13 | Metrics | ✅ Accuracy, balanced accuracy, macro F1, AUROC, ECE, Dice/IoU. |
| | 14 | Uncertainty | ⚠️ Calibration fitted on out-of-fold scores only, patient-level bootstrap CIs reported; on test, selective accuracy 95.5% meets its 95% target, conformal coverage 93.5% misses it. On the external set coverage falls to 75.2%. |
| | 15 | Explainability | ✅ Grad-CAM. |
| | — | External validation | ⚠️ One external set: Kaggle "Brain Tumor MRI Dataset" v2 after removing its Figshare copies (222 tumour, 428 tumour-free images; no patient IDs, mixed sequences, labels unreviewed). Accuracy 63.1% vs 91.1% internal; the OOD check refuses most of it. See README "External test". |
| Results | 16 | Demographics | ❌ The Figshare dataset has no age/sex data, so subgroup analysis is not possible. |
| | 17 | Detailed performance | ✅ Confusion matrix and per-class metrics in `reports/metrics/benchmark_results.json`. |
| Discussion | 18 | Limitations | ✅ Model card section 5. |
| | 19 | Failure analysis / OOD | ⚠️ Mahalanobis OOD gate benchmarked on 7 offline proxy OOD sets (97–100% detected, 4.9% false rejection) and on real T2/FLAIR/CT brain scans from the external set (95.6% refused); it also refuses 88.7% of external tumour images. Simulated noise robustness reported. |
