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
| | 11 | Inputs, outputs, losses | ✅ 3×128×128 slice; class + mask; cross-entropy + Dice-based losses. |
| | 12 | Software / hardware | ✅ PyTorch 2, Python 3.10–3.13, `requirements.txt`. |
| Evaluation | 13 | Metrics | ✅ Accuracy, balanced accuracy, macro F1, AUROC, ECE, Dice/IoU. |
| | 14 | Uncertainty | ⚠️ Calibration fitted on validation only, patient-level bootstrap CIs reported; conformal coverage (91.6%) and selective accuracy (91.8%) miss their 95% targets on test. |
| | 15 | Explainability | ✅ Grad-CAM. |
| | — | External validation | ❌ None: single institution only. |
| Results | 16 | Demographics | ❌ The Figshare dataset has no age/sex data, so subgroup analysis is not possible. |
| | 17 | Detailed performance | ✅ Confusion matrix and per-class metrics in `reports/metrics/benchmark_results.json`. |
| Discussion | 18 | Limitations | ✅ Model card section 5. |
| | 19 | Failure analysis / OOD | ⚠️ Mahalanobis OOD gate benchmarked on 7 offline proxy OOD sets (60–100% detected, 3.8% false rejection); no real other-sequence/modality data; simulated noise robustness reported. |
