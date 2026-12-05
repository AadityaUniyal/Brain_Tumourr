# Sulcus: Validation Notes (research prototype)

**Status:** Research prototype, not a medical device. Reporting follows the CLAIM checklist where possible.  
**Evaluated Cohort:** 474 slices from 35 unseen patients (Figshare, single institution)  
**Zero-Leakage Certification:** Patient-Level Group K-Fold Isolation (0.00% Patient Leakage)

---

## 1. Zero-Leakage Patient Partitioning Certification

Standard academic literature routinely suffers from severe slice-level data leakage:
- Naive `train_test_split` randomly partitions 2D slices. Because an axial MRI scan contains 15–30 contiguous slices per patient, adjacent slices leak into both the training and test sets.
- Models trained under naive slice splitting memorize unique patient skull shapes and ventricular morphology rather than generalized pathology.

### Empirical Audit:
| Splitting Protocol | Total Patients | Test Cohort Size | Leaked Patients into Training | Leakage Rate | Generalizability |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard Slice Split** | 233 | 181 patients | **179 patients** | **98.9%** | ❌ **Invalid (Memorization)** |
| **Sulcus Group K-Fold** | 233 | 35 patients | **0 patients** | **0.00%** | ✅ **Certified Valid** |

---

## 2. Dual-Head Morphological Diagnostic Performance

Evaluated strictly on held-out patients that the neural weights have never encountered:

| Metric | Measured Value | Clinical Interpretation & Diagnostic Relevance |
| :--- | :---: | :--- |
| **Macro AUROC** | **0.9775** | Superior discrimination between Glioma, Meningioma, and Pituitary Adenoma |
| **Overall Accuracy** | **88.19%** | Multi-class diagnostic generalization on raw unharmonized scans |
| **Balanced Accuracy** | **86.88%** | Equalized diagnostic recall across imbalanced tumor prevalence |
| **Glioma F1-Score** | **89.84%** | Sensitivity 91.71%, Precision 88.05% on high-risk infiltrative lesions |
| **Pituitary F1-Score** | **92.20%** | Sensitivity 92.86%, Precision 91.55% on sellar/parasellar lesions |
| **Meningioma F1-Score** | **79.82%** | Precision 83.96%, Sensitivity 76.07% on extra-axial dural masses |
| **Mean Dice Coefficient** | **0.5276** | Attention-gated sub-pixel contour segmentation of primary tumor mass |
| **Expected Calibration Error (ECE)** | **0.0390** | Natural probability calibration; predicted confidences mirror true accuracy |
| **Selective Diagnostic Accuracy** | **91.80%** (CI 84.8–97.0%) | On the 90.1% of slices accepted. Thresholds fitted on validation; 95% target not met |
| **Conformal Set Coverage** | **91.56%** (CI 85.2–96.3%) | Split conformal, α = 0.05, fitted on validation; 95% target not met |

---

## 3. RANO (Response Assessment in Neuro-Oncology) Metrology

In clinical trials and tumor board deliberations, volumetric estimates alone are insufficient without standardized 2D bidirectional callipers:

### 3.1 Mathematical Formulation
1. **Primary Tumor Major Axis ($D_{\max}$)**:
   The maximal Euclidean distance between any two contour vertices on the convex hull $\mathcal{H}$:
   $$D_{\max} = \max_{p, q \in \mathcal{H}} \| p - q \|_2 \cdot s_{\text{pixel}}$$
   where $s_{\text{pixel}}$ is the DICOM pixel spacing in mm.

2. **Perpendicular Minor Cross-Diameter ($D_{\perp}$)**:
   The maximal distance between contour points along a vector orthogonal to the major axis:
   $$D_{\perp} = \max_{u, v \in \mathcal{H}, (u - v) \perp (p - q)} \| u - v \|_2 \cdot s_{\text{pixel}}$$

3. **Bidirectional Product ($cm^2$)**:
   $$\text{Area}_{\text{RANO}} = \frac{D_{\max} \times D_{\perp}}{100} \text{ cm}^2$$

### 3.2 Clinical Trial Response Criteria:
- **Complete Response (CR):** Disappearance of all enhancing lesions sustained for $\ge 4$ weeks.
- **Partial Response (PR):** $\ge 50\%$ decrease in bidirectional product compared to baseline.
- **Stable Disease (SD):** Does not qualify for CR, PR, or Progression.
- **Progressive Disease (PD):** $\ge 25\%$ increase in bidirectional product or appearance of new lesions.

---

## 4. Molecular status & survival: withdrawn

The previously reported IDH AUROC 0.918, 1p/19q AUROC 0.750 and C-index 0.819 are invalid: the imaging features
came from different patients than the TCGA labels, and the GBM cohort label was an input. See
`reports/metrics/withdrawn/README.md`. A patient-matched replacement is planned in `docs/REBUILD_PLAN.md`.

---

## 5. Conformal prediction, OOD check and abstention

The model abstains (flags the slice for human review) instead of answering when it is unsure:
- **Non-conformity score (split conformal, LAC):** $s(x, y) = 1 - \hat p_y(x)$ on temperature-scaled softmax.
  $\hat q$ is the $\lceil (n+1)(1-\alpha) \rceil / n$ quantile of validation scores, and the prediction set is
  $C(x) = \{y : 1 - \hat p_y(x) \le \hat q\}$, targeting $P(Y \in C(X)) \ge 1 - \alpha$ with $\alpha = 0.05$.
- **OOD score (Mahalanobis):** $d(x) = \min_c (h(x) - \mu_c)^\top \Sigma^{-1} (h(x) - \mu_c)$ on the 512-d embedding $h(x)$,
  with class means $\mu_c$ and a shrunk shared covariance $\Sigma$ from training folds 1–4; a slice is out of distribution
  when $d(x)$ is above the 95th percentile of validation distances. (It replaced the logit energy score, which missed
  most proxy OOD inputs; see `reports/metrics/ood_evaluation.json`.)
- **Decision rule:** accept only if the set is a single class, the Mahalanobis distance is in-distribution, and the top
  probability is at least the confidence threshold. Everything else is shown with its reasons and marked for review.
  Accepted predictions are still research output, not a sign-off.
  - All thresholds (temperature 0.78, q̂ = 0.685, Mahalanobis 118.1, confidence 0.34) are fitted on validation fold 0. On test: coverage 91.6%, selective accuracy 91.8% at 90.1% coverage, 3.8% of genuine slices rejected as OOD. The guarantee assumes exchangeability between validation and test slices, which patient clustering weakens; the shortfall is reported, not tuned away.
