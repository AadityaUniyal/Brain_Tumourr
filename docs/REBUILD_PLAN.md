# Sulcus Rebuild Plan: Pre-operative Glioma Workup Pipeline

Status: draft for review · Date: 2026-12-05

## 0. Goal and constraints

**Problem we solve.** Before surgery, a patient with a suspected diffuse glioma gets a multi-sequence MRI.
The decisions that matter (how aggressive the resection, what to expect, which trial) depend on
the WHO CNS5 integrated diagnosis (IDH status, 1p/19q co-deletion) and prognosis, which today are only
known after tissue is taken. Sulcus estimates them from the pre-operative MRI of the *same patient*,
says how sure it is, and refuses when it should not be trusted.

**What makes it hard to replicate** (the defensible part, not the buzzwords):
1. A chained pipeline: 3D segmentation → region-wise features → hierarchical WHO CNS5 prediction → survival.
2. Uncertainty that propagates through the chain: a bad segmentation makes the downstream answer abstain.
3. Honest multi-site evaluation: train on one institution, test on a different one, with cross-dataset
   leakage audited (public glioma datasets overlap with each other).
4. Every metric compared against a strong non-imaging baseline (age + sex). If MRI doesn't beat it, we say so.

**Inputs allowed at prediction time:** MRI (T1, T1-contrast, T2, FLAIR), age, sex.
**Not allowed:** histological grade, LGG/GBM cohort label, or anything else only known after surgery.
(The old model used `is_gbm`, which leaks the answer.)

**Budget:** everything free except the remaining Azure for Students credit, which is used only for deployment.

---

## 1. Free-tier stack

| Job | Tool | Cost |
|---|---|---|
| Training (GPU) | Kaggle Notebooks (primary), Google Colab (backup) | Free (weekly GPU quota, check current limits) |
| Processed data storage | Kaggle private datasets + local disk | Free |
| Experiment tracking | MLflow (local files) committed as summaries, or W&B free tier | Free |
| Code, CI | GitHub public repo + GitHub Actions | Free for public repos |
| Container image registry | GitHub Container Registry (ghcr.io), public image | Free; **replaces Azure ACR** |
| 3D medical deep learning | MONAI (SegResNet) or nnU-Net | Free, open source |
| Radiomics | PyRadiomics (IBSI-aligned) | Free |
| Inference runtime | ONNX Runtime (CPU) | Free |
| Browser MRI viewer | Niivue (WebGL NIfTI viewer) | Free, open source |
| Hosting API + frontend | Azure Container Apps (consumption, scale to zero) | Mostly covered by the monthly free grant |
| Imaging files + reports | Azure Blob (existing `imaging-vault`) | Cents per month |
| Audit log + registry | Azure Table Storage (existing) | Cents per month |
| Login | Container Apps built-in auth with GitHub provider (or Entra if the GEU tenant allows app registration) | Free |

Not using: Supabase (adds a second vendor, doesn't help training), Azure ML (student GPU quota is
usually zero and would burn the credit), Azure Static Web Apps Standard (paid linked backend).

---

## 2. Data

| Dataset | Use | Labels | Notes to verify before use |
|---|---|---|---|
| BraTS 2021 (~1,251 adult glioma cases, 4 sequences, expert masks) | Stage A segmentation training | Subregion masks | Includes TCGA and (likely) UCSF cases → **must exclude any subject that appears in our molecular test sets** using the BraTS ID mapping file |
| UCSF-PDGM (TCIA, ~500 pre-op diffuse gliomas, 3T) | Stage C development (train + internal CV) | IDH, 1p/19q (partial), MGMT, survival | Check license/DUA on TCIA, exact label completeness |
| TCGA-GBM / TCGA-LGG MRI (TCIA) + BraTS-TCGA expert segmentations + cBioPortal labels | **External test only**, never trained on | IDH, 1p/19q, OS from cBioPortal (real patient match by TCGA barcode) | Multi-site, mixed 1.5T/3T: a real distribution shift |
| Figshare (current) | Retired from the main product | 3-class | Keep in the repo as the leakage-audit case study |

**Leakage controls (written as tests, run in CI):**
- Patient-level splits only; no patient in two splits, checked by ID.
- Cross-dataset overlap audit: BraTS ↔ TCGA ↔ UCSF-PDGM subject mapping; overlapping subjects removed
  from Stage A training if they are in a Stage C test set.
- Scalers, feature selection, thresholds and conformal calibration fit inside training folds only.
- Label sanity: no imputing IDH = 0 for missing labels (the old curation did this). Missing = excluded or
  handled as missing.

**Preprocessing (local CPU, once):** use the co-registered, skull-stripped versions where provided;
resample to 1 mm isotropic, crop to brain bounding box, per-sequence z-score inside the brain mask,
save as compressed NIfTI/npz. Upload the processed set as a private Kaggle dataset (check size limits;
downsample or crop further if needed).

---

## 3. ML pipeline

### Stage A: 3D tumour segmentation
- Model: MONAI SegResNet on 128³ patches (fits a free T4/P100); nnU-Net 3d_fullres as a stretch goal if GPU time allows.
- Output: enhancing tumour, necrotic core, oedema.
- Metrics: Dice and HD95 per subregion on a held-out BraTS split and on TCGA (external).
- **Segmentation QC score:** test-time augmentation (flips) disagreement → estimated quality. Low QC ⇒ downstream abstains.

### Stage B: Features
- Radiomics: PyRadiomics on each subregion × each sequence (shape, first-order, GLCM/GLRLM/GLSZM),
  fixed bin width, settings file committed for reproducibility.
- Volumetrics: subregion volumes and ratios (e.g. enhancing fraction, necrosis fraction, oedema/core ratio).
- Location: tumour centroid relative to the brain mask, hemisphere, midline crossing, distance to ventricles
  (stretch: MNI atlas registration with ANTsPy for lobe assignment; IDH-mutant gliomas favour frontal lobe).
- Deep features: pooled Stage A encoder embeddings (compared, not assumed, to help).

### Stage C: WHO CNS5 hierarchical prediction + prognosis
- Head 1: P(IDH-mutant).
- Head 2: P(1p/19q co-deleted | IDH-mutant), trained only on IDH-mutant cases (that is how WHO CNS5 is defined).
- Combine into the integrated diagnosis: IDH-wt glioblastoma / IDH-mut astrocytoma / IDH-mut, 1p/19q-codeleted oligodendroglioma.
- Optional Head 3: MGMT methylation. Public results on MRI-only MGMT are weak (RSNA-MICCAI 2021 winners
  were near chance); report honestly or drop it.
- Survival: Cox model (and DeepSurv only if it beats Cox) with age, sex and predicted/feature-based imaging risk.
- Model choice: start with regularised logistic regression and gradient boosting (LightGBM) on features;
  deep end-to-end only if it beats them on the external set.

### Required baselines (every result table has these rows)
1. Age + sex only.
2. Volumetrics only.
3. Full pipeline.
4. For survival: age + sex Cox vs full.

### Evaluation
- Internal: 5-fold patient-level CV on UCSF-PDGM.
- External: TCGA, untouched until the final run (one shot, recorded).
- Metrics: AUROC with bootstrap 95% CI, balanced accuracy, calibration (ECE + reliability plot, Brier),
  C-index and time-dependent AUC, decision curve analysis for IDH.
- Subgroups: age bands, sex, site/scanner field strength.
- Failure analysis: look at the 20 worst external errors, write down why.

### Stage D: Safety layer (reusing existing code where sound)
- Conformal prediction sets per label (class-conditional), calibrated on the training-site calibration split,
  coverage re-measured on the external set (it may drop under shift: report it).
- Abstain if: segmentation QC low, conformal set not a singleton, or input out of distribution
  (missing sequence, wrong orientation, non-glioma such as meningioma).
- Model card + CLAIM checklist rewritten from the real numbers.

### Export for serving
- Stage A → ONNX FP32 (sliding-window inference in numpy); verify parity with PyTorch.
- Stage C → scikit-learn/LightGBM pickles or ONNX (tiny).
- Registry entry with sha256 for every artefact (Dockerfile check already exists).

---

## 4. Application redesign

**Who uses it:** (1) a reviewer/examiner exploring demo cases with no login; (2) a signed-in user uploading a
case; (3) an admin reading the audit log.

**Stack:** Vite + TypeScript + React, Niivue for the MRI viewer, built to static files and served by FastAPI
from the same container (one origin, no CORS, built-in auth covers both). Own visual identity: remove the
Polpharma Biologics branding and assets, the three.js bottle and the Lenis scroll effects.

**Screens:**
1. **Case library:** precomputed public demo cases (from the external test set), each with ground truth shown
   after the prediction.
2. **Case viewer:** 4-sequence Niivue viewer, segmentation overlay per subregion with toggles and opacity,
   volumes table, QC badge.
3. **Integrated diagnosis panel:** probabilities with calibrated intervals, conformal set, abstain state shown
   clearly, top contributing features (SHAP) in plain language.
4. **Prognosis panel:** predicted survival curve with uncertainty band, versus age/sex-only baseline curve.
5. **Upload:** NIfTI/DICOM folders for the 4 sequences + age/sex, async job with progress, PHI scrub before storage,
   banner: research use only, no real patient data.
6. **Report:** PDF export (existing reportlab code, rewritten for new outputs).
7. **Evidence:** the honest results tables, baselines, external-test numbers, limitations, model card.
8. **Admin:** audit events, registry (attending role only).

**API (FastAPI, slimmed):**
`GET /health` · `GET /cases` · `GET /cases/{id}` · `POST /jobs` (upload) · `GET /jobs/{id}` ·
`GET /cases/{id}/report.pdf` · `GET /evidence` · `GET /audit` (admin).
Old Figshare `/diagnose` and the invalid `/radiogenomics` endpoints are removed.

---

## 5. Azure deployment (credit-wise)

Current state (checked 2026-12-05, subscription "Azure for Students"): resource group `rg-sulcus-clinical-ai`
holds storage account `stsulcusclinical5ecc`, ACR `acrsulcusclinical5ecc` (Basic; deleted 2026-12-05, it was empty), Container Apps
environment `cae-sulcus-clinical-ai` (consumption), Log Analytics workspace (30-day retention, **no daily cap**).
No container app is deployed yet.

| Change | Why |
|---|---|
| Push images to ghcr.io, **delete ACR** | ACR Basic bills every day (~USD 5/month) whether used or not; GHCR is free for public images |
| Container app: min replicas 0, max 1, 2 vCPU / 4 GiB | Scale to zero costs nothing idle; one replica keeps the in-process job queue correct; 3D inference needs the memory |
| Log Analytics daily cap ~0.1 GB, retention 30 days | Prevents a log flood from eating credit |
| Budget alert at e.g. 50% / 80% / 100% of a monthly limit | Early warning |
| Managed identity → Blob/Table (RBAC roles), disable shared-key access | No storage keys in the app |
| Built-in auth (GitHub provider; Entra if allowed), allow-list for attending role, anonymous access only to demo routes | Fixes the "anyone is attending" hole; uploads need login so strangers cannot burn compute |
| Slim image: no torch, ONNX Runtime + numpy + minimal deps | Smaller image ⇒ fast cold start from zero |
| Precompute demo-case outputs, store in Blob | Most visits cost almost no compute |
| Terraform updated to match (ACR removed, app + identity + budget added) | Reproducible |

Expected spend: Container Apps usage should stay inside the monthly free grant at demo traffic
(check current grant on the pricing page); storage and logs are cents. Check remaining credit in the Azure
portal Education hub before and after the first week.

Cold start: first request after idle waits for the container to start; the frontend shows a "waking up"
state. Measure it after the slim image is built.

---

## 6. Order of work

| Phase | Work | Where |
|---|---|---|
| 0 | Remove invalid radiogenomics claims and endpoint from README/registry; fix auth hole; remove Polpharma assets; Azure cost guards (log cap, budget, ACR → GHCR) | Local + Azure |
| 1 | Dataset access, download, overlap audit, preprocessing, splits, leakage tests | Local CPU |
| 2 | Stage A segmentation + QC | Kaggle GPU |
| 3 | Stage B features | Kaggle CPU / local |
| 4 | Stage C models + baselines + internal CV; then one-shot external TCGA test | Local / Kaggle |
| 5 | Safety layer, calibration, failure analysis, model card | Local |
| 6 | Export ONNX, parity tests, slim serving image | Local + GitHub Actions |
| 7 | Frontend redesign (can start in parallel with phase 2 using mocked API responses) | Local |
| 8 | Deploy to Azure Container Apps, auth, monitoring | Azure |
| 9 | Write-up: results, limitations, demo video | — |

**Definition of done:** a public URL showing demo cases end to end; an Evidence page whose numbers come from
the one-shot external test with CIs and baselines; CI enforcing leakage tests and the regression gate; Azure
spend inside the credit with alerts set.

## 7. Open decisions
1. Deadline and who evaluates (sets how far Stage A/B stretch goals go).
2. Entra vs GitHub login (depends on whether GEU's tenant lets students register apps).
3. Whether to request UCSF-PDGM / TCGA imaging access now (download size and terms are the long pole).
