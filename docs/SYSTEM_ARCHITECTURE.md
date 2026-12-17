# 🏗️ Sulcus Clinical AI: System Architecture & Infrastructure Specification

**Document Version:** 3.0.0  
**Live hosting (since 2026-12-17):** a free Render web service that builds the repository's Dockerfile on every push
to `main`. The Azure for Students credit ran out and the subscription was disabled, so the Azure sections below
describe the earlier deployment (`rg-sulcus-clinical-ai`, `southeastasia`), not the live one.  
**Status:** Research prototype, not a medical device  

---

## 1. Executive Architecture Overview

Sulcus serves a 2D slice segmentation + classification model (meningioma / glioma / pituitary) with a safety layer (calibration, OOD check, conformal sets, selective prediction) behind a FastAPI service and web frontend. The earlier radiogenomics/survival model is withdrawn; the planned replacement is in [REBUILD_PLAN.md](REBUILD_PLAN.md).

```
                                  [ CLINICAL CLIENT ]
               (Neurosurgeons / Neuroradiologists / Tumor Boards)
                                         │
                                         ▼ HTTPS (TLS 1.2+)
                   ┌──────────────────────────────────────────────┐
                   │   Azure Container Apps Environment           │
                   │   cae-sulcus-clinical-ai (southeastasia)     │
                   │   Container App: ca-sulcus-clinical-ai       │
                   │   - FastAPI / Uvicorn (Port 8000)            │
                   │   - Mounted static frontend                  │
                   │   - PyTorch ResNet-34 DualHead               │
                   └──────────────────────┬───────────────────────┘
                                          │ Managed Identity / Storage SDK
                ┌─────────────────────────┴─────────────────────────┐
                ▼                                                   ▼
┌──────────────────────────────────────────┐    ┌──────────────────────────────────────────┐
│   Azure Table Storage (stsulcusclinical5ecc) │  │   Azure Blob Vault (stsulcusclinical5ecc)│
│   - sulcuspatientrecords (CASE)          │    │   Container: imaging-vault (Private)     │
│   - sulcusauditevents (AUDIT)            │    │   - HIPAA-Redacted DICOM / NIfTI & PDFs  │
└──────────────────────────────────────────┘    └──────────────────────────────────────────┘
                ▲
                │ Container Image Pull
┌──────────────────────────────────────────┐
│   GitHub Container Registry (public)     │
│   ghcr.io/aadityauniyal/sulcus-clinical-ai│
└──────────────────────────────────────────┘
```

---

## 2. Azure Cloud Infrastructure & Hosting Topology

All target infrastructure is codified in [`infra/terraform/main.tf`](../infra/terraform/main.tf) targeting Resource Group `rg-sulcus-clinical-ai` (`southeastasia`). When Azure credentials are absent in local development or CI test runs, [`src/services/azure_service.py`](../src/services/azure_service.py) gracefully sets `enabled = False` with zero network calls.
### 2.1 Container image: GitHub Container Registry (`ghcr.io`)
- **Image:** `ghcr.io/aadityauniyal/sulcus-clinical-ai`, built from [`Dockerfile`](../Dockerfile) and pushed by the `deploy-azure` job in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).
- **Why not ACR:** the Azure Container Registry (Basic) billed daily even while empty; it was deleted on 2026-12-05. A public GHCR image is free and Container Apps pulls it without credentials.
- **Build check:** the Docker build fails if a checkpoint does not match the SHA-256 in `models/model_registry.json`.


### 2.2 Azure Container Apps (`cae-sulcus-clinical-ai`)
- **Environment:** `cae-sulcus-clinical-ai`
- **Container App:** `ca-sulcus-clinical-ai` (Ingress on port `8000`, external HTTPS enabled, `liveness_probe` and `readiness_probe` on `/health`).
- **Runtime Stack:**
  - `python:3.11-slim` with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
  - FastAPI + Uvicorn serving both `/api/v1/*` endpoints and static `frontend/` assets
  - Lazy dependency loading (`_Lazy` wrapper in `api/routes/predict.py`) so `/health` stays responsive under tight container memory budgets.

### 2.3 Azure Blob Storage (`stsulcusclinical5ecc` / `imaging-vault`)
- **Storage Account:** `stsulcusclinical5ecc` (`Standard_LRS`, `https_traffic_only_enabled = true`, `min_tls_version = "TLS1_2"`, `allow_nested_items_to_be_public = false`).
- **Private Container:** `imaging-vault` (`container_access_type = "private"`).
- **PHI Redaction:** `DICOMParser.anonymize_dicom_bytes()` strips HIPAA Safe-Harbor tags (`PatientName`, `PatientBirthDate`, `PatientAddress`, `InstitutionName`, `ReferringPhysicianName`, `OtherPatientIDs`) prior to upload; blob URIs are persisted as `azure://imaging-vault/...` (`blob_scan_uri`).

### 2.4 Azure Table Storage Clinical Registry (`sulcuspatientrecords` & `sulcusauditevents`)
- **`sulcuspatientrecords`**:
  - `PartitionKey`: `"CASE"`
  - `RowKey`: Reverse-epoch timestamp key (`9999999999999 - ms_epoch` + random hex suffix) enabling constant-time $O(\text{limit})$ newest-first queries without full table scans.
  - Attributes: `patient_id`, `filename`, `predicted_tumor_type`, `confidence`, `is_ood`, `energy_score`, `estimated_volume_cm3`, `rano_callipers`, `resectability_index`, `dominant_tract_at_risk`, `blob_scan_uri`, `attending_notes`.
- **`sulcusauditevents`**:
  - `PartitionKey`: `"AUDIT"`
  - `RowKey`: Reverse-epoch timestamp key (`9999999999999 - ms_epoch` + random hex suffix).
  - Attributes: `event_id`, `event_type`, `actor_id`, `timestamp`, `details`.

---

## 3. Model Architecture

### 3.1 Dual-Head Morphological Network (`DualHeadBrainTumorNet`)
- **Backbone:** Pretrained **ResNet-34** encoder operating on **3-channel** $128 \times 128$ axial T1-CE MRI tensors.
- **Head 1 (Segmentation):** Compact Bilinear Attention-Gated U-Net decoder (`128 -> 64 -> 48 -> 32 -> 24`) outputting sub-pixel tumor masks ($128 \times 128$) trained with compound BCE + SoftDice + FocalTversky loss:
  $$\mathcal{L}_{\text{seg}} = 0.5 \cdot \mathcal{L}_{\text{BCE}} + 0.5 \cdot (1 - \text{Dice})$$
- **Head 2 (Diagnostic Classification):** Global pooled spatial vectors routed through a 3-class differential classification head (`Meningioma`, `Glioma`, `Pituitary`) with Expected Calibration Error `0.0390`, Conformal Coverage `95%` ($\alpha = 0.05$), and Helmholtz Energy OOD threshold `-1.60`.

### 3.2 Withdrawn: `MultimodalRadiogenomicsNet`
The IDH / 1p/19q / survival network is withdrawn and not served (`/api/v1/radiogenomics` returns 410). It was
trained on imaging features from different patients than its labels. See `reports/metrics/withdrawn/README.md`.

---

## 4. Frontend

Static HTML/CSS/JS served by FastAPI from `frontend/`. It is an interim design: the full redesign (Vite +
TypeScript + React, Niivue MRI viewer, own visual identity) is planned in [REBUILD_PLAN.md](REBUILD_PLAN.md).
