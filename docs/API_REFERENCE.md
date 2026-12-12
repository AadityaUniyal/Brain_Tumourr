# 📡 Sulcus Clinical AI: Production API Reference

**Protocol:** HTTP / HTTPS (TLS 1.2+ on Azure Container Apps)  
**Local Base URL:** `http://localhost:8000`  
**Azure Target Environment:** `cae-sulcus-clinical-ai` (`rg-sulcus-clinical-ai`, `southeastasia`)  
**Content-Type:** `application/json` / `multipart/form-data`

The web app uses the `/api/v2` routes; the live interactive reference is at
[`/docs`](https://ca-sulcus-clinical-ai.livelyocean-cfe138db.southeastasia.azurecontainerapps.io/docs). `/health`,
`/api/v2/meta` and the OpenAPI schema all report the version from `api/version.py`.

---

## 1. System Health & Telemetry

### `GET /health` & `GET /api/v1/health`
Returns infrastructure and model execution telemetry without eagerly importing heavy ML dependencies.

**Request:**
```bash
curl -X GET "http://localhost:8000/api/v1/health"
```

**Response (200 OK — `HealthResponse`):**
```json
{
  "status": "healthy",
  "app_name": "Sulcus Clinical AI",
  "version": "3.0.0",
  "device": "cpu",
  "gpu_available": false
}
```

---

## 2. Multi-Task Neural Diagnosis & RANO Metrology

### `POST /api/v1/diagnose`
Performs simultaneous sub-pixel tumor segmentation, 3-class differential diagnosis, conformal uncertainty quantification ($\alpha = 0.05$), OOD energy gating (threshold `-1.60`), RANO 2D orthogonal calliper calculation, and eloquent cortex proximity analysis.

**Request Parameters:**
- `file` (multipart/form-data, required): MRI scan (`.png`, `.jpg`, `.dcm`, `.nii`, `.nii.gz`, `.mat`).
- `slice_thickness_mm` (query float, default `3.0`): Slice thickness in mm.
- `pixel_spacing_mm` (query float, default `0.8`): In-plane pixel spacing in mm.
- `patient_id` (query string, optional): Explicit Patient ID for longitudinal tracking.
- `actor_id` (query string, default `"attending_physician"`): Authenticated clinician identifier.

**Example Request:**
```bash
curl -X POST "http://localhost:8000/api/v1/diagnose" \
  -F "file=@frontend/samples/glioma_sample.png"
```

**Response (200 OK — `DiagnosticResponse`):**
```json
{
  "status": "success",
  "filename": "glioma_sample.png",
  "is_ood": false,
  "ood_message": "In-Distribution Anatomical MRI Verified",
  "energy_score": -10.84,
  "diagnostic": {
    "predicted_tumor_type": "Glioma",
    "confidence": 0.942,
    "class_probabilities": {
      "Meningioma": 0.041,
      "Glioma": 0.942,
      "Pituitary": 0.017
    },
    "conformal_prediction_set": ["Glioma"],
    "is_clinically_uncertain": false,
    "coverage_guarantee": 0.95
  },
  "quantification": {
    "tumor_pixel_count": 1420,
    "tumor_area_mm2": 908.8,
    "estimated_volume_cm3": 2.726,
    "rano_callipers": {
      "major_axis_mm": 41.2,
      "minor_axis_mm": 28.6,
      "product_cm2": 11.78,
      "major_line": [[48.0, 62.0], [99.5, 62.0]],
      "minor_line": [[74.0, 44.0], [74.0, 79.8]]
    },
    "eloquent_atlas": {
      "laterality": "Left Hemisphere",
      "centroid_norm": [0.58, 0.44],
      "coords_3d": [0.85, 0.35, 0.3],
      "resectability_index": 74.2,
      "safe_max_eor_pct": 92,
      "dominant_tract_at_risk": "Primary Motor Cortex / CST (Left)",
      "overall_risk_tier": "MODERATE",
      "hubs": []
    }
  },
  "selective_triage": {
    "g_selection": 1,
    "action": "AUTOMATED_DIAGNOSIS",
    "action_label": "Automated Diagnostic Sign-Off Approved",
    "triage_priority": "NONE",
    "clinical_guidance": "Unambiguous singleton diagnosis (Glioma)...",
    "abstention_reasons": [],
    "selective_accuracy_guarantee": 0.9891,
    "misdiagnosis_intercepted_pct": 0.9444,
    "is_selective_approved": true
  },
  "dicom_metadata": null,
  "gradcam_base64": "<base64-jpeg>",
  "mask_base64": "<base64-jpeg>",
  "slice_stack_base64": null
}
```

### `POST /api/v1/jobs/diagnose` & `GET /api/v1/jobs/{job_id}`
Asynchronous background inference queue for heavy 3D NIfTI/DICOM/MAT studies.
- `POST /api/v1/jobs/diagnose` returns `202 Accepted` with `{"job_id": "job-...", "status": "queued", "progress": 10}`.
- `GET /api/v1/jobs/{job_id}` returns `{"job_id": "...", "status": "queued|processing|completed|failed", "progress": 100, "result": <DiagnosticResponse>, "error": null}`.

---

## 3. Molecular status & survival (withdrawn)

### `POST /api/v1/radiogenomics`
**Withdrawn.** Always returns `410 Gone` with the reason in `detail`. The model behind it was trained on imaging
features that were not from the same patients as its labels (see `reports/metrics/withdrawn/README.md`).

---

## 4. Tumor Board Consultation Dossier Export

### `POST /api/v1/export-report`
Generates a PDF with the slice, segmentation mask and Grad-CAM plates, RANO callipers, predicted class, safety checks (selective decision, conformal set, OOD energy), optional `attending_notes`, and the model SHA-256 from `models/model_registry.json`. No molecular or survival content.

**Response:** Binary PDF stream (`Content-Type: application/pdf`).

---

## 5. RANO 2.0 Longitudinal Serial Assessment

### `POST /api/v1/rano-serial`
Computes RANO 2.0 bidirectional product `%` change, volumetric growth velocity (`cm3/mo`), `CR`/`PR`/`SD`/`PD` classification, and flags post-radiation **Pseudoprogression Watch** (`interval_weeks <= 16.0`).

**Request (`RanoSerialRequest`):**
```json
{
  "baseline_major_mm": 32.0,
  "baseline_minor_mm": 22.0,
  "baseline_volume_cm3": 3.17,
  "followup_major_mm": 38.5,
  "followup_minor_mm": 26.0,
  "followup_volume_cm3": 4.8,
  "interval_weeks": 10.0,
  "post_radiation": true,
  "idh_mutant": false
}
```

---

## 6. Longitudinal Patient Registry, RBAC & Audit Trail (Azure Storage)

### `GET /api/v1/patient-history/{patient_id}`
Retrieves historical diagnostic records stored in Azure Table Storage (`sulcuspatientrecords` in `stsulcusclinical5ecc`).

```json
{
  "patient_id": "PT-8812",
  "total_records": 1,
  "records": [
    {
      "patient_id": "PT-8812",
      "filename": "glioma_sample.png",
      "predicted_tumor_type": "Glioma",
      "confidence": 0.942,
      "estimated_volume_cm3": 34.82,
      "blob_scan_uri": "azure://imaging-vault/PT-8812/raw_scan_..."
    }
  ]
}
```

### `GET /api/v1/registry`
Lists up to `limit` (`1–100`) recent patient diagnostic records ordered newest-first, returning `total_records`, `records`, `azure_enabled`, and `cloud_enabled`.

### `GET /api/v1/patient-scan/{patient_id}`
Streams the patient's archived MRI artifact from the private Azure Blob container `imaging-vault` as a browser-renderable PNG/JPEG image.

### `POST /api/v1/auth/session`
Issues an HMAC-SHA256 signed session token (`slc|<role>|<actor>|<issued_at>|<sig>`) valid for 8 hours.

- Body `{"is_guest": true}` → `viewer` role (read-only), always allowed.
- Body `{"is_guest": false, "access_code": "...", "npi": "...", "name": "..."}` → `attending` role if the code matches
  the server's `SULCUS_ATTENDING_ACCESS_CODE`. Wrong or missing code: `401`. Variable unset: `403` (attending disabled).
  Five failed attempts from one client within 15 minutes: `429`.
- Signing key: `SULCUS_SESSION_SECRET`; if unset, a random per-process key is used.

### `POST /api/v1/patient-notes` & `DELETE /api/v1/registry/{patient_id}`
Persists attending impressions or removes a registry case. Requires `Authorization: Bearer <token>` with the
`attending` role: missing, forged or expired token → `401`; `viewer` → `403`. The audit actor is taken from the token.

### `GET /api/v1/audit-events`
Retrieves audit events from Azure Table Storage (`sulcusauditevents`), returning `total_events`, `events`, `azure_enabled`, and `cloud_enabled`. Requires an `attending` session.
