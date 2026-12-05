# Sulcus API v2 contract

The redesigned frontend (`web/`) talks only to these routes. v1 routes stay for now and will be removed once the
new frontend replaces `frontend/`. All JSON is `snake_case`. Probabilities are 0–1. Lengths are mm, volumes cm³.

## Conventions
- Base path: `/api/v2`. Health check stays at `/health`.
- Errors: `{"detail": "<human-readable message>"}` with the HTTP status.
- Auth: `Authorization: Bearer <token>` from `POST /api/v2/auth/session` (same token format and rules as v1:
  guest → `viewer`; access code → `attending`; 8-hour expiry). Routes marked **attending** return 401/403 otherwise.
  All other routes are public.

## `GET /api/v2/meta`
```json
{
  "app_version": "3.0.0",
  "research_use_only": true,
  "models": [
    {"model_id": "neurovision-dualhead-v2", "task": "2d_slice", "status": "active", "sha256": "728e…"},
    {"model_id": "sulcus-glioma-3d-v1", "task": "3d_glioma_pipeline", "status": "not_trained", "sha256": null}
  ],
  "withdrawn": [{"model_id": "neurovision-radiogenomics-deepsurv-v3", "reason": "…"}],
  "attending_sign_in_enabled": true
}
```
`status` is one of `active`, `not_trained`, `withdrawn`. The frontend hides 3D upload when the 3D model is not `active`.

## `GET /api/v2/evidence`
Valid evaluation results only, read from `reports/metrics/*.json` (and later `reports/metrics/pipeline/*.json`).
Metric objects are `{"value", "ci_low", "ci_high"}` (patient-level bootstrap 95% CI; `null` bounds where no CI was
computed).
```json
{
  "slice_model": {
    "test_set": {"slices": 474, "patients": 35, "source": "Figshare brain tumour dataset (Cheng et al.), patient-level split"},
    "overall": {
      "accuracy": {"value": 0.8819, "ci_low": 0.8101, "ci_high": 0.9366},
      "balanced_accuracy": {"value": 0.8688, "ci_low": 0.781, "ci_high": 0.9326},
      "macro_f1": {"value": 0.8729, "ci_low": null, "ci_high": null},
      "auroc_macro": {"value": 0.9775, "ci_low": null, "ci_high": null},
      "ece_after_temperature": {"value": 0.0451, "ci_low": 0.0247, "ci_high": 0.1034},
      "ece_before_temperature": 0.0506
    },
    "per_class": {"Meningioma": {"precision": 0.84, "recall": 0.761, "f1": 0.798, "support": 117}, "…": {}},
    "confusion_matrix": {"labels": ["Meningioma", "Glioma", "Pituitary"], "matrix": [[89,17,11],[17,199,1],[0,10,130]]},
    "segmentation": {"dice": {"value": 0.5276, "ci_low": 0.455, "ci_high": 0.5923}, "iou": 0.4033},
    "uncertainty": {
      "conformal_target_coverage": 0.95,
      "conformal_coverage": {"value": 0.9156, "…": "…"},
      "conformal_mean_set_size": {"value": 1.0696, "…": "…"},
      "selective_target_accuracy": 0.95,
      "selective_coverage": {"value": 0.8903, "…": "…"},
      "selective_accuracy": {"value": 0.9242, "…": "…"},
      "fitted_on": "validation fold 0 (488 slices, 40 patients)",
      "note": "Thresholds fitted on validation only; test numbers are what they are, targets not met."
    },
    "bootstrap": {"unit": "patient", "replicates": 2000, "interval": "95% percentile"},
    "leakage": {"patient_split_leakage_pct": 0.0, "naive_split_leakage_pct": 98.9}
  },
  "pipeline_3d": null,
  "limitations": ["…strings…"],
  "withdrawn": [{"model_id": "…", "reason": "…", "details_path": "reports/metrics/withdrawn/README.md"}]
}
```
`pipeline_3d` is `null` until the 3D pipeline has results; then it follows the shape written by
`src/pipeline/evaluation` (`reports/metrics/pipeline/summary.json`): per task, rows for each model/baseline with
metric, value, `ci_low`, `ci_high`, split (`internal_cv` or `external_tcga`).

## `POST /api/v2/slice/analyze`
Multipart: `file` (PNG/JPG/DICOM/NIfTI slice/MAT). Query: `pixel_spacing_mm` (default 0.8), `slice_thickness_mm` (default 3.0).
Synchronous (ONNX on CPU, well under 1 s after warm-up).
```json
{
  "prediction": {
    "label": "Glioma",
    "probabilities": {"Meningioma": 0.02, "Glioma": 0.95, "Pituitary": 0.03},
    "conformal_set": ["Glioma"],
    "coverage_target": 0.95
  },
  "decision": {
    "accepted": true,
    "reasons": [],
    "ood": {"method": "mahalanobis", "score": 74.2, "threshold": 118.05, "is_ood": false, "energy": -9.1}
  },
  "measurements": {
    "pixel_spacing_mm": 0.8, "model_grid_spacing_mm": 3.2, "slice_thickness_mm": 3.0, "spacing_from_dicom": false,
    "native_size": [512, 512], "area_mm2": 410.2, "volume_estimate_cm3": 1.23,
    "rano": {"major_mm": 15.8, "minor_mm": 13.0, "product_cm2": 2.05,
      "major_line": [[x1,y1],[x2,y2]], "minor_line": [[u1,v1],[u2,v2]]}
  },
  "images": {
    "size": [128, 128],
    "slice_png": "data:image/png;base64,…",
    "mask_png": "data:image/png;base64,…",
    "cam_png": "data:image/png;base64,…"
  },
  "model": {"model_id": "neurovision-dualhead-v2", "sha256": "728e…"}
}
```
`decision.reasons` items are short strings such as `"conformal set has 2 classes"`, `"out of distribution"`,
`"confidence below threshold"`. RANO coordinates are in the 128×128 image space.
`decision.ood.score` is the squared Mahalanobis distance of the image's 512-d embedding to the nearest class mean
(statistics from training folds 1-4; threshold = 95th percentile on validation). `energy` is the older logit score,
returned for reference only; it does not affect `is_ood` or `accepted`. Detection rates on proxy OOD sets are in
`reports/metrics/ood_evaluation.json` (`scripts/evaluate_ood.py`).
`rano` is `null` when no lesion is segmented. `mask_png` is single-channel (255 = tumour); `cam_png` is
single-channel Grad-CAM intensity (0–255). The frontend applies colours.
`pixel_spacing_mm` is the spacing of the uploaded image (from DICOM `PixelSpacing` when present, else the query
value); the mask is predicted on the 128×128 model grid, so measurements use
`model_grid_spacing_mm = pixel_spacing_mm × native_size / 128` (geometric mean of both axes). Errors: 400 empty
upload, 413 over 35 MB, 422 undecodable or unsupported file / out-of-range spacing, 503 serving bundle missing.

Implementation: `src/serving/slice_service.py` (ONNX Runtime + numpy; Grad-CAM gradients computed analytically
from the exported MLP head). `scripts/verify_serving_parity.py` replays the whole test split through it and checks
the numbers match `reports/metrics/slice_calibration.json`.

## `GET /api/v2/cases`
Precomputed 3D glioma cases (public test-set patients) for the case library.
```json
{"cases": [{
  "case_id": "TCGA-02-0003", "source": "TCGA-GBM (external test)", "age": 50, "sex": "M",
  "integrated_diagnosis": {"label": "Glioblastoma, IDH-wildtype", "abstained": false},
  "ground_truth": {"idh": "wildtype", "codeletion_1p19q": "non-codeleted"},
  "thumbnail_png": "data:image/png;base64,…"
}]}
```
Empty list (`{"cases": []}`) until the pipeline has produced cases. Case store: `CASES_DIR` env var (default `cases/`),
one folder per case with `case.json` and NIfTI files; later the same layout in Blob.

## `GET /api/v2/cases/{case_id}`
```json
{
  "case_id": "TCGA-02-0003",
  "source": "TCGA-GBM (external test)",
  "demographics": {"age": 50, "sex": "M"},
  "volumes": [
    {"name": "t1", "url": "/api/v2/cases/TCGA-02-0003/files/t1.nii.gz"},
    {"name": "t1ce", "url": "…/t1ce.nii.gz"}, {"name": "t2", "url": "…"}, {"name": "flair", "url": "…"}
  ],
  "segmentation": {"url": "…/seg.nii.gz", "labels": {"1": "necrotic core", "2": "oedema", "3": "enhancing tumour"}},
  "qc": {"segmentation_quality": 0.86, "passed": true, "method": "TTA flip agreement (Dice)"},
  "volumetrics": {"enhancing_cm3": 21.3, "necrotic_cm3": 8.1, "oedema_cm3": 44.0, "total_cm3": 73.4},
  "location": {"hemisphere": "left", "crosses_midline": false, "centroid_mm": [x, y, z]},
  "predictions": {
    "idh_mutant": {"probability": 0.08, "conformal_set": ["wildtype"], "abstained": false},
    "codeletion_1p19q": {"probability": null, "conformal_set": null, "abstained": false, "not_applicable_reason": "IDH-wildtype"},
    "integrated_diagnosis": {"label": "Glioblastoma, IDH-wildtype", "abstained": false, "reasons": []},
    "survival": {
      "curve": [{"month": 0, "survival": 1.0}, {"month": 12, "survival": 0.55}],
      "curve_ci": [{"month": 12, "low": 0.45, "high": 0.65}],
      "baseline_age_sex_curve": [{"month": 12, "survival": 0.61}],
      "median_months": 14.2
    }
  },
  "explanations": [{"feature": "enhancing fraction", "direction": "toward IDH-wildtype", "contribution": 0.21}],
  "ground_truth": {"idh": "wildtype", "codeletion_1p19q": "non-codeleted", "os_months": 11.3, "deceased": true},
  "model": {"model_id": "sulcus-glioma-3d-v1", "sha256": "…"}
}
```

## `GET /api/v2/cases/{case_id}/files/{name}`
Streams a NIfTI (`application/gzip`). `name` must match `^[a-z0-9_]+\.nii\.gz$`.

## `POST /api/v2/jobs` (**attending**)
Multipart: `t1`, `t1ce`, `t2`, `flair` (NIfTI), form fields `age`, `sex`. Returns `202 {"job_id": "…"}`.
Returns `503 {"detail": "3D pipeline not trained yet"}` while the 3D model is `not_trained`.

## `GET /api/v2/jobs/{job_id}`
`{"job_id": "…", "status": "queued|running|done|failed", "case_id": "…|null", "error": "…|null"}`; when `done`, the
result is readable at `GET /api/v2/cases/{case_id}`.

## `POST /api/v2/auth/session`
Body `{"is_guest": true}` or `{"is_guest": false, "name": "…", "access_code": "…"}`.
Response `{"session_token": "…", "role": "viewer|attending", "name": "…", "expires_in_seconds": 28800}`.

## `GET /api/v2/audit?limit=50` (**attending**)
`{"events": [{"timestamp": "ISO-8601", "event_type": "…", "actor_id": "…", "details": {}}]}`
