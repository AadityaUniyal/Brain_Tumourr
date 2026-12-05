"""
Clinical diagnostic endpoints:
1. /diagnose: 2D slice segmentation + classification, OOD check, selective prediction and Grad-CAM.
2. /radiogenomics: withdrawn (410 Gone) until retrained on patient-matched data.
"""
import base64
import hashlib
import hmac
import io
import os
import secrets
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import cv2
import numpy as np
from PIL import Image
from fastapi import APIRouter, UploadFile, File, Query, HTTPException, Body, Header, Request
from fastapi.responses import Response, JSONResponse

from api.schemas.models import (
    DiagnosticResponse,
    RanoSerialRequest,
    RanoSerialResponse,
)
import importlib


class _Lazy:
    """Imports `module.attr` on first use.

    torch, lifelines, sklearn, matplotlib, reportlab and Azure SDKs together cost ~500 MB of RSS at import time.
    Deferring them lets the server bind its port and answer /health well under a 512 MB container limit;
    the cost is paid once, on the first request that needs the dependency.
    """

    def __init__(self, module: str, attr: str):
        self._module, self._attr, self._obj = module, attr, None

    def _load(self):
        if self._obj is None:
            self._obj = getattr(importlib.import_module(self._module), self._attr)
        return self._obj

    def __getattr__(self, name):
        return getattr(self._load(), name)

    def __call__(self, *args, **kwargs):
        return self._load()(*args, **kwargs)


get_shared_predictor = _Lazy("src.inference.predictor", "get_shared_predictor")
DICOMParser = _Lazy("src.data.dicom_parser", "DICOMParser")
TumorBoardReportGenerator = _Lazy("src.reporting.tumor_board_report", "TumorBoardReportGenerator")
azure_service = _Lazy("src.services.azure_service", "azure_service")

router = APIRouter(prefix="/api/v1", tags=["Diagnostic Inference"])

MAX_UPLOAD_SIZE = 35 * 1024 * 1024  # 35 MB security threshold for volumetric scan uploads

# Global singleton predictor instances
_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = get_shared_predictor()
    return _predictor


def encode_image_base64(image_np, is_bgr=True):
    """Encodes numpy image array to base64 JPEG string."""
    if is_bgr:
        rgb_img = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    else:
        rgb_img = (image_np * 255).astype(np.uint8) if image_np.max() <= 1.0 else image_np.astype(np.uint8)

    pil_img = Image.fromarray(rgb_img)
    buff = io.BytesIO()
    pil_img.save(buff, format="JPEG", quality=90)
    return base64.b64encode(buff.getvalue()).decode("utf-8")


def _validate_upload_and_params(
    content: bytes,
    slice_thickness_mm: float = 3.0,
    pixel_spacing_mm: float = 0.8,
    patient_age: float = 52.0,
) -> None:
    """Validates uploaded scan byte buffer and physical/clinical boundaries."""
    if not content or len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes). Please provide a valid MRI scan.")
    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds maximum allowed threshold of 35MB (received {len(content) / (1024*1024):.1f}MB)."
        )
    if slice_thickness_mm <= 0.0:
        raise HTTPException(status_code=400, detail=f"Invalid slice_thickness_mm ({slice_thickness_mm}). Must be greater than 0.")
    if pixel_spacing_mm <= 0.0:
        raise HTTPException(status_code=400, detail=f"Invalid pixel_spacing_mm ({pixel_spacing_mm}). Must be greater than 0.")
    if patient_age < 0.0 or patient_age > 130.0:
        raise HTTPException(status_code=400, detail=f"Invalid patient_age ({patient_age}). Must be between 0 and 130 years.")


def _execute_diagnostic_pipeline(
    content: bytes,
    filename: str,
    slice_thickness_mm: float = 3.0,
    pixel_spacing_mm: float = 0.8,
    patient_id: str = None,
    actor_id: str = "attending_physician",
    progress_cb=None,
) -> DiagnosticResponse:
    """Shared diagnostic inference + HIPAA DICOM scrubbing + Azure Blob/Table persistence."""
    predictor = get_predictor()
    if progress_cb:
        progress_cb(35)

    dicom_meta = None
    if DICOMParser.is_dicom(content):
        try:
            _, d_meta = DICOMParser.parse_dicom(content)
            dicom_meta = d_meta
            pixel_spacing_mm = float(d_meta.get("pixel_spacing_mm", [0.8, 0.8])[0])
            slice_thickness_mm = float(d_meta.get("slice_thickness_mm", 3.0))
        except Exception:
            pass

    result = predictor.predict(
        file_source=content,
        filename=filename,
        slice_thickness_mm=slice_thickness_mm,
        pixel_spacing_mm=pixel_spacing_mm,
    )
    if progress_cb:
        progress_cb(75)

    cam_overlay_b64 = encode_image_base64(result["visualizations"]["gradcam_overlay"], is_bgr=True)
    mask_b64 = encode_image_base64((result["visualizations"]["seg_mask"] * 255).astype(np.uint8), is_bgr=False)
    raw_slices = predictor.preprocessor.extract_slice_strip(content, filename=filename, max_slices=24)
    slice_stack_b64 = [encode_image_base64(sl, is_bgr=False) for sl in raw_slices] if raw_slices else None

    try:
        p_id = patient_id or (dicom_meta.get("patient_id") if dicom_meta else None) or f"PT-{abs(hash(filename)) % 100000:05d}"
        archive_bytes = content
        if dicom_meta is not None:
            archive_bytes = DICOMParser.anonymize_dicom_bytes(content)
            dicom_meta["phi_redacted"] = True
        blob_uri = azure_service.archive_imaging_artifact(
            patient_id=p_id,
            filename=filename,
            file_bytes=archive_bytes,
            artifact_type="raw_scan",
        )
        eloquent = result["quantification"].get("eloquent_atlas", {})
        record = {
            "filename": filename,
            "predicted_tumor_type": result["diagnostic"]["predicted_tumor_type"],
            "confidence": result["diagnostic"]["confidence"],
            "is_ood": result["is_ood"],
            "energy_score": result["energy_score"],
            "estimated_volume_cm3": result["quantification"]["estimated_volume_cm3"],
            "rano_callipers": result["quantification"].get("rano_callipers"),
            "resectability_index": eloquent.get("resectability_index"),
            "dominant_tract_at_risk": eloquent.get("dominant_tract_at_risk"),
            "blob_scan_uri": blob_uri,
        }
        azure_service.save_patient_record(patient_id=p_id, record_data=record)
        azure_service.log_audit_event(
            event_type="DIAGNOSTIC_INFERENCE",
            actor_id=actor_id,
            details={
                "patient_id": p_id,
                "predicted_subtype": result["diagnostic"]["predicted_tumor_type"],
                "resectability_index": eloquent.get("resectability_index"),
            },
        )
    except Exception:
        pass

    return DiagnosticResponse(
        status="success",
        filename=filename,
        is_ood=result["is_ood"],
        ood_message=result["ood_message"],
        energy_score=result["energy_score"],
        diagnostic=result["diagnostic"],
        quantification=result["quantification"],
        selective_triage=result.get("selective_triage"),
        dicom_metadata=dicom_meta,
        gradcam_base64=cam_overlay_b64,
        mask_base64=mask_b64,
        slice_stack_base64=slice_stack_b64,
    )


@router.post("/diagnose", response_model=DiagnosticResponse)
async def diagnose_scan(
    file: UploadFile = File(..., description="MRI Scan in DICOM, NIfTI, MAT, or standard image format"),
    slice_thickness_mm: float = Query(3.0, description="MRI slice thickness in mm (for volume estimation)"),
    pixel_spacing_mm: float = Query(0.8, description="In-plane pixel spacing in mm"),
    patient_id: str = Query(None, description="Optional explicit Patient ID for serial tracking"),
    actor_id: str = Query("attending_physician", description="Authenticated clinician identifier"),
):
    try:
        content = await file.read()
        _validate_upload_and_params(content, slice_thickness_mm=slice_thickness_mm, pixel_spacing_mm=pixel_spacing_mm)
        return _execute_diagnostic_pipeline(
            content=content,
            filename=file.filename,
            slice_thickness_mm=slice_thickness_mm,
            pixel_spacing_mm=pixel_spacing_mm,
            patient_id=patient_id,
            actor_id=actor_id,
        )
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Diagnostic pipeline error: {str(e)}")


_JOB_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_JOB_LOCK = Lock()
_INFERENCE_JOBS = {}


def _run_async_job(job_id: str, content: bytes, filename: str, slice_thickness_mm: float, pixel_spacing_mm: float, patient_id: str, actor_id: str):
    def _set_prog(pct: int):
        with _JOB_LOCK:
            if job_id in _INFERENCE_JOBS:
                _INFERENCE_JOBS[job_id]["status"] = "processing"
                _INFERENCE_JOBS[job_id]["progress"] = pct

    try:
        _set_prog(20)
        resp = _execute_diagnostic_pipeline(
            content=content,
            filename=filename,
            slice_thickness_mm=slice_thickness_mm,
            pixel_spacing_mm=pixel_spacing_mm,
            patient_id=patient_id,
            actor_id=actor_id,
            progress_cb=_set_prog,
        )
        with _JOB_LOCK:
            _INFERENCE_JOBS[job_id] = {
                "job_id": job_id,
                "status": "completed",
                "progress": 100,
                "result": resp.model_dump() if hasattr(resp, "model_dump") else resp.dict(),
                "error": None,
            }
    except ValueError as exc:
        with _JOB_LOCK:
            _INFERENCE_JOBS[job_id] = {
                "job_id": job_id,
                "status": "failed",
                "progress": 100,
                "result": None,
                "error": str(exc),
            }
    except Exception as exc:
        with _JOB_LOCK:
            _INFERENCE_JOBS[job_id] = {
                "job_id": job_id,
                "status": "failed",
                "progress": 100,
                "result": None,
                "error": str(exc),
            }


@router.post("/jobs/diagnose")
async def enqueue_diagnostic_job(
    file: UploadFile = File(...),
    slice_thickness_mm: float = Query(3.0),
    pixel_spacing_mm: float = Query(0.8),
    patient_id: str = Query(None),
    actor_id: str = Query("attending_physician"),
):
    """Enqueues heavy MRI/3D volume inference on a background worker and returns 202 + job_id."""
    content = await file.read()
    _validate_upload_and_params(content, slice_thickness_mm=slice_thickness_mm, pixel_spacing_mm=pixel_spacing_mm)
    job_id = f"job-{uuid.uuid4().hex[:12]}"
    with _JOB_LOCK:
        if len(_INFERENCE_JOBS) > 100:
            oldest = next(iter(_INFERENCE_JOBS))
            _INFERENCE_JOBS.pop(oldest, None)
        _INFERENCE_JOBS[job_id] = {"job_id": job_id, "status": "queued", "progress": 10, "result": None, "error": None}
    _JOB_EXECUTOR.submit(_run_async_job, job_id, content, file.filename, slice_thickness_mm, pixel_spacing_mm, patient_id, actor_id)
    return JSONResponse(status_code=202, content={"job_id": job_id, "status": "queued", "progress": 10})


@router.get("/jobs/{job_id}")
async def get_diagnostic_job_status(job_id: str):
    """Polls status, progress, and completed DiagnosticResponse for an async inference job."""
    with _JOB_LOCK:
        job = _INFERENCE_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return job


RADIOGENOMICS_WITHDRAWN_DETAIL = (
    "The radiogenomics (IDH, 1p/19q, survival) model has been withdrawn. It was trained on imaging features "
    "that were not from the same patients as the molecular and survival labels, so its outputs are not valid. "
    "It will return after retraining on patient-matched multi-sequence MRI (see docs/REBUILD_PLAN.md)."
)


@router.post("/radiogenomics", status_code=410)
async def analyze_radiogenomics():
    """Withdrawn: always returns 410 Gone with the reason."""
    raise HTTPException(status_code=410, detail=RADIOGENOMICS_WITHDRAWN_DETAIL)


@router.post("/export-report")
async def export_tumor_board_report(
    file: UploadFile = File(..., description="MRI Scan in DICOM, NIfTI, MAT, or standard image format"),
    patient_age: float = Query(52.0, description="Patient age at diagnosis in years"),
    patient_sex: str = Query("MALE", description="Biological sex (MALE or FEMALE)"),
    slice_thickness_mm: float = Query(3.0, description="Slice thickness in mm"),
    pixel_spacing_mm: float = Query(0.8, description="Pixel spacing in mm"),
    attending_notes: str = Query("", description="Attending clinician pre-op impressions"),
):
    """
    Generates a tumor board PDF from the 2D slice classifier: visual plates, predicted class,
    selective-prediction / conformal / OOD safety checks and SHA-256 model provenance.
    Molecular status and survival are deliberately not included (model withdrawn).
    """
    try:
        content = await file.read()
        _validate_upload_and_params(
            content,
            slice_thickness_mm=slice_thickness_mm,
            pixel_spacing_mm=pixel_spacing_mm,
            patient_age=patient_age,
        )

        predictor = get_predictor()

        # 1. Run diagnostic inference
        diag_res = predictor.predict(
            file_source=content,
            filename=file.filename,
            slice_thickness_mm=slice_thickness_mm,
            pixel_spacing_mm=pixel_spacing_mm,
        )

        # 3. Check DICOM metadata
        dicom_meta = {}
        if DICOMParser.is_dicom(content):
            try:
                _, dicom_meta = DICOMParser.parse_dicom(content)
            except Exception:
                pass

        # 4. Assemble case data
        case_data = {
            "patient_id": dicom_meta.get("patient_id", f"PT-{file.filename[:8].upper()}"),
            "patient_age": str(int(patient_age)),
            "patient_sex": patient_sex.upper(),
            "modality": dicom_meta.get("modality", "MR (assumed T1-CE axial)"),
            "manufacturer": dicom_meta.get("manufacturer", "Unknown (not a DICOM upload)"),
            "slice_thickness_mm": dicom_meta.get("slice_thickness_mm", slice_thickness_mm),
            "tumor_volume_cm3": diag_res["quantification"]["estimated_volume_cm3"],
            "rano_callipers": diag_res["quantification"].get("rano_callipers"),
            "predicted_class": diag_res["diagnostic"]["predicted_tumor_type"],
            "confidence": diag_res["diagnostic"]["confidence"],
            "conformal_set": diag_res["diagnostic"]["conformal_prediction_set"],
            "energy_score": diag_res["energy_score"],
            "is_ood": diag_res.get("is_ood"),
            "selective_signoff": diag_res.get("selective_triage", {}).get("is_selective_approved", False),
            "triage_priority": diag_res.get("selective_triage", {}).get("triage_priority", "STAT / URGENT"),
            "attending_notes": attending_notes,
        }

        # Visual plates
        raw_mri = diag_res["visualizations"].get("raw_slice", diag_res["visualizations"].get("raw_mri"))
        seg_mask = diag_res["visualizations"].get("binary_mask", diag_res["visualizations"].get("seg_mask"))
        gradcam = diag_res["visualizations"].get("gradcam_heatmap")

        report_gen = TumorBoardReportGenerator()
        pdf_bytes = report_gen.generate_dossier_pdf(case_data, raw_mri, seg_mask, gradcam)

        # Archive PDF to Azure Blob imaging vault & log audit event
        try:
            p_id = case_data.get("patient_id", "PT-UNKNOWN")
            azure_service.archive_imaging_artifact(
                patient_id=p_id,
                filename=f"dossier_{p_id}.pdf",
                file_bytes=pdf_bytes,
                content_type="application/pdf",
                artifact_type="tumor_board_dossier"
            )
            azure_service.log_audit_event(
                event_type="PDF_DOSSIER_GENERATED",
                actor_id="attending_physician",
                details={"patient_id": p_id, "size_bytes": len(pdf_bytes)}
            )
        except Exception:
            pass

        safe_filename = f"Tumor_Board_Dossier_{case_data['patient_id']}.pdf"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment; filename={safe_filename}"}
        )
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF report generation error: {str(e)}")


@router.get("/patient-history/{patient_id}")
async def get_patient_history(patient_id: str):
    """Retrieves clinical inference history for a given patient from Azure Table Storage."""
    records = azure_service.get_recent_patient_records(patient_id=patient_id)
    return {"patient_id": patient_id, "total_records": len(records), "records": records}


@router.get("/registry")
async def list_cohort_registry(limit: int = Query(25, ge=1, le=100)):
    """Retrieves synchronized cohort diagnostic records ordered by most recent timestamp."""
    records = azure_service.list_recent_patient_records(limit=limit)
    for rec in records:
        if rec.get("blob_scan_uri") and rec.get("patient_id"):
            rec["scan_image_url"] = f"/api/v1/patient-scan/{rec['patient_id']}"
    return {
        "total_records": len(records),
        "records": records,
        "azure_enabled": azure_service.enabled,
        "cloud_enabled": azure_service.enabled,
    }


@router.get("/patient-scan/{patient_id}")
async def get_patient_scan_image(patient_id: str):
    """Streams the patient's archived MRI scan as a browser-renderable PNG image."""
    records = azure_service.get_recent_patient_records(patient_id=patient_id, limit=1)
    if not records or not records[0].get("blob_scan_uri"):
        raise HTTPException(status_code=404, detail=f"No archived imaging artifact found for {patient_id}")
    fetched = azure_service.get_imaging_artifact_bytes(records[0]["blob_scan_uri"])
    if not fetched:
        raise HTTPException(status_code=404, detail="Unable to retrieve scan bytes from encrypted vault")
    raw_bytes, content_type = fetched
    if content_type in ("image/png", "image/jpeg"):
        return Response(content=raw_bytes, media_type=content_type)
    # Normalize DICOM / MAT / NIfTI into PNG slice for safe browser canvas rendering
    try:
        predictor = get_predictor()
        arr = predictor.preprocessor.preprocess(raw_bytes, filename=records[0].get("filename", "scan.dcm"))
        u8 = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(u8).save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scan transcoding failed: {str(e)}")


SESSION_TTL_SECONDS = 8 * 3600
_ROLE_RANK = {"viewer": 0, "attending": 1}
# Used only when SULCUS_SESSION_SECRET is unset: tokens then stop working when the process restarts,
# which is safe, unlike a hard-coded default secret that anyone can read in the source.
_EPHEMERAL_SESSION_SECRET = secrets.token_hex(32)
_FAILED_LOGINS: dict = {}
_FAILED_LOGIN_LOCK = Lock()
_MAX_FAILED_LOGINS = 5
_FAILED_LOGIN_WINDOW_SECONDS = 15 * 60


def _session_secret() -> bytes:
    return (os.environ.get("SULCUS_SESSION_SECRET") or _EPHEMERAL_SESSION_SECRET).encode("utf-8")


def _sign_session(role: str, actor: str, issued_at: int) -> str:
    return hmac.new(_session_secret(), f"{role}|{actor}|{issued_at}".encode("utf-8"), hashlib.sha256).hexdigest()


def _clean_actor(value: str, default: str) -> str:
    cleaned = "".join(ch for ch in str(value or "") if ch.isalnum() or ch in "-_. ").strip()[:64]
    return cleaned or default


def _require_session(authorization: str = None, required_role: str = "attending") -> dict:
    """Verifies a signed, unexpired session token and enforces the minimum role. Missing token is 401."""
    if not authorization:
        raise HTTPException(status_code=401, detail="Sign-in required")
    token = authorization.replace("Bearer ", "", 1).strip()
    parts = token.split("|")
    if len(parts) != 5 or parts[0] != "slc":
        raise HTTPException(status_code=401, detail="Invalid session token")
    _, role, actor, issued_at_raw, sig = parts
    if role not in _ROLE_RANK or not issued_at_raw.isdigit():
        raise HTTPException(status_code=401, detail="Invalid session token")
    issued_at = int(issued_at_raw)
    if not hmac.compare_digest(sig, _sign_session(role, actor, issued_at)):
        raise HTTPException(status_code=401, detail="Invalid session token")
    now = int(time.time())
    if issued_at > now + 60 or now - issued_at > SESSION_TTL_SECONDS:
        raise HTTPException(status_code=401, detail="Session expired, sign in again")
    if _ROLE_RANK[role] < _ROLE_RANK.get(required_role, 1):
        raise HTTPException(status_code=403, detail=f"{required_role.capitalize()} role required for this action")
    return {"role": role, "actor": actor}


def _check_login_throttle(client_key: str) -> None:
    now = time.time()
    with _FAILED_LOGIN_LOCK:
        recent = [t for t in _FAILED_LOGINS.get(client_key, []) if now - t < _FAILED_LOGIN_WINDOW_SECONDS]
        _FAILED_LOGINS[client_key] = recent
        if len(recent) >= _MAX_FAILED_LOGINS:
            raise HTTPException(status_code=429, detail="Too many failed sign-in attempts, try again later")


def _record_failed_login(client_key: str) -> None:
    with _FAILED_LOGIN_LOCK:
        _FAILED_LOGINS.setdefault(client_key, []).append(time.time())


@router.post("/patient-notes")
async def save_patient_case_notes(payload: dict = Body(...), authorization: str = Header(None)):
    """Persists attending clinical impressions for a patient record (attending session required)."""
    session = _require_session(authorization, required_role="attending")
    patient_id = str(payload.get("patient_id", "")).strip()
    note = str(payload.get("note", "")).strip()
    actor_id = session["actor"]  # from the signed token, never from the request body
    if not patient_id:
        raise HTTPException(status_code=400, detail="patient_id is required")
    saved = azure_service.save_case_note(patient_id=patient_id, note=note, actor_id=actor_id)
    if saved:
        azure_service.log_audit_event(
            event_type="CLINICAL_NOTE_SAVED",
            actor_id=actor_id,
            details={"patient_id": patient_id, "note_length": len(note)},
        )
    return {"status": "saved" if saved else "local_only", "patient_id": patient_id}


@router.delete("/registry/{patient_id}")
async def delete_registry_case(
    patient_id: str,
    authorization: str = Header(None),
):
    """Removes a test or archived case record from the longitudinal registry (Attending role required)."""
    session = _require_session(authorization, required_role="attending")
    actor_id = session["actor"]
    deleted = azure_service.delete_patient_record(patient_id=patient_id)
    azure_service.log_audit_event(
        event_type="CASE_ARCHIVED_OR_DELETED",
        actor_id=actor_id,
        details={"patient_id": patient_id, "deleted_count": deleted},
    )
    return {"status": "deleted", "patient_id": patient_id, "deleted_count": deleted}


@router.post("/auth/session")
async def create_clinical_session(request: Request, payload: dict = Body(...)):
    """Issues a signed session token that expires after SESSION_TTL_SECONDS.

    Guests always get the read-only viewer role. The attending role needs the access code configured in
    SULCUS_ATTENDING_ACCESS_CODE; if that variable is unset, attending sign-in is disabled.
    """
    name = _clean_actor(payload.get("name"), "Guest")
    actor = _clean_actor(payload.get("npi"), "GUEST")
    is_guest = bool(payload.get("is_guest", False))
    role = "viewer"
    if not is_guest:
        expected_code = os.environ.get("SULCUS_ATTENDING_ACCESS_CODE", "")
        if not expected_code:
            raise HTTPException(status_code=403, detail="Attending sign-in is disabled on this deployment")
        client_key = request.client.host if request.client else "unknown"
        _check_login_throttle(client_key)
        supplied = str(payload.get("access_code", ""))
        if not hmac.compare_digest(supplied.encode("utf-8"), expected_code.encode("utf-8")):
            _record_failed_login(client_key)
            azure_service.log_audit_event(
                event_type="CLINICAL_SESSION_REJECTED", actor_id=actor, details={"reason": "bad_access_code"}
            )
            raise HTTPException(status_code=401, detail="Invalid access code")
        role = "attending"
    issued_at = int(time.time())
    token = f"slc|{role}|{actor}|{issued_at}|{_sign_session(role, actor, issued_at)}"
    azure_service.log_audit_event(
        event_type="CLINICAL_SESSION_STARTED",
        actor_id=actor,
        details={"clinician": name, "role": role, "mode": "guest" if is_guest else "authenticated"},
    )
    return {
        "status": "authenticated",
        "session_token": token,
        "clinician": name,
        "npi": actor,
        "role": role,
        "expires_in_seconds": SESSION_TTL_SECONDS,
    }


@router.get("/audit-events")
async def list_audit_events(limit: int = Query(25, ge=1, le=100), authorization: str = Header(None)):
    """Retrieves audit events from Azure Table Storage (attending session required)."""
    _require_session(authorization, required_role="attending")
    events = azure_service.list_recent_audit_events(limit=limit)
    return {
        "total_events": len(events),
        "events": events,
        "azure_enabled": azure_service.enabled,
        "cloud_enabled": azure_service.enabled,
    }


@router.post("/rano-serial", response_model=RanoSerialResponse)
async def compute_rano_serial_delta(req: RanoSerialRequest):
    """
    RANO 2.0 Longitudinal Response Assessment:
    Computes bidirectional product % change, volumetric growth velocity (cm3/mo),
    CR/PR/SD/PD status, and flags Pseudoprogression Watch within post-radiation window.
    """
    base_prod = round((req.baseline_major_mm * req.baseline_minor_mm) / 100.0, 3)
    follow_prod = round((req.followup_major_mm * req.followup_minor_mm) / 100.0, 3)
    prod_delta_pct = round(((follow_prod - base_prod) / max(base_prod, 0.01)) * 100.0, 1)

    vol_delta_pct = (
        round(((req.followup_volume_cm3 - req.baseline_volume_cm3) / req.baseline_volume_cm3) * 100.0, 1)
        if req.baseline_volume_cm3 > 0.01 else 0.0
    )
    months = max(req.interval_weeks / 4.345, 0.25)
    vol_velocity = round((req.followup_volume_cm3 - req.baseline_volume_cm3) / months, 2)

    if follow_prod <= 0.01 and req.followup_volume_cm3 <= 0.05:
        status, label = "CR", "Complete Response"
    elif prod_delta_pct <= -50.0:
        status, label = "PR", "Partial Response (>=50% reduction)"
    elif prod_delta_pct >= 25.0:
        status, label = "PD", "Progressive Disease (>=25% expansion)"
    else:
        status, label = "SD", "Stable Disease"

    pseudo_watch = bool(status == "PD" and req.post_radiation and req.interval_weeks <= 16.0)
    if pseudo_watch:
        rationale = (
            f"Pseudoprogression Watch Triggered: +{prod_delta_pct:.1f}% apparent RANO expansion occurred at "
            f"{req.interval_weeks:.0f} weeks post-chemoradiation ({'IDH-Mutant' if req.idh_mutant else 'Stupp window'}). "
            "Recommend confirmatory repeat perfusion MRI in 4-8 weeks per RANO 2.0 before halting adjuvant TMZ."
        )
    elif status == "PD":
        rationale = (
            f"True Progression Suspected: Bidirectional product increased by +{prod_delta_pct:.1f}% "
            f"(volumetric velocity {vol_velocity:+.2f} cm³/mo). Evaluate salvage resection or second-line Lomustine/TTF."
        )
    elif status == "PR":
        rationale = (
            f"Favorable Cytoreductive Response: Bidirectional burden fell {prod_delta_pct:.1f}% "
            f"({vol_velocity:+.2f} cm³/mo). Continue active maintenance protocol."
        )
    elif status == "CR":
        rationale = "Complete Radiographic Clearance of measurable contrast-enhancing target lesion."
    else:
        rationale = f"Radiographically Stable Disease ({prod_delta_pct:+.1f}% RANO product change, within [-50%, +25%] band)."

    return RanoSerialResponse(
        baseline_product_cm2=base_prod,
        followup_product_cm2=follow_prod,
        product_delta_pct=prod_delta_pct,
        volume_delta_pct=vol_delta_pct,
        volume_velocity_cm3_per_month=vol_velocity,
        rano_status=status,
        rano_label=label,
        pseudoprogression_watch=pseudo_watch,
        clinical_rationale=rationale,
    )
