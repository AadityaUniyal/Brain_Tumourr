"""
Clinical Diagnostic and Radiogenomics Endpoints:
1. /diagnose: Multi-task segmentation, classification, OOD verification, and Grad-CAM generation.
2. /radiogenomics: WHO 2021 Virtual Molecular Biopsy (IDH, 1p/19q) & DeepSurv Dynamic Survival Prognosis.
"""
import base64
import io
import cv2
import numpy as np
from PIL import Image
from fastapi import APIRouter, UploadFile, File, Query, HTTPException
from fastapi.responses import Response

from api.schemas.models import DiagnosticResponse, RadiogenomicsResponse
from src.inference.predictor import ClinicalPredictor
from src.inference.radiogenomics_predictor import RadiogenomicsPredictor
from src.data.dicom_parser import DICOMParser
from src.reporting.tumor_board_report import TumorBoardReportGenerator
from src.services.aws_service import aws_service

router = APIRouter(prefix="/api/v1", tags=["Diagnostic & Radiogenomics Inference"])

MAX_UPLOAD_SIZE = 35 * 1024 * 1024  # 35 MB security threshold for volumetric scan uploads

# Global singleton predictor instances
_predictor = None
_radiogenomics_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = ClinicalPredictor()
    return _predictor


def get_radiogenomics_predictor():
    global _radiogenomics_predictor
    if _radiogenomics_predictor is None:
        _radiogenomics_predictor = RadiogenomicsPredictor()
    return _radiogenomics_predictor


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


@router.post("/diagnose", response_model=DiagnosticResponse)
async def diagnose_scan(
    file: UploadFile = File(..., description="MRI Scan in DICOM, NIfTI, MAT, or standard image format"),
    slice_thickness_mm: float = Query(3.0, description="MRI slice thickness in mm (for volume estimation)"),
    pixel_spacing_mm: float = Query(0.8, description="In-plane pixel spacing in mm"),
):
    try:
        content = await file.read()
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

        predictor = get_predictor()

        # Check for native DICOM tags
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
            filename=file.filename,
            slice_thickness_mm=slice_thickness_mm,
            pixel_spacing_mm=pixel_spacing_mm,
        )

        # Base64 encode visualizations for frontend rendering
        cam_overlay_b64 = encode_image_base64(result["visualizations"]["gradcam_overlay"], is_bgr=True)
        mask_b64 = encode_image_base64((result["visualizations"]["seg_mask"] * 255).astype(np.uint8), is_bgr=False)

        # AWS Cloud Integration: S3 Image Archival & DynamoDB Record Logging
        try:
            p_id = (dicom_meta.get("patient_id") if dicom_meta else None) or f"PT-{abs(hash(file.filename)) % 100000:05d}"
            s3_uri = aws_service.archive_imaging_artifact(
                patient_id=p_id,
                filename=file.filename,
                file_bytes=content,
                artifact_type="raw_scan"
            )
            record = {
                "filename": file.filename,
                "predicted_tumor_type": result["diagnostic"]["predicted_tumor_type"],
                "confidence": result["diagnostic"]["confidence"],
                "is_ood": result["is_ood"],
                "energy_score": result["energy_score"],
                "estimated_volume_cm3": result["quantification"]["estimated_volume_cm3"],
                "rano_callipers": result["quantification"].get("rano_callipers"),
                "s3_scan_uri": s3_uri,
            }
            aws_service.save_patient_record(patient_id=p_id, record_data=record)
            aws_service.log_audit_event(
                event_type="DIAGNOSTIC_INFERENCE",
                actor_id="attending_physician",
                details={"patient_id": p_id, "predicted_subtype": result["diagnostic"]["predicted_tumor_type"]}
            )
        except Exception:
            pass

        return DiagnosticResponse(
            status="success",
            filename=file.filename,
            is_ood=result["is_ood"],
            ood_message=result["ood_message"],
            energy_score=result["energy_score"],
            diagnostic=result["diagnostic"],
            quantification=result["quantification"],
            selective_triage=result.get("selective_triage"),
            dicom_metadata=dicom_meta,
            gradcam_base64=cam_overlay_b64,
            mask_base64=mask_b64,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Diagnostic pipeline error: {str(e)}")


@router.post("/radiogenomics", response_model=RadiogenomicsResponse)
async def analyze_radiogenomics(
    file: UploadFile = File(..., description="MRI Scan to extract IBSI radiomics"),
    patient_age: float = Query(52.0, description="Patient age at diagnosis in years"),
    patient_sex: str = Query("MALE", description="Biological sex (MALE or FEMALE)"),
    is_gbm: bool = Query(False, description="Whether scan exhibits Glioblastoma phenotype"),
):
    try:
        content = await file.read()
        if not content or len(content) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes). Please provide a valid MRI scan.")
        if len(content) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed threshold of 35MB (received {len(content) / (1024*1024):.1f}MB)."
            )
        if patient_age < 0.0 or patient_age > 130.0:
            raise HTTPException(status_code=400, detail=f"Invalid patient_age ({patient_age}). Must be between 0 and 130 years.")

        rad_predictor = get_radiogenomics_predictor()

        # If DICOM, override default age/sex if available
        if DICOMParser.is_dicom(content):
            try:
                _, d_meta = DICOMParser.parse_dicom(content)
                if d_meta.get("patient_sex") in ["MALE", "FEMALE"]:
                    patient_sex = d_meta["patient_sex"]
                age_str = d_meta.get("patient_age", "")
                if age_str and age_str[:-1].isdigit():
                    patient_age = float(age_str[:-1])
            except Exception:
                pass

        result = rad_predictor.predict(
            file_source=content,
            filename=file.filename,
            age=patient_age,
            sex=patient_sex,
            is_gbm=is_gbm,
        )
        return RadiogenomicsResponse(**result)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Radiogenomics pipeline error: {str(e)}")


@router.post("/export-report")
async def export_tumor_board_report(
    file: UploadFile = File(..., description="MRI Scan in DICOM, NIfTI, MAT, or standard image format"),
    patient_age: float = Query(52.0, description="Patient age at diagnosis in years"),
    patient_sex: str = Query("MALE", description="Biological sex (MALE or FEMALE)"),
    is_gbm: bool = Query(False, description="Whether scan exhibits Glioblastoma phenotype"),
    slice_thickness_mm: float = Query(3.0, description="Slice thickness in mm"),
    pixel_spacing_mm: float = Query(0.8, description="Pixel spacing in mm"),
):
    """
    Generates a publication-grade Multidisciplinary Neuro-Oncology Tumor Board Consultation PDF.
    Incorporates tri-modal visual plates, WHO 2021 molecular predictions, DeepSurv trajectory,
    conformal triage risk bounds, and cryptographic SHA-256 model provenance.
    """
    try:
        content = await file.read()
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

        predictor = get_predictor()
        rad_predictor = get_radiogenomics_predictor()

        # 1. Run diagnostic inference
        diag_res = predictor.predict(
            file_source=content,
            filename=file.filename,
            slice_thickness_mm=slice_thickness_mm,
            pixel_spacing_mm=pixel_spacing_mm,
        )

        # 2. Run radiogenomics & DeepSurv inference using predicted neural segmentation mask
        seg_mask_arr = diag_res.get("visualizations", {}).get("seg_mask")
        is_gbm_inferred = is_gbm or (diag_res["diagnostic"]["predicted_tumor_type"] == "Glioma")
        rad_res = rad_predictor.predict(
            file_source=content,
            filename=file.filename,
            age=patient_age,
            sex=patient_sex,
            is_gbm=is_gbm_inferred,
            mask=seg_mask_arr,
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
            "modality": dicom_meta.get("modality", "MR T1-CE Axial"),
            "manufacturer": dicom_meta.get("manufacturer", "SIEMENS Healthineers (3.0T Magnetom)"),
            "slice_thickness_mm": dicom_meta.get("slice_thickness_mm", slice_thickness_mm),
            "tumor_volume_cm3": diag_res["quantification"]["estimated_volume_cm3"],
            "rano_callipers": diag_res["quantification"].get("rano_callipers"),
            "predicted_class": diag_res["diagnostic"]["predicted_tumor_type"],
            "confidence": diag_res["diagnostic"]["confidence"],
            "who_2021_subtype": rad_res["who_2021_subtype"],
            "idh_mutation_probability": rad_res["idh_mutation_probability"],
            "idh_status": rad_res["idh_status"],
            "codeletion_1p19q_probability": rad_res["codeletion_1p19q_probability"],
            "codeletion_1p19q_status": rad_res["codeletion_1p19q_status"],
            "deepsurv_hazard_score": rad_res["deepsurv_hazard_score"],
            "risk_tier": rad_res["risk_tier"],
            "median_overall_survival_months": rad_res["median_overall_survival_months"],
            "survival_curve": [p.dict() if hasattr(p, "dict") else p for p in rad_res["survival_curve"]],
            "conformal_set": diag_res["diagnostic"]["conformal_prediction_set"],
            "energy_score": diag_res["energy_score"],
            "selective_signoff": diag_res.get("selective_triage", {}).get("is_selective_approved", True),
            "triage_priority": diag_res.get("selective_triage", {}).get("triage_priority", "STAT / URGENT")
        }

        # Visual plates
        raw_mri = diag_res["visualizations"].get("raw_slice", diag_res["visualizations"].get("raw_mri"))
        seg_mask = diag_res["visualizations"].get("binary_mask", diag_res["visualizations"].get("seg_mask"))
        gradcam = diag_res["visualizations"].get("gradcam_heatmap")

        report_gen = TumorBoardReportGenerator()
        pdf_bytes = report_gen.generate_dossier_pdf(case_data, raw_mri, seg_mask, gradcam)

        # Archive PDF to S3 imaging vault & log audit event
        try:
            p_id = case_data.get("patient_id", "PT-UNKNOWN")
            aws_service.archive_imaging_artifact(
                patient_id=p_id,
                filename=f"dossier_{p_id}.pdf",
                file_bytes=pdf_bytes,
                content_type="application/pdf",
                artifact_type="tumor_board_dossier"
            )
            aws_service.log_audit_event(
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
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF report generation error: {str(e)}")


@router.get("/patient-history/{patient_id}")
async def get_patient_history(patient_id: str):
    """Retrieves clinical inference history for a given patient from Amazon DynamoDB."""
    records = aws_service.get_recent_patient_records(patient_id=patient_id)
    return {"patient_id": patient_id, "total_records": len(records), "records": records}
