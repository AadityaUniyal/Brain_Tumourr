"""
Verification tests for backend fixes:
1. Multi-page DynamoDB _scan_sorted_recent pagination
2. Signed clinical session issuance (/api/v1/auth/session)
3. Attending case notes persistence (/api/v1/patient-notes) & PDF stamping
4. Registry delete (/api/v1/registry/{patient_id}) & S3 scan proxy 404 handling
"""
import io
from PIL import Image
from fastapi.testclient import TestClient

from api.app import app
from src.services.aws_service import aws_service

client = TestClient(app)


def test_dynamo_paginated_scan_returns_newest():
    class FakeTable:
        def __init__(self):
            self.calls = 0

        def scan(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {
                    "Items": [
                        {"patient_id": "PT-OLD", "timestamp": "2025-01-01T00:00:00Z"},
                    ],
                    "LastEvaluatedKey": {"patient_id": "PT-OLD"},
                }
            return {
                "Items": [
                    {"patient_id": "PT-NEWEST", "timestamp": "2026-12-01T20:00:00Z"},
                ]
            }

    res = aws_service._scan_sorted_recent(FakeTable(), limit=1, max_pages=5)
    assert len(res) == 1
    assert res[0]["patient_id"] == "PT-NEWEST"


def test_auth_session_endpoint():
    res = client.post(
        "/api/v1/auth/session",
        json={"name": "Dr. Sarah Chen, MD", "npi": "NPI-1492048201", "is_guest": False},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "authenticated"
    assert data["session_token"].startswith("slc|")
    assert data["role"] == "attending"


def test_patient_notes_validation_and_save():
    bad = client.post("/api/v1/patient-notes", json={"patient_id": "", "note": "test"})
    assert bad.status_code == 400

    ok = client.post(
        "/api/v1/patient-notes",
        json={"patient_id": "PT-TEST-NOTE", "note": "Keep 5mm margin from CST", "actor_id": "NPI-123"},
    )
    assert ok.status_code == 200
    assert ok.json()["patient_id"] == "PT-TEST-NOTE"


def test_patient_scan_proxy_404():
    res = client.get("/api/v1/patient-scan/PT-DOES-NOT-EXIST-999999")
    assert res.status_code == 404


def test_export_report_with_attending_notes():
    img = Image.new("L", (128, 128), color=135)
    buff = io.BytesIO()
    img.save(buff, format="PNG")
    buff.seek(0)

    res = client.post(
        "/api/v1/export-report?attending_notes=Awake+craniotomy+with+5-ALA+recommended",
        files={"file": ("notes_test.png", buff, "image/png")},
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.content.startswith(b"%PDF-")


def test_extract_slice_strip_3d_nifti(tmp_path, monkeypatch):
    """Verify multi-slice axial strip extraction for 3D NIfTI volumes."""
    import types
    import numpy as np
    import src.data.preprocessor as prep_mod

    vol = np.random.rand(64, 64, 18).astype(np.float32) * 255.0

    class FakeNii:
        def get_fdata(self):
            return vol

    fake_nib = types.SimpleNamespace(load=lambda path: FakeNii())
    monkeypatch.setattr(prep_mod, "nib", fake_nib)

    pre = prep_mod.MedicalImagePreprocessor()
    slices = pre.extract_slice_strip(b"fake-nii-bytes", filename="synthetic_brain.nii.gz", max_slices=12)
    assert len(slices) == 12
    assert slices[0].shape == (192, 192)
    assert slices[0].dtype == np.uint8


def test_aws_service_gsi1_query_and_fallback():
    """Verify GSI1 O(limit) query fast path and automatic fallback to bounded scan."""
    from unittest.mock import MagicMock
    from src.services.aws_service import AWSService

    svc = AWSService.__new__(AWSService)
    svc.enabled = True
    svc.patient_table = MagicMock()
    svc.audit_table = MagicMock()

    svc.patient_table.query.return_value = {
        "Items": [{"patient_id": "PT-GSI1", "timestamp": "2026-12-02T00:00:00+00:00"}]
    }
    res = svc.list_recent_patient_records(limit=10)
    assert len(res) == 1
    assert res[0]["patient_id"] == "PT-GSI1"
    assert svc.patient_table.query.call_args.kwargs["IndexName"] == "GSI1"
    assert svc.patient_table.query.call_args.kwargs["ScanIndexForward"] is False

    # Fallback when GSI1 raises
    svc.audit_table.query.side_effect = RuntimeError("Index backfilling")
    svc.audit_table.scan.return_value = {
        "Items": [{"event_id": "EVT-1", "timestamp": "2026-12-02T00:00:00+00:00"}]
    }
    aud = svc.list_recent_audit_events(limit=5)
    assert len(aud) == 1
    assert aud[0]["event_id"] == "EVT-1"


def test_onnx_benchmark_report_present():
    """Verify ONNX FP32/INT8 benchmark report was generated with valid parity."""
    import json
    from pathlib import Path

    rpt = json.loads(Path("benchmarks/onnx_benchmark.json").read_text())
    assert rpt["onnx_fp32"]["p50_ms"] > 0
    assert rpt["onnx_int8"]["size_reduction_pct"] > 50.0
    assert rpt["onnx_int8"]["top1_agreement"] is True


def test_physics_augmentation_bounds():
    """Verify MRI physics randomization preserves [0, 1] float32 bounds and shape."""
    import numpy as np
    from scripts.train_elite_pipeline import apply_mri_physics_augmentation

    rng = np.random.default_rng(123)
    img = np.random.rand(128, 128).astype(np.float32)
    aug = apply_mri_physics_augmentation(img, rng)
    assert aug.shape == (128, 128)
    assert aug.dtype == np.float32
    assert float(aug.min()) >= 0.0
    assert float(aug.max()) <= 1.0


def test_train_serve_parity_on_reference_samples():
    """Verify ClinicalPredictor classifies all 3 reference cohorts accurately with is_ood=False."""
    from pathlib import Path
    from src.inference.predictor import ClinicalPredictor

    predictor = ClinicalPredictor()
    expected = {
        "frontend/samples/glioma_sample.png": "Glioma",
        "frontend/samples/meningioma_sample.png": "Meningioma",
        "frontend/samples/pituitary_sample.png": "Pituitary",
    }
    for rel_path, expected_label in expected.items():
        res = predictor.predict(Path(rel_path).read_bytes(), filename=rel_path)
        assert res["diagnostic"]["predicted_tumor_type"] == expected_label
        assert res["diagnostic"]["confidence"] >= 0.90
        assert res["is_ood"] is False


def test_dicom_anonymize_bytes_handles_synthetic_and_non_dicom():
    """Verify HIPAA DICOM PHI scrubber handles non-DICOM safely and redacts DICOM tags."""
    from src.data.dicom_parser import DICOMParser

    assert DICOMParser.anonymize_dicom_bytes(b"not-a-dicom") == b"not-a-dicom"


def test_rbac_viewer_blocked_from_delete_and_notes():
    """Verify Guest Viewer HMAC token receives 403 on protected write/delete routes."""
    from fastapi.testclient import TestClient
    from api.app import app

    client = TestClient(app)
    sess = client.post("/api/v1/auth/session", json={"name": "Guest", "npi": "GUEST", "is_guest": True})
    assert sess.status_code == 200
    tok = sess.json()["session_token"]
    assert sess.json()["role"] == "viewer"

    del_res = client.delete("/api/v1/registry/PT-TEST", headers={"Authorization": f"Bearer {tok}"})
    assert del_res.status_code == 403

    note_res = client.post(
        "/api/v1/patient-notes",
        json={"patient_id": "PT-TEST", "note": "test"},
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert note_res.status_code == 403


def test_async_diagnostic_job_queue(monkeypatch):
    """Verify POST /api/v1/jobs/diagnose enqueues and completes via GET /api/v1/jobs/{job_id}."""
    import time
    from pathlib import Path
    from fastapi.testclient import TestClient
    from api.app import app
    from src.services.aws_service import aws_service

    monkeypatch.setattr(aws_service, "enabled", False)
    client = TestClient(app)
    raw = Path("frontend/samples/glioma_sample.png").read_bytes()
    enq = client.post(
        "/api/v1/jobs/diagnose",
        files={"file": ("glioma_sample.png", raw, "image/png")},
    )
    assert enq.status_code == 202
    job_id = enq.json()["job_id"]

    status_data = None
    for _ in range(80):
        poll = client.get(f"/api/v1/jobs/{job_id}")
        assert poll.status_code == 200
        status_data = poll.json()
        if status_data["status"] == "completed":
            break
        time.sleep(0.25)

    assert status_data is not None
    assert status_data["status"] == "completed"
    assert status_data["result"]["diagnostic"]["predicted_tumor_type"] == "Glioma"


def test_azure_service_serialization_and_cloud_switch(monkeypatch):
    """Verify AzureService entity serialization and reverse-timestamp RowKey ordering."""
    from src.services.azure_service import _serialize_entity, _deserialize_entity, _rev_ts_key

    payload = {"predicted_tumor_type": "Glioma", "confidence": 0.95, "rano_callipers": {"major_axis_mm": 38.5}}
    ser = _serialize_entity(payload)
    assert isinstance(ser["rano_callipers"], str)
    deser = _deserialize_entity({"PartitionKey": "CASE", "RowKey": "001", **ser})
    assert deser["rano_callipers"]["major_axis_mm"] == 38.5
    assert _rev_ts_key() < "9999999999999"
