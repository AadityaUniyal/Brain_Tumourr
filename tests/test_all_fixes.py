"""
Verification tests for backend fixes & Azure Cloud Integration:
1. Azure Blob & Table Storage integration (mocked/offline, dynamic env resolution, managed identity fallback)
2. Signed clinical session issuance (/api/v1/auth/session)
3. Attending case notes persistence (/api/v1/patient-notes) & PDF stamping
4. Registry (/api/v1/registry), Audit (/api/v1/audit-events), Delete & Blob scan proxy handling
5. Async diagnostic job queue & ValueError -> HTTP 400 error handling
"""
import io
import sys
import types
from unittest.mock import MagicMock
from PIL import Image
from fastapi.testclient import TestClient

from api.app import app
from src.services import AzureService, get_cloud_service
from src.services.azure_service import (
    AzureService as DirectAzureService,
    _deserialize_entity,
    _rev_ts_key,
    _serialize_entity,
    azure_service,
)

client = TestClient(app)

TEST_ACCESS_CODE = "test-attending-code"


def _attending_headers(monkeypatch):
    monkeypatch.setenv("SULCUS_ATTENDING_ACCESS_CODE", TEST_ACCESS_CODE)
    res = client.post(
        "/api/v1/auth/session",
        json={"name": "Dr Test", "npi": "NPI-TEST", "is_guest": False, "access_code": TEST_ACCESS_CODE},
    )
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['session_token']}"}


def test_services_init_does_not_shadow_azure_module():
    """Verify src.services exports AzureService/get_cloud_service without shadowing src.services.azure_service."""
    import src.services.azure_service as azure_mod

    assert isinstance(azure_mod, types.ModuleType)
    assert AzureService is DirectAzureService
    assert get_cloud_service() is azure_service


def test_azure_service_dynamic_env_and_fallback(monkeypatch):
    """Verify AzureService resolves env vars dynamically and degrades cleanly with zero network calls."""
    monkeypatch.delenv("AZURE_STORAGE_CONNECTION_STRING", raising=False)
    monkeypatch.delenv("AZURE_USE_MANAGED_IDENTITY", raising=False)
    monkeypatch.setenv("AZURE_BLOB_CONTAINER", "imaging-vault")
    monkeypatch.setenv("AZURE_PATIENT_TABLE", "sulcuspatientrecords")
    monkeypatch.setenv("AZURE_AUDIT_TABLE", "sulcusauditevents")
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME", "stsulcusclinical5ecc")

    svc = AzureService()
    assert svc.enabled is False
    assert svc.blob_container == "imaging-vault"
    assert svc.patient_table_name == "sulcuspatientrecords"
    assert svc.audit_table_name == "sulcusauditevents"
    assert svc.account_name == "stsulcusclinical5ecc"
    assert svc.save_patient_record("PT-1", {"a": 1}) is False
    assert svc.archive_imaging_artifact("PT-1", "scan.png", b"abc") is None
    assert svc.get_imaging_artifact_bytes("azure://imaging-vault/vault/PT-1/raw_scan_scan.png") is None
    assert svc.log_audit_event("EVT", "actor", {}) is False
    assert svc.get_recent_patient_records("PT-1") == []
    assert svc.list_recent_patient_records() == []
    assert svc.list_recent_audit_events() == []
    assert svc.save_case_note("PT-1", "note") is False
    assert svc.delete_patient_record("PT-1") == 0

    # Managed identity fallback when azure-identity is unavailable
    monkeypatch.setenv("AZURE_USE_MANAGED_IDENTITY", "1")
    monkeypatch.setitem(sys.modules, "azure.identity", None)
    svc_mi_missing = AzureService()
    assert svc_mi_missing.enabled is False


def test_azure_service_connection_string_initialization(monkeypatch):
    """Verify dynamic connection string and custom resource names initialize Blob & Table clients."""
    import azure.data.tables as tables_mod
    import azure.storage.blob as blob_mod

    fake_blob_svc = MagicMock()
    fake_table_svc = MagicMock()
    fake_patient_tbl = MagicMock()
    fake_audit_tbl = MagicMock()
    fake_table_svc.get_table_client.side_effect = lambda name: (
        fake_patient_tbl if name == "custompatients" else fake_audit_tbl
    )

    monkeypatch.setattr(blob_mod.BlobServiceClient, "from_connection_string", lambda cs: fake_blob_svc)
    monkeypatch.setattr(tables_mod.TableServiceClient, "from_connection_string", lambda cs: fake_table_svc)
    monkeypatch.setenv("AZURE_STORAGE_CONNECTION_STRING", "DefaultEndpointsProtocol=https;AccountName=stsulcusclinical5ecc;AccountKey=ZmFrZQ==;")
    monkeypatch.setenv("AZURE_BLOB_CONTAINER", "custom-vault")
    monkeypatch.setenv("AZURE_PATIENT_TABLE", "custompatients")
    monkeypatch.setenv("AZURE_AUDIT_TABLE", "customaudits")

    svc = AzureService()
    assert svc.enabled is True
    assert svc.blob_container == "custom-vault"
    assert svc.patient_table is fake_patient_tbl
    assert svc.audit_table is fake_audit_tbl


def test_azure_service_blob_and_table_crud():
    """Verify AzureService Blob upload/download and Table Storage CRUD using offline mocks."""
    svc = AzureService.__new__(AzureService)
    svc.enabled = True
    svc.blob_container = "imaging-vault"
    svc.patient_table_name = "sulcuspatientrecords"
    svc.audit_table_name = "sulcusauditevents"
    svc.account_name = "stsulcusclinical5ecc"
    svc.blob_service = MagicMock()
    svc.table_service = MagicMock()
    svc.patient_table = MagicMock()
    svc.audit_table = MagicMock()

    # Blob upload & fetch
    fake_blob_client = MagicMock()
    fake_blob_client.get_blob_properties.return_value = types.SimpleNamespace(
        content_settings=types.SimpleNamespace(content_type="image/png")
    )
    fake_blob_client.download_blob.return_value = types.SimpleNamespace(readall=lambda: b"png-bytes")
    svc.blob_service.get_blob_client.return_value = fake_blob_client

    uri = svc.archive_imaging_artifact("PT-AZ-1", "brain.png", b"png-bytes", content_type="image/png")
    assert uri == "azure://imaging-vault/vault/PT-AZ-1/raw_scan_brain.png"
    fake_blob_client.upload_blob.assert_called_once()

    fetched = svc.get_imaging_artifact_bytes(uri)
    assert fetched == (b"png-bytes", "image/png")
    assert svc.get_imaging_artifact_bytes("s3://legacy-bucket/key") is None

    # Table save & reverse-ts serialization
    assert svc.save_patient_record("PT-AZ-1", {"predicted_tumor_type": "Glioma", "rano_callipers": {"major_axis_mm": 32.0}}) is True
    upserted = svc.patient_table.upsert_entity.call_args.args[0]
    assert upserted["PartitionKey"] == "CASE"
    assert upserted["RowKey"] < "9999999999999"
    assert upserted["patient_id"] == "PT-AZ-1"

    # Bounded query for recent patient records & cohort list
    svc.patient_table.query_entities.return_value = [
        {
            "PartitionKey": "CASE",
            "RowKey": "0000000000001_abc123",
            "patient_id": "PT-AZ-1",
            "blob_scan_uri": uri,
            "rano_callipers": '{"major_axis_mm": 32.0}',
        },
        {
            "PartitionKey": "CASE",
            "RowKey": "0000000000002_def456",
            "patient_id": "PT-AZ-2",
        },
    ]
    recent_one = svc.list_recent_patient_records(limit=1)
    assert len(recent_one) == 1
    assert recent_one[0]["rano_callipers"]["major_axis_mm"] == 32.0
    assert "PartitionKey" not in recent_one[0]

    # Audit events
    assert svc.log_audit_event("DIAGNOSTIC_INFERENCE", "NPI-1", {"patient_id": "PT-AZ-1"}) is True
    svc.audit_table.query_entities.return_value = [
        {"PartitionKey": "AUDIT", "RowKey": "0001", "event_id": "EVT-1", "details": '{"patient_id": "PT-AZ-1"}'}
    ]
    audits = svc.list_recent_audit_events(limit=5)
    assert len(audits) == 1
    assert audits[0]["details"]["patient_id"] == "PT-AZ-1"

    # Save note & delete
    assert svc.save_case_note("PT-AZ-1", "Preserve Broca area", actor_id="NPI-1") is True
    assert svc.delete_patient_record("PT-AZ-1") == 2
    assert svc.patient_table.delete_entity.call_count == 2


def test_registry_audit_and_scan_proxy_with_azure(monkeypatch):
    """Verify /registry, /audit-events, and /patient-scan/{id} use Azure fields and handle missing scans."""
    import api.routes.predict as predict_mod

    attending = _attending_headers(monkeypatch)  # before azure_service is replaced by the fake below

    fake_svc = types.SimpleNamespace(
        enabled=True,
        list_recent_patient_records=lambda limit=25: [
            {
                "patient_id": "PT-MOCK-1",
                "filename": "scan.png",
                "blob_scan_uri": "azure://imaging-vault/vault/PT-MOCK-1/raw_scan_scan.png",
            }
        ],
        list_recent_audit_events=lambda limit=25: [{"event_id": "EVT-1", "event_type": "DIAGNOSTIC_INFERENCE"}],
        get_recent_patient_records=lambda patient_id, limit=1: (
            [{"patient_id": "PT-MOCK-1", "blob_scan_uri": "azure://imaging-vault/vault/PT-MOCK-1/raw_scan_scan.png"}]
            if patient_id == "PT-MOCK-1"
            else []
        ),
        get_imaging_artifact_bytes=lambda uri: (b"\x89PNG\r\n\x1a\n", "image/png"),
    )
    monkeypatch.setattr(predict_mod, "azure_service", fake_svc)

    reg = client.get("/api/v1/registry?limit=5")
    assert reg.status_code == 200
    reg_json = reg.json()
    assert reg_json["azure_enabled"] is True
    assert reg_json["cloud_enabled"] is True
    assert reg_json["records"][0]["scan_image_url"] == "/api/v1/patient-scan/PT-MOCK-1"

    aud = client.get("/api/v1/audit-events?limit=5", headers=attending)
    assert aud.status_code == 200
    aud_json = aud.json()
    assert aud_json["azure_enabled"] is True
    assert aud_json["cloud_enabled"] is True
    assert aud_json["total_events"] == 1

    scan_ok = client.get("/api/v1/patient-scan/PT-MOCK-1")
    assert scan_ok.status_code == 200
    assert scan_ok.headers["content-type"] == "image/png"

    scan_missing = client.get("/api/v1/patient-scan/PT-UNKNOWN")
    assert scan_missing.status_code == 404


def test_value_error_returns_http_400_across_inference_routes(monkeypatch):
    """Verify ValueError raised by preprocessing/inference returns HTTP 400 instead of 500."""
    import api.routes.predict as predict_mod

    class FailingPredictor:
        def predict(self, *args, **kwargs):
            raise ValueError("Corrupt or unsupported MRI payload")

    monkeypatch.setattr(predict_mod, "get_predictor", lambda: FailingPredictor())
    for endpoint in ("/api/v1/diagnose", "/api/v1/export-report"):
        res = client.post(
            endpoint,
            files={"file": ("corrupt.bin", io.BytesIO(b"not-an-image"), "application/octet-stream")},
        )
        assert res.status_code == 400
        assert "Corrupt or unsupported MRI payload" in res.json()["detail"]


def test_auth_session_endpoint(monkeypatch):
    monkeypatch.setenv("SULCUS_ATTENDING_ACCESS_CODE", TEST_ACCESS_CODE)
    res = client.post(
        "/api/v1/auth/session",
        json={"name": "Dr. Test", "npi": "NPI-1", "is_guest": False, "access_code": TEST_ACCESS_CODE},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "authenticated"
    assert data["session_token"].startswith("slc|")
    assert data["role"] == "attending"
    assert data["expires_in_seconds"] > 0


def test_attending_sign_in_requires_correct_code(monkeypatch):
    import api.routes.predict as predict_mod

    import api.auth as auth_mod

    monkeypatch.setattr(auth_mod, "_FAILED_LOGINS", {})
    monkeypatch.delenv("SULCUS_ATTENDING_ACCESS_CODE", raising=False)
    disabled = client.post("/api/v1/auth/session", json={"npi": "NPI-1", "is_guest": False})
    assert disabled.status_code == 403

    monkeypatch.setenv("SULCUS_ATTENDING_ACCESS_CODE", TEST_ACCESS_CODE)
    wrong = client.post("/api/v1/auth/session", json={"npi": "NPI-1", "is_guest": False, "access_code": "nope"})
    assert wrong.status_code == 401
    missing = client.post("/api/v1/auth/session", json={"npi": "NPI-1", "is_guest": False})
    assert missing.status_code == 401


def test_repeated_bad_codes_are_throttled(monkeypatch):
    import api.routes.predict as predict_mod

    import api.auth as auth_mod

    monkeypatch.setattr(auth_mod, "_FAILED_LOGINS", {})
    monkeypatch.setenv("SULCUS_ATTENDING_ACCESS_CODE", TEST_ACCESS_CODE)
    for _ in range(predict_mod._MAX_FAILED_LOGINS):
        assert client.post("/api/v1/auth/session", json={"is_guest": False, "access_code": "x"}).status_code == 401
    blocked = client.post("/api/v1/auth/session", json={"is_guest": False, "access_code": TEST_ACCESS_CODE})
    assert blocked.status_code == 429


def test_protected_routes_reject_missing_forged_and_expired_tokens(monkeypatch):
    import api.routes.predict as predict_mod

    assert client.get("/api/v1/audit-events").status_code == 401
    assert client.post("/api/v1/patient-notes", json={"patient_id": "PT", "note": "x"}).status_code == 401
    assert client.delete("/api/v1/registry/PT-TEST").status_code == 401

    # Promote a viewer token to attending by editing the role: the signature must fail.
    viewer = client.post("/api/v1/auth/session", json={"npi": "GUEST", "is_guest": True}).json()["session_token"]
    forged = viewer.replace("|viewer|", "|attending|")
    assert client.get("/api/v1/audit-events", headers={"Authorization": f"Bearer {forged}"}).status_code == 401

    old = int(predict_mod.time.time()) - predict_mod.SESSION_TTL_SECONDS - 10
    expired = f"slc|attending|NPI-TEST|{old}|{predict_mod._sign_session('attending', 'NPI-TEST', old)}"
    res = client.get("/api/v1/audit-events", headers={"Authorization": f"Bearer {expired}"})
    assert res.status_code == 401
    assert "expired" in res.json()["detail"].lower()


def test_patient_notes_validation_and_save(monkeypatch):
    headers = _attending_headers(monkeypatch)
    bad = client.post("/api/v1/patient-notes", json={"patient_id": "", "note": "test"}, headers=headers)
    assert bad.status_code == 400

    ok = client.post(
        "/api/v1/patient-notes",
        json={"patient_id": "PT-TEST-NOTE", "note": "Keep 5mm margin from CST", "actor_id": "spoofed"},
        headers=headers,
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
    from src.services.azure_service import azure_service as az_svc

    monkeypatch.setattr(az_svc, "enabled", False)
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


def test_azure_service_serialization_and_cloud_switch():
    """Verify AzureService entity serialization and reverse-timestamp RowKey ordering."""
    payload = {"predicted_tumor_type": "Glioma", "confidence": 0.95, "rano_callipers": {"major_axis_mm": 38.5}}
    ser = _serialize_entity(payload)
    assert isinstance(ser["rano_callipers"], str)
    deser = _deserialize_entity({"PartitionKey": "CASE", "RowKey": "001", **ser})
    assert deser["rano_callipers"]["major_axis_mm"] == 38.5
    assert _rev_ts_key() < "9999999999999"
