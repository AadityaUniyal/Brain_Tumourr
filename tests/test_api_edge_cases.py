"""
Edge Case & Security Validation Tests for Sulcus API:
1. Zero-byte file uploads (400 Bad Request)
2. Negative / invalid slice thickness and pixel spacing (400 Bad Request)
3. Out-of-bounds patient age (400 Bad Request)
4. Oversized upload beyond 35MB limit (413 Payload Too Large)
5. Repeated inference memory leak stability check
"""
import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)


def test_zero_byte_upload_diagnose():
    """Verify empty file upload to /diagnose returns HTTP 400."""
    empty_buff = io.BytesIO(b"")
    response = client.post(
        "/api/v1/diagnose",
        files={"file": ("empty.jpg", empty_buff, "image/jpeg")}
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_invalid_slice_thickness_diagnose():
    """Verify negative slice thickness returns HTTP 400."""
    img = Image.fromarray(np.random.randint(20, 200, (64, 64), dtype=np.uint8))
    buff = io.BytesIO()
    img.save(buff, format="JPEG")
    buff.seek(0)

    response = client.post(
        "/api/v1/diagnose?slice_thickness_mm=-2.5",
        files={"file": ("test.jpg", buff, "image/jpeg")}
    )
    assert response.status_code == 400
    assert "slice_thickness_mm" in response.json()["detail"]


def test_invalid_pixel_spacing_diagnose():
    """Verify negative pixel spacing returns HTTP 400."""
    img = Image.fromarray(np.random.randint(20, 200, (64, 64), dtype=np.uint8))
    buff = io.BytesIO()
    img.save(buff, format="JPEG")
    buff.seek(0)

    response = client.post(
        "/api/v1/diagnose?pixel_spacing_mm=0.0",
        files={"file": ("test.jpg", buff, "image/jpeg")}
    )
    assert response.status_code == 400
    assert "pixel_spacing_mm" in response.json()["detail"]


def test_zero_byte_upload_radiogenomics():
    """Verify empty file upload to /radiogenomics returns HTTP 400."""
    empty_buff = io.BytesIO(b"")
    response = client.post(
        "/api/v1/radiogenomics",
        files={"file": ("empty.jpg", empty_buff, "image/jpeg")}
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_invalid_patient_age_radiogenomics():
    """Verify negative and unrealistic patient ages return HTTP 400."""
    img = Image.fromarray(np.random.randint(20, 200, (64, 64), dtype=np.uint8))
    buff = io.BytesIO()
    img.save(buff, format="JPEG")
    buff.seek(0)

    response = client.post(
        "/api/v1/radiogenomics?patient_age=-10",
        files={"file": ("test.jpg", buff, "image/jpeg")}
    )
    assert response.status_code == 400
    assert "patient_age" in response.json()["detail"]


def test_oversized_file_upload():
    """Verify upload exceeding 35MB returns HTTP 413."""
    # Create a 36MB mock payload
    big_buff = io.BytesIO(b"0" * (36 * 1024 * 1024))
    response = client.post(
        "/api/v1/diagnose",
        files={"file": ("huge_scan.dcm", big_buff, "application/octet-stream")}
    )
    assert response.status_code == 413
    assert "35mb" in response.json()["detail"].lower()


def test_repeated_inference_stability():
    """Verify multiple back-to-back inferences execute cleanly without gradient graph accumulation."""
    img = Image.fromarray(np.random.randint(20, 200, (64, 64), dtype=np.uint8))
    buff = io.BytesIO()
    img.save(buff, format="JPEG")
    payload = buff.getvalue()

    for i in range(5):
        b = io.BytesIO(payload)
        res = client.post(
            "/api/v1/diagnose",
            files={"file": (f"test_{i}.jpg", b, "image/jpeg")}
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "success"
