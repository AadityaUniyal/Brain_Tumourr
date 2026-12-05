"""
The radiogenomics (IDH, 1p/19q, survival) endpoint is withdrawn: it must answer 410 Gone, never a prediction.
"""
import io

from fastapi.testclient import TestClient

from api.app import app


def test_radiogenomics_endpoint_is_withdrawn():
    client = TestClient(app)
    assert client.get("/health").status_code == 200

    resp = client.post(
        "/api/v1/radiogenomics?patient_age=48.5&patient_sex=MALE",
        files={"file": ("test_scan.png", io.BytesIO(b"\x89PNG"), "image/png")},
    )
    assert resp.status_code == 410
    body = resp.json()
    assert "withdrawn" in body["detail"].lower()
    assert "idh_mutation_probability" not in body
