"""
Tests for Milestone A & B Backend Capabilities:
1. Eloquent Cortex Stereotactic Proximity Atlas & Resectability Index
2. Diagnostic API eloquent_atlas field integration
3. RANO 2.0 Longitudinal Serial Assessment & Pseudoprogression Watch
4. Bounded Azure Table Registry & Audit Event endpoints
5. Custom RESECT-SIM parameters stamped in PDF Tumor Board Export
"""
import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from api.app import app
from src.inference.tumor_quantification import compute_eloquent_cortex_proximity

client = TestClient(app)


def test_eloquent_atlas_empty_mask():
    empty = np.zeros((128, 128), dtype=np.uint8)
    res = compute_eloquent_cortex_proximity(empty, pixel_spacing_mm=0.8)
    assert res["safe_max_eor_pct"] == 100
    assert len(res["hubs"]) == 6
    assert res["resectability_index"] >= 90.0


def test_eloquent_atlas_broca_left_hemisphere():
    # Tumor at normalized x ~ 0.72, y ~ 0.30 (Radiological Left Inferior Frontal / Broca)
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[32:44, 86:98] = 1
    res = compute_eloquent_cortex_proximity(mask, pixel_spacing_mm=0.8)
    assert "Left" in res["laterality"]
    assert res["hubs"][0]["clearance_mm"] <= 5.0
    assert res["hubs"][0]["risk_level"] == "INFILTRATING"
    assert res["safe_max_eor_pct"] == 84
    assert "Broca" in res["dominant_tract_at_risk"]


def test_diagnose_includes_eloquent_atlas():
    img = Image.fromarray(np.random.randint(20, 220, (128, 128), dtype=np.uint8))
    buff = io.BytesIO()
    img.save(buff, format="PNG")
    buff.seek(0)

    res = client.post(
        "/api/v1/diagnose",
        files={"file": ("synthetic.png", buff, "image/png")},
    )
    assert res.status_code == 200
    data = res.json()
    atlas = data["quantification"]["eloquent_atlas"]
    assert atlas is not None
    assert len(atlas["coords_3d"]) == 3
    assert len(atlas["hubs"]) == 6
    assert 0.0 <= atlas["resectability_index"] <= 100.0


def test_rano_serial_progression_and_pseudoprogression():
    # Case 1: PD + within 12 weeks post-radiation -> Pseudoprogression Watch
    payload_pseudo = {
        "baseline_major_mm": 30.0,
        "baseline_minor_mm": 20.0,
        "baseline_volume_cm3": 12.0,
        "followup_major_mm": 38.0,
        "followup_minor_mm": 25.0,
        "followup_volume_cm3": 18.0,
        "interval_weeks": 10.0,
        "post_radiation": True,
        "idh_mutant": True,
    }
    res = client.post("/api/v1/rano-serial", json=payload_pseudo)
    assert res.status_code == 200
    d = res.json()
    assert d["rano_status"] == "PD"
    assert d["pseudoprogression_watch"] is True
    assert "Pseudoprogression Watch" in d["clinical_rationale"]

    # Case 2: >=50% reduction -> PR
    payload_pr = {
        "baseline_major_mm": 40.0,
        "baseline_minor_mm": 30.0,
        "baseline_volume_cm3": 30.0,
        "followup_major_mm": 20.0,
        "followup_minor_mm": 15.0,
        "followup_volume_cm3": 8.0,
        "interval_weeks": 12.0,
        "post_radiation": True,
        "idh_mutant": False,
    }
    res_pr = client.post("/api/v1/rano-serial", json=payload_pr)
    assert res_pr.status_code == 200
    assert res_pr.json()["rano_status"] == "PR"


def test_registry_and_audit_endpoints(monkeypatch):
    reg = client.get("/api/v1/registry?limit=10")
    assert reg.status_code == 200
    assert "records" in reg.json()

    assert client.get("/api/v1/audit-events?limit=10").status_code == 401

    monkeypatch.setenv("SULCUS_ATTENDING_ACCESS_CODE", "frontier-test-code")
    tok = client.post(
        "/api/v1/auth/session", json={"npi": "NPI-T", "is_guest": False, "access_code": "frontier-test-code"}
    ).json()["session_token"]
    aud = client.get("/api/v1/audit-events?limit=10", headers={"Authorization": f"Bearer {tok}"})
    assert aud.status_code == 200
    assert "events" in aud.json()


def test_export_report_with_custom_resect_sim_params():
    img = Image.new("L", (128, 128), color=140)
    buff = io.BytesIO()
    img.save(buff, format="PNG")
    buff.seek(0)

    res = client.post(
        "/api/v1/export-report?target_eor_pct=92&adjuvant_regimen=Stupp+%2B+TTFields",
        files={"file": ("plan_scan.png", buff, "image/png")},
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.content.startswith(b"%PDF-")
