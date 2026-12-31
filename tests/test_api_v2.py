"""API v2 tests: torch-free slice serving, evidence, cases, auth. Needs models/serving (scripts/export_serving_bundle.py)."""
import json
import time
from math import erf, sqrt
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import app

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "models" / "serving" / "slice_manifest.json"
needs_bundle = pytest.mark.skipif(not BUNDLE.exists(), reason="serving bundle not exported")
GRID = json.loads(BUNDLE.read_text())["input_size"] if BUNDLE.exists() else [128, 128]
client = TestClient(app)
ACCESS = "v2-test-code-1234"


def _synthetic_slice(size=256, tumour=True) -> bytes:
    img = np.zeros((size, size), np.uint8)
    cv2.ellipse(img, (size // 2, size // 2), (size // 3, size // 2 - 20), 0, 0, 360, 90, -1)
    if tumour:
        cv2.circle(img, (size // 2 + 30, size // 2 - 20), size // 10, 230, -1)
    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def _attending(monkeypatch):
    monkeypatch.setenv("SULCUS_ATTENDING_ACCESS_CODE", ACCESS)
    r = client.post("/api/v2/auth/session", json={"is_guest": False, "name": "Dr Test", "access_code": ACCESS})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['session_token']}"}


def test_meta_lists_models_and_withdrawn():
    body = client.get("/api/v2/meta").json()
    assert body["research_use_only"] is True
    ids = {m["model_id"]: m for m in body["models"]}
    assert ids["neurovision-dualhead-v3"]["status"] == "active"
    assert ids["sulcus-glioma-3d-v1"]["status"] in {"not_trained", "active"}
    assert any(w["model_id"].startswith("neurovision-radiogenomics") for w in body["withdrawn"])


def test_evidence_reports_validation_calibrated_numbers():
    body = client.get("/api/v2/evidence").json()
    sm = body["slice_model"]
    assert sm["test_set"]["patients"] == 35
    acc = sm["overall"]["accuracy"]
    assert acc["ci_low"] <= acc["value"] <= acc["ci_high"]
    unc = sm["uncertainty"]
    # Honest reporting: measured test coverage is below the 95% target and the API must say so.
    assert unc["conformal_coverage"]["value"] < unc["conformal_target_coverage"]
    assert sm["leakage"]["patient_split_leakage_pct"] == 0.0
    assert len(body["limitations"]) >= 3
    assert "0.989" not in json.dumps(unc)  # the old test-tuned selective accuracy is gone


@needs_bundle
def test_slice_analyze_contract_and_calibration_rules():
    r = client.post("/api/v2/slice/analyze", files={"file": ("s.png", _synthetic_slice(), "image/png")})
    assert r.status_code == 200, r.text
    b = r.json()
    probs = b["prediction"]["probabilities"]
    assert set(probs) == {"Meningioma", "Glioma", "Pituitary"}
    assert abs(sum(probs.values()) - 1) < 1e-3
    assert b["prediction"]["label"] == max(probs, key=probs.get)
    assert b["prediction"]["label"] in b["prediction"]["conformal_set"]
    assert b["decision"]["accepted"] == (len(b["decision"]["reasons"]) == 0)
    if len(b["prediction"]["conformal_set"]) > 1:
        assert any("conformal" in s for s in b["decision"]["reasons"])
    for k in ("slice_png", "mask_png", "cam_png"):
        assert b["images"][k].startswith("data:image/png;base64,")
    assert b["images"]["size"] == GRID
    assert len(b["model"]["sha256"]) == 64


@needs_bundle
def test_measurements_use_model_grid_spacing():
    m = client.post(
        "/api/v2/slice/analyze?pixel_spacing_mm=1.0", files={"file": ("a.png", _synthetic_slice(256), "image/png")}
    ).json()["measurements"]
    # 256 px at 1.0 mm resampled onto the model grid (128 or 256 px) = 256 / grid mm per model pixel.
    assert m["model_grid_spacing_mm"] == pytest.approx(256 / GRID[0])
    assert m["native_size"] == [256, 256]


@needs_bundle
def test_slice_analyze_rejects_bad_input():
    post = lambda name, data, q="": client.post(f"/api/v2/slice/analyze{q}", files={"file": (name, data, "image/png")})
    assert post("x.png", b"").status_code == 400
    assert post("x.png", b"not an image").status_code == 422
    assert post("x.exe", b"MZ....").status_code == 422
    assert post("x.png", _synthetic_slice(), "?pixel_spacing_mm=0").status_code == 422


def test_numpy_gradcam_gradient_matches_finite_differences():
    from src.serving.gradcam import head_input_gradient

    rng = np.random.default_rng(1)
    head = {
        "w1": rng.normal(size=(16, 8)) * 0.3, "b1": rng.normal(size=16) * 0.1, "ln_g": 1 + rng.normal(size=16) * 0.1,
        "ln_b": rng.normal(size=16) * 0.1, "ln_eps": 1e-5, "w2": rng.normal(size=(3, 16)), "b2": np.zeros(3),
    }

    def logit(e, k):
        h = head["w1"] @ e + head["b1"]
        y = head["ln_g"] * (h - h.mean()) / np.sqrt(h.var() + head["ln_eps"]) + head["ln_b"]
        a = np.array([0.5 * v * (1 + erf(v / sqrt(2))) for v in y])
        return float(head["w2"][k] @ a + head["b2"][k])

    e = rng.normal(size=8)
    eye = np.eye(8)
    for k in range(3):
        g = head_input_gradient(head, e, k)
        fd = np.array([(logit(e + 1e-5 * eye[i], k) - logit(e - 1e-5 * eye[i], k)) / 2e-5 for i in range(8)])
        assert np.allclose(g, fd, atol=1e-6)


def test_cases_empty_and_path_safety(tmp_path, monkeypatch):
    monkeypatch.setenv("CASES_DIR", str(tmp_path))
    assert client.get("/api/v2/cases").json() == {"cases": []}
    case = tmp_path / "TCGA-02-0003"
    case.mkdir()
    (case / "case.json").write_text(json.dumps({"case_id": "TCGA-02-0003", "demographics": {"age": 50}}))
    (case / "t1.nii.gz").write_bytes(b"\x1f\x8b fake")
    assert client.get("/api/v2/cases").json()["cases"][0]["age"] == 50
    assert client.get("/api/v2/cases/TCGA-02-0003").status_code == 200
    assert client.get("/api/v2/cases/TCGA-02-0003/files/t1.nii.gz").status_code == 200
    assert client.get("/api/v2/cases/TCGA-02-0003/files/case.json").status_code == 404
    assert client.get("/api/v2/cases/..%2F..%2Fetc/files/t1.nii.gz").status_code == 404
    assert client.get("/api/v2/cases/missing").status_code == 404


def test_jobs_need_attending_and_trained_pipeline(monkeypatch):
    assert client.post("/api/v2/jobs").status_code == 401
    guest = client.post("/api/v2/auth/session", json={"is_guest": True}).json()
    assert guest["role"] == "viewer"
    assert client.post("/api/v2/jobs", headers={"Authorization": f"Bearer {guest['session_token']}"}).status_code == 403
    r = client.post("/api/v2/jobs", headers=_attending(monkeypatch))
    assert r.status_code == 503 and "not trained" in r.json()["detail"]


def test_auth_and_audit(monkeypatch):
    import api.auth as auth_mod

    monkeypatch.setattr(auth_mod, "_FAILED_LOGINS", {})
    monkeypatch.delenv("SULCUS_ATTENDING_ACCESS_CODE", raising=False)
    assert client.post("/api/v2/auth/session", json={"is_guest": False, "access_code": "x"}).status_code == 403
    headers = _attending(monkeypatch)
    assert client.post("/api/v2/auth/session", json={"is_guest": False, "access_code": "wrong"}).status_code == 401
    events = client.get("/api/v2/audit?limit=10", headers=headers).json()["events"]
    assert any(e["event_type"] == "CLINICAL_SESSION_REJECTED" for e in events)
    assert client.get("/api/v2/audit").status_code == 401
    old = int(time.time()) - auth_mod.SESSION_TTL_SECONDS - 5
    expired = f"slc|attending|X|{old}|{auth_mod.sign_session('attending', 'X', old)}"
    assert client.get("/api/v2/audit", headers={"Authorization": f"Bearer {expired}"}).status_code == 401


def test_unknown_api_paths_are_json_404_not_spa_fallback():
    for url in ("/api/v2/nonexistent", "/api/v1/zzz-not-a-route", "/api/v2/cases/..%2F..%2Fetc/files/t1.nii.gz"):
        r = client.get(url)
        assert r.status_code == 404, url
        assert r.headers["content-type"].startswith("application/json"), url


def test_pipeline_evidence_hides_synthetic_smoke_tests(tmp_path, monkeypatch):
    import api.routes.v2 as v2

    (tmp_path / "pipeline").mkdir()
    summary = tmp_path / "pipeline" / "summary.json"
    monkeypatch.setattr(v2, "METRICS_DIR", tmp_path)
    summary.write_text(json.dumps({"status": "synthetic_smoke_test", "tasks": {"idh": {"rows": []}}}))
    assert v2._pipeline_evidence() is None
    summary.write_text(json.dumps({"status": "external_test", "tasks": {"idh": {"rows": []}}}))
    assert v2._pipeline_evidence()["status"] == "external_test"


SAMPLES = ROOT / "web" / "public" / "samples"


@needs_bundle
def test_ood_check_rejects_non_mri_drawing_but_accepts_real_samples():
    # Regression case: this drawing used to be accepted as Meningioma with 94% confidence (energy OOD check).
    img = np.zeros((512, 512), np.uint8)
    cv2.circle(img, (256, 256), 120, 120, -1)
    cv2.circle(img, (300, 220), 40, 230, -1)
    r = client.post("/api/v2/slice/analyze", files={"file": ("d.png", cv2.imencode(".png", img)[1].tobytes(), "image/png")}).json()
    ood = r["decision"]["ood"]
    assert ood["method"] == "mahalanobis"
    assert ood["is_ood"] and ood["score"] > ood["threshold"]
    assert not r["decision"]["accepted"] and "out of distribution" in r["decision"]["reasons"]

    for name in ("glioma", "meningioma", "pituitary"):
        path = SAMPLES / f"{name}_sample.png"
        if not path.exists():
            pytest.skip("bundled samples missing")
        res = client.post("/api/v2/slice/analyze", files={"file": (path.name, path.read_bytes(), "image/png")}).json()
        assert res["decision"]["ood"]["is_ood"] is False, name


def test_mahalanobis_score_prefers_nearest_class():
    from src.serving.ood import fit_mahalanobis, mahalanobis_score

    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0, 1, (200, 4)), rng.normal(5, 1, (200, 4))]
    y = np.r_[np.zeros(200, int), np.ones(200, int)]
    stats = fit_mahalanobis(x, y, num_classes=2)
    near, far = mahalanobis_score(np.array([[5.0, 5, 5, 5], [30.0, -30, 30, -30]]), stats)
    assert near < 10 < far


def test_evidence_includes_ood_benchmark():
    ood = client.get("/api/v2/evidence").json()["slice_model"]["ood"]
    assert ood is not None and ood["proxy_sets"]
    assert all(0.0 <= s["detection_rate"] <= 1.0 for s in ood["proxy_sets"])
    assert ood["test_false_rejection"]["value"] < 0.1


# ------------------------------------------------------------------------------------------ test-set explorer
EXPLORER = Path(__file__).resolve().parents[1] / "reports" / "explorer" / "test_explorer.json"
needs_explorer = pytest.mark.skipif(not EXPLORER.exists(), reason="explorer not built")


@needs_explorer
def test_explorer_lists_every_test_slice_and_matches_calibration():
    r = client.get("/api/v2/explorer")
    assert r.status_code == 200
    d = r.json()
    assert d["summary"]["n"] == len(d["records"]) == 474
    cal = json.loads((Path(__file__).resolve().parents[1] / "reports/metrics/slice_calibration.json").read_text(encoding="utf-8"))
    assert abs(d["summary"]["accuracy"] - cal["test_metrics"]["accuracy"]["value"]) < 0.0025
    assert set(d["analysis"]["per_class"]) == set(d["classes"])


@needs_explorer
def test_explorer_images_are_pngs_and_bad_ids_404():
    for kind in ("image", "mask"):
        r = client.get(f"/api/v2/explorer/0/{kind}.png")
        assert r.status_code == 200 and r.content[:8] == b"\x89PNG\r\n\x1a\n"
        assert "immutable" in r.headers["cache-control"]
    assert client.get("/api/v2/explorer/99999/image.png").status_code == 404
    assert client.get("/api/v2/explorer/0/other.png").status_code == 404


@needs_explorer
@needs_bundle
def test_explorer_rerun_reproduces_the_stored_decision():
    records = client.get("/api/v2/explorer").json()["records"]
    for rec in records[:5]:
        out = client.post(f"/api/v2/explorer/{rec['id']}/analyze").json()
        assert out["prediction"]["label"] == rec["pred"]
        assert out["decision"]["accepted"] == rec["accepted"]


def test_explorer_atlas_holds_every_slice_in_record_order():
    import cv2
    import numpy as np

    n = len(client.get("/api/v2/explorer").json()["records"])
    r = client.get("/api/v2/explorer/atlas.png")
    assert r.status_code == 200 and r.content[:8] == b"\x89PNG\r\n\x1a\n"
    tile, cols = int(r.headers["x-atlas-tile"]), int(r.headers["x-atlas-cols"])
    sheet = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert sheet.shape == (-(-n // cols) * tile, cols * tile)
    # tile 0 is slice 0, downsampled
    first = cv2.imdecode(np.frombuffer(client.get("/api/v2/explorer/0/image.png").content, np.uint8), cv2.IMREAD_GRAYSCALE)
    expected = cv2.resize(first, (tile, tile), interpolation=cv2.INTER_AREA)
    assert np.abs(sheet[:tile, :tile].astype(int) - expected.astype(int)).max() <= 1


def test_evidence_note_reports_targets_from_the_numbers():
    u = client.get("/api/v2/evidence").json()["slice_model"]["uncertainty"]
    cov = u["conformal_coverage"]["value"]
    expected = "met" if cov >= u["conformal_target_coverage"] else "not met"
    assert f"conformal coverage {cov:.1%} vs {u['conformal_target_coverage']:.0%} target ({expected})" in u["note"]


def test_evidence_reports_where_outlines_fail():
    sf = client.get("/api/v2/evidence").json()["slice_model"]["segmentation_failures"]
    assert sf is not None, "reports/metrics/lesion_failure_analysis.json is missing"
    names = [r["name"] for r in sf["out_of_fold"]["by_contrast"]]
    assert names == ["darker (<0.95)", "similar (0.95-1.15)", "enhancing (>1.15)"]
    assert sum(r["n"] for r in sf["out_of_fold"]["by_contrast"]) == sf["out_of_fold"]["n"]
    for r in sf["out_of_fold"]["by_contrast"] + sf["out_of_fold"]["by_size"]:
        lo, hi = r["dice_ci"]
        assert lo <= r["dice_mean"] <= hi
    assert sf["test"] is not None and sf["threshold"]["current"] == 0.5
    for t in sf["fix_trials"]:  # each trial compares the same contrast bins, and its verdict matches its flag
        assert [r["name"] for r in t["by_contrast"]] == names == [r["name"] for r in t["baseline_by_contrast"]]
        assert t["verdict"].startswith("Kept" if t["kept"] else "Rejected")


def test_evidence_reports_the_external_test_of_the_deployed_model():
    x = client.get("/api/v2/evidence").json()["slice_model"]["external"]
    assert x is not None, "reports/metrics/external/kaggle_v2_results.json is missing"
    # Measured on the checkpoint this deployment serves.
    active = {m["model_id"]: m for m in client.get("/api/v2/meta").json()["models"]}["neurovision-dualhead-v3"]
    assert x["model_sha256"] == active["sha256"]
    # Every image is accounted for, and what was kept is exactly what was scored.
    assert [r["name"] for r in x["removal"]] == ["Meningioma", "Glioma", "Pituitary", "No tumour"]
    for r in x["removal"]:
        assert r["figshare_copies"] + r["recropped_copies"] + r["internal_copies"] + r["kept"] == r["images"]
    kept = {r["name"]: r["kept"] for r in x["removal"]}
    t, n = x["tumour"], x["no_tumour"]
    assert t["n_per_class"] == {k: kept[k] for k in ("Meningioma", "Glioma", "Pituitary")} and t["n"] == sum(t["n_per_class"].values())
    assert n["n"] == kept["No tumour"] and sum(n["answered_as"].values()) == n["answered_count"]
    for m in ("accuracy", "balanced_accuracy", "conformal_coverage", "answered", "selective_accuracy", "rejected_as_unfamiliar"):
        assert t[m]["ci_low"] <= t[m]["value"] <= t[m]["ci_high"], m
    assert t["answered_count"] == round(t["answered"]["value"] * t["n"])
    assert t["selective_accuracy"]["value"] == pytest.approx(t["answered_correct"] / t["answered_count"], abs=1e-4)
    # The limitations must no longer claim there is no external test.
    assert not any("no external validation" in s for s in client.get("/api/v2/evidence").json()["limitations"])


def test_evidence_reports_the_classical_baselines_against_the_deployed_model():
    sm = client.get("/api/v2/evidence").json()["slice_model"]
    b = sm["baselines"]
    assert b is not None, "reports/metrics/baseline_classical.json is missing"
    assert {r["name"] for r in b["rows"]} == {
        "HOG + LBP + histogram, gradient boosting", "HOG + LBP + histogram, logistic regression"}
    for r in b["rows"]:
        for k in ("accuracy", "balanced_accuracy", "macro_auroc", "accuracy_gap"):
            assert r[k]["ci_low"] <= r[k]["value"] <= r[k]["ci_high"], (r["name"], k)
        # The gap is against the same deployed model the page reports.
        assert r["accuracy_gap"]["value"] == pytest.approx(r["accuracy"]["value"] - sm["overall"]["accuracy"]["value"], abs=1e-3)


def test_on_device_evidence_says_whether_the_served_browser_model_is_the_measured_one(tmp_path, monkeypatch):
    from api.routes import v2

    measured = json.loads((ROOT / "reports" / "metrics" / "on_device_int8.json").read_text())["model_sha256"]["int8"]
    monkeypatch.setenv("WEB_DIST_DIR", str(tmp_path))
    d = v2._on_device_evidence()
    assert d["served_model_sha256"] is None and d["served_is_measured"] is None  # no browser model deployed

    (tmp_path / "model").mkdir()
    bundle = tmp_path / "model" / "slice_bundle.json"
    bundle.write_text(json.dumps({"model_sha256": measured}))
    d = v2._on_device_evidence()
    assert d["served_is_measured"] is True and d["model_sha256"] == measured

    bundle.write_text(json.dumps({"model_sha256": "0" * 64}))
    assert v2._on_device_evidence()["served_is_measured"] is False
