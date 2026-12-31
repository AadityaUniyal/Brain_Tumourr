"""API v2 (docs/API_V2_CONTRACT.md): the routes the redesigned frontend in web/ uses. No torch is imported here."""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, Depends, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from api import auth
from api.ratelimit import client_ip, limit_analysis
from api.version import APP_VERSION  # also re-exported for api.app

ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = ROOT / "reports" / "metrics"
REGISTRY_PATH = ROOT / "models" / "model_registry.json"
PIPELINE_MANIFEST = ROOT / "models" / "pipeline" / "pipeline_manifest.json"
MAX_SLICE_UPLOAD = 35 * 1024 * 1024
CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
FILE_NAME_RE = re.compile(r"^[a-z0-9_]+\.nii\.gz$")

router = APIRouter(prefix="/api/v2", tags=["v2"])

LIMITATIONS = [
    "Research prototype. Not a medical device and not for clinical decisions.",
    "The 2D slice model was trained and tested on one public dataset (Figshare, Cheng et al.; 233 patients). On 222 "
    "tumour images from other sources (a Kaggle set, after removing the Figshare slices it contains) its accuracy "
    "falls from 91% to 63%, its confidence and uncertainty sets are no longer calibrated, and it declines to answer "
    "89% of them.",
    "Calibration (temperature, per-class conformal thresholds, OOD threshold, confidence threshold) is fitted on "
    "out-of-fold scores from all five training folds (v3.1). The first version used one easy fold and was too "
    "permissive on harder patients; the refit was made after seeing that, and is disclosed as a post-hoc change. "
    "On test, conformal coverage is 93.5% against a 95% target (pituitary 90.7%), selective accuracy is 95.5% "
    "(target 95%) on the 89.5% of slices it answers, and 4.9% of genuine slices are flagged as unfamiliar. "
    "Reported as measured; nothing was tuned on the test split.",
    "5-fold cross-validation accuracy is 95.9% (SD 2.3%) but held-out test accuracy is 91.1%: performance varies "
    "between patient groups, and the test set (35 patients) gives wide intervals.",
    "Segmentation Dice is 0.78 on test: masks and RANO measurements are estimates, not expert contours.",
    "Measurements need correct pixel spacing. Spacing is read from DICOM tags; for other formats the value "
    "you enter is assumed to apply to the uploaded image.",
    "The model sees one slice, not a volume, and only three tumour classes; any other finding (including a "
    "normal scan) is forced into one of the three classes unless flagged as out of distribution. Of 428 "
    "tumour-free scans from another source, 19 got through and were all reported as glioma.",
    "The out-of-distribution check (Mahalanobis distance on the model's image features) caught all proxy images "
    "(photos, text, textures, other medical images, shapes, noise) except 3% of heavily corrupted MRI slices. On real "
    "scans from other sources it refused 96% of tumour-free brain scans (mostly T2 or FLAIR, a few CT) but also 89% of "
    "tumour images, including clean post-contrast T1 slices: it flags an unfamiliar source, not only the wrong kind of "
    "scan. It was never tested on other organs. Do not rely on it alone.",
]


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _cases_dir() -> Path:
    return Path(os.getenv("CASES_DIR", str(ROOT / "cases")))


def _pipeline_status() -> Dict[str, Any]:
    manifest = _read_json(PIPELINE_MANIFEST)
    if manifest and manifest.get("status") == "active":
        return {"status": "active", "sha256": manifest.get("sha256")}
    return {"status": "not_trained", "sha256": None}


def _registry() -> Dict[str, Any]:
    return _read_json(REGISTRY_PATH) or {}


# ---------------------------------------------------------------------------------------------------------- meta
@router.get("/meta")
def get_meta() -> Dict[str, Any]:
    reg = _registry()
    models: List[Dict[str, Any]] = [
        {"model_id": m["model_id"], "task": "2d_slice", "status": "active", "sha256": m.get("sha256")}
        for m in reg.get("active_production_models", [])
    ]
    p3d = _pipeline_status()
    models.append({"model_id": "sulcus-glioma-3d-v1", "task": "3d_glioma_pipeline", **p3d})
    return {
        "app_version": APP_VERSION,
        "research_use_only": True,
        "models": models,
        "withdrawn": [
            {"model_id": m["model_id"], "reason": m.get("withdrawn_reason", "")} for m in reg.get("withdrawn_models", [])
        ],
        "attending_sign_in_enabled": auth.attending_sign_in_enabled(),
    }


# ------------------------------------------------------------------------------------------------------ evidence
def _uncertainty_note(cal: Dict[str, Any], tm: Dict[str, Any]) -> str:
    """States, from the numbers, which held-out-fitted targets the untouched test split met."""
    cov_target = 1 - cal["calibration"]["conformal"]["alpha"]
    acc_target = cal["calibration"]["selective"]["target_validation_accuracy"]
    parts = []
    cov = tm.get("conformal_coverage", {}).get("value")
    if cov is not None:
        parts.append(f"conformal coverage {cov:.1%} vs {cov_target:.0%} target ({'met' if cov >= cov_target else 'not met'})")
    sel = tm.get("selective_accuracy", {}).get("value")
    if sel is not None:
        parts.append(f"selective accuracy {sel:.1%} vs {acc_target:.0%} target ({'met' if sel >= acc_target else 'not met'})")
    src = cal["calibration"].get("fitted_on", "validation data")
    src = src.split(";")[0].split(" (")[0]
    return f"Thresholds fitted on {src}, never on test. On the test split: " + "; ".join(parts) + "."


def _ci(metrics: Dict[str, Any], key: str) -> Optional[Dict[str, float]]:
    m = metrics.get(key)
    return {"value": m["value"], "ci_low": m["ci_low"], "ci_high": m["ci_high"]} if m else None


@lru_cache(maxsize=1)
def _slice_evidence() -> Optional[Dict[str, Any]]:
    bench = _read_json(METRICS_DIR / "benchmark_results.json")
    cal = _read_json(METRICS_DIR / "slice_calibration.json")
    leak = _read_json(METRICS_DIR / "leakage_audit_comparison.json")
    ood = _read_json(METRICS_DIR / "ood_evaluation.json")
    if not bench or not cal:
        return None
    test = bench["held_out_test_results"]
    tm = cal["test_metrics"]
    labels = ["Meningioma", "Glioma", "Pituitary"]
    return {
        "test_set": {**cal["test_set"], "source": "Figshare brain tumour dataset (Cheng et al.), patient-level split"},
        "overall": {
            "accuracy": _ci(tm, "accuracy"),
            "balanced_accuracy": _ci(tm, "balanced_accuracy"),
            "macro_f1": {"value": round(test["overall"]["macro_f1"], 4), "ci_low": None, "ci_high": None},
            "auroc_macro": {"value": round(test["overall"]["auroc_macro"], 4), "ci_low": None, "ci_high": None},
            "ece_after_temperature": _ci(tm, "ece"),
            "ece_before_temperature": cal.get("test_ece_before_temperature"),
        },
        "per_class": {
            k: {"precision": round(v["precision"], 3), "recall": round(v["recall"], 3), "f1": round(v["f1_score"], 3),
                "support": v["support"]}
            for k, v in test["per_class"].items()
        },
        "confusion_matrix": {"labels": labels, "matrix": test["confusion_matrix"]},
        "segmentation": {
            "dice": _ci(tm, "dice_mean"),
            "iou": round(test["segmentation"]["mean_intersection_over_union"], 4),
        },
        "uncertainty": {
            "conformal_target_coverage": 1 - cal["calibration"]["conformal"]["alpha"],
            "conformal_coverage": _ci(tm, "conformal_coverage"),
            "conformal_mean_set_size": _ci(tm, "conformal_mean_set_size"),
            "selective_target_accuracy": cal["calibration"]["selective"]["target_validation_accuracy"],
            "selective_coverage": _ci(tm, "selective_coverage"),
            "selective_accuracy": _ci(tm, "selective_accuracy"),
            "per_class_coverage": {
                c: _ci(tm, f"conformal_coverage_{c.lower()}") for c in labels if f"conformal_coverage_{c.lower()}" in tm
            },
            "fitted_on": cal["calibration"]["fitted_on"],
            "note": _uncertainty_note(cal, tm),
            "calibration": {
                "temperature": cal["calibration"]["temperature"],
                "conformal_q_hat": cal["calibration"]["conformal"]["q_hat"],
                "conformal_method": cal["calibration"]["conformal"].get("method", "marginal"),
                "conformal_q_hat_per_class": cal["calibration"]["conformal"].get("q_hat_per_class"),
                "confidence_threshold": cal["calibration"]["selective"]["confidence_threshold"],
                "ood_threshold": cal["calibration"]["ood"]["mahalanobis_threshold"],
            },
        },
        "ood": {
            "method": "Mahalanobis distance of the image embedding (training-fold statistics; threshold = 95th percentile of the calibration scores)",
            "test_false_rejection": _ci(tm, "ood_false_rejection"),
            "proxy_sets": [
                {"name": name, "n": v["n"], "detection_rate": v["detection_rate"]["mahalanobis"],
                 "previous_energy_detection_rate": v["detection_rate"]["energy"],
                 "auroc": v["auroc_vs_test_id"]["mahalanobis"]}
                for name, v in ood["ood_sets"].items()
            ],
            "caveats": ood.get("caveats", []),
        } if ood else None,
        "bootstrap": cal.get("bootstrap"),
        "segmentation_failures": _segmentation_failures(),
        "on_device": _on_device_evidence(),
        "external": _external_evidence(),
        "baselines": _baseline_evidence(),
        "history": (_read_json(METRICS_DIR / "model_history.json") or {}).get("models"),
        "leakage": {
            "patient_split_leakage_pct": leak["gold_standard_patient_split"]["patient_leakage_percentage"],
            "naive_split_leakage_pct": leak["naive_slice_split"]["patient_leakage_percentage"],
        } if leak else None,
    }


def _on_device_evidence() -> Optional[Dict[str, Any]]:
    """reports/metrics/on_device_int8.json (scripts/quantize_for_browser.py): the browser model against the server's."""
    r = _read_json(METRICS_DIR / "on_device_int8.json")
    if not r:
        return None
    flips = r.get("disagreements", [])
    bundle = _read_json(Path(os.getenv("WEB_DIST_DIR", str(ROOT / "web" / "dist"))) / "model" / "slice_bundle.json")
    served = bundle.get("model_sha256") if bundle else None
    return {
        "method": r["method"],
        "size_mb": r["size_mb"],
        "agreement": r["agreement"],
        "test_metrics": r["test_metrics"],
        "n_slices": 474,
        "n_disagreements": len(flips),
        # The costly kind: the browser answers (wrongly) where the server would have abstained.
        "new_wrong_answers": sum(1 for f in flips if f["int8_accepted"] and not f["fp32_accepted"] and f["int8"] != f["truth"]),
        "new_abstentions": sum(1 for f in flips if f["fp32_accepted"] and not f["int8_accepted"]),
        "model_sha256": r["model_sha256"]["int8"],
        # The file this deployment actually serves to browsers. The image build re-exports and re-quantises the model,
        # and other library versions can round some weights differently, so say whether it is the measured file.
        "served_model_sha256": served,
        "served_is_measured": None if served is None else served == r["model_sha256"]["int8"],
    }


_BASELINE_NAMES = {
    "gradient_boosting": "HOG + LBP + histogram, gradient boosting",
    "logistic_regression": "HOG + LBP + histogram, logistic regression",
}


def _baseline_evidence() -> Optional[Dict[str, Any]]:
    """reports/metrics/baseline_classical.json (scripts/baseline_classical.py): simple models, same test slices."""
    r = _read_json(METRICS_DIR / "baseline_classical.json")
    if not r or not r.get("baselines"):
        return None
    return {
        "features": r["features"],
        "selection": r["selection"],
        "rows": [
            {"name": _BASELINE_NAMES.get(k, k), "accuracy": b["test"]["accuracy"],
             "balanced_accuracy": b["test"]["balanced_accuracy"], "macro_auroc": b["test"]["macro_auroc"],
             "accuracy_gap": b["minus_deployed"]["accuracy"]}
            for k, b in r["baselines"].items()
        ],
    }


_CLASS_ORDER = {"Meningioma": 0, "Glioma": 1, "Pituitary": 2, "No tumour": 3}


def _ci95(m: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """{"value", "ci95": [lo, hi]} (scripts/evaluate_external.py) -> {"value", "ci_low", "ci_high"} like the rest."""
    if not m:
        return None
    lo, hi = (m.get("ci95") or [None, None])[:2]
    return {"value": m["value"], "ci_low": lo, "ci_high": hi}


def _external_evidence() -> Optional[Dict[str, Any]]:
    """reports/metrics/external/ (scripts/dedup_external.py, scripts/evaluate_external.py): the one-shot external test."""
    res = _read_json(METRICS_DIR / "external" / "kaggle_v2_results.json")
    dedup = _read_json(METRICS_DIR / "external" / "kaggle_v2_dedup.json")
    if not res or not dedup or not res.get("tumour_images"):
        return None
    t, n = res["tumour_images"], res.get("no_tumour_images") or {}
    internal = res.get("internal_test_for_comparison", {})
    pc = dedup["per_class"]
    return {
        "dataset": dedup["dataset"],
        "model_sha256": (res.get("model") or {}).get("checkpoint_sha256"),
        "images": sum(v["images"] for v in pc.values()),
        "figshare_slices_in_dataset": dedup["figshare_slices_in_dataset"],
        "figshare_slices_total": 3064,
        "removal": [
            {"name": k, "images": v["images"], "figshare_copies": v["figshare_copies"],
             "recropped_copies": v["figshare_recropped_copies"] + v["figshare_near_copies"],
             "internal_copies": v["internal_copies"], "kept": v["kept"]}
            for k, v in sorted(pc.items(), key=lambda kv: _CLASS_ORDER.get(kv[0], len(_CLASS_ORDER)))
        ],
        "tumour": {
            "n": t["n"],
            "accuracy": _ci95(t["accuracy"]),
            "balanced_accuracy": _ci95(t["balanced_accuracy"]),
            "macro_auroc": (t.get("macro_auroc") or {}).get("value"),
            "ece": t["ece_15_bins"]["value"],
            "conformal_coverage": _ci95(t["conformal_coverage"]),
            "rejected_as_unfamiliar": _ci95(t["rejected_as_unfamiliar"]),
            "answered": _ci95(t["answered"]),
            "answered_count": t["answered_count"],
            "answered_correct": t["answered_correct"],
            "selective_accuracy": _ci95(t["selective_accuracy"]),
            "recall": {k: v["recall"]["value"] for k, v in t["per_class"].items()},
            "n_per_class": t["n_per_class"],
        },
        "no_tumour": {
            "n": n["n"],
            "refused": _ci95(n["refused"]),
            "answered_count": n["answered_count"],
            "answered_as": n["answered_as"],
            "outline_drawn_when_answered_count": n["outline_drawn_when_answered_count"],
            "mean_confidence_when_answered": n["mean_confidence_when_answered"],
        } if n else None,
        "internal": {k: (internal.get(k) or {}).get("value") for k in (
            "accuracy", "balanced_accuracy", "conformal_coverage", "selective_coverage", "selective_accuracy",
            "ood_false_rejection", "ece")},
        "caveats": res.get("caveats", []),
    }


def _segmentation_failures() -> Optional[Dict[str, Any]]:
    """reports/metrics/lesion_failure_analysis.json (scripts/analyze_lesion_failures.py), reshaped for the Evidence page."""
    r = _read_json(METRICS_DIR / "lesion_failure_analysis.json")
    if not r or "out_of_fold" not in r:
        return None

    def rows(group: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [{"name": k, "n": v["n"], "dice_mean": v.get("dice_mean"), "dice_ci": v.get("dice_mean_ci"),
                 "empty_rate": v.get("empty_rate"), "empty_ci": v.get("empty_rate_ci")} for k, v in group.items() if v.get("n")]

    oof, test = r["out_of_fold"], r.get("test") or {}
    sweep = r.get("out_of_fold_threshold_sweep") or {}
    th = sweep.get("thresholds") or {}
    return {
        "definitions": r.get("definitions"),
        "out_of_fold": {"n": oof["overall"]["n"], "by_contrast": rows(oof["by_contrast"]), "by_size": rows(oof["by_size"]),
                        "logistic": oof.get("empty_logistic_standardised_coef")},
        "test": {"n": test["overall"]["n"], "by_contrast": rows(test["by_contrast"]), "by_size": rows(test["by_size"])}
                if test else None,
        "threshold": {"current": 0.5, "best": sweep.get("best_by_mean_dice"),
                      "dice_at_current": (th.get("0.5") or {}).get("dice_mean"),
                      "dice_at_best": (th.get(str(sweep.get("best_by_mean_dice"))) or {}).get("dice_mean")} if th else None,
        "fix_trials": [{"name": t["name"], "change": t["change"], "verdict": t["verdict"], "kept": t.get("kept"),
                        "by_contrast": rows(t["candidate_by_contrast"]), "baseline_by_contrast": rows(t["baseline_by_contrast"]),
                        "classification_accuracy": t.get("classification_accuracy")}
                       for t in r.get("fix_trials", [])],
    }


def _pipeline_evidence() -> Optional[Dict[str, Any]]:
    """reports/metrics/pipeline/summary.json, but never a synthetic smoke-test run (those numbers mean nothing)."""
    summary = _read_json(METRICS_DIR / "pipeline" / "summary.json")
    if not summary or summary.get("status") == "synthetic_smoke_test":
        return None
    return summary


@router.get("/evidence")
def get_evidence() -> Dict[str, Any]:
    reg = _registry()
    return {
        "slice_model": _slice_evidence(),
        "pipeline_3d": _pipeline_evidence(),
        "limitations": LIMITATIONS,
        "withdrawn": [
            {"model_id": m["model_id"], "reason": m.get("withdrawn_reason", ""),
             "details_path": "reports/metrics/withdrawn/README.md"}
            for m in reg.get("withdrawn_models", [])
        ],
    }


# ------------------------------------------------------------------------------------------------ slice analysis
@router.post("/slice/analyze", dependencies=[Depends(limit_analysis)])
async def analyze_slice(
    file: UploadFile = File(...),
    pixel_spacing_mm: float = Query(0.8, gt=0.05, le=5.0),
    slice_thickness_mm: float = Query(3.0, gt=0.1, le=20.0),
) -> Dict[str, Any]:
    from src.serving.slice_service import ServingBundleMissing, get_slice_service

    content = await file.read(MAX_SLICE_UPLOAD + 1)
    if len(content) > MAX_SLICE_UPLOAD:
        raise HTTPException(status_code=413, detail="File too large (limit 35 MB)")
    if not content:
        raise HTTPException(status_code=400, detail="Empty upload")
    try:
        service = get_slice_service()
    except ServingBundleMissing as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = await run_in_threadpool(
            service.analyze, content, file.filename or "scan.png", pixel_spacing_mm, slice_thickness_mm
        )
    except (ValueError, ImportError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    auth.audit("SLICE_ANALYZED", "anonymous", {
        "label": result["prediction"]["label"], "accepted": result["decision"]["accepted"],
    })
    return result


# --------------------------------------------------------------------------------------------- test-set explorer
EXPLORER_DIR = ROOT / "reports" / "explorer"
_IMMUTABLE = {"Cache-Control": "public, max-age=604800, immutable"}


@lru_cache(maxsize=1)
def _explorer() -> Optional[Dict[str, Any]]:
    return _read_json(EXPLORER_DIR / "test_explorer.json")


@lru_cache(maxsize=1)
def _explorer_arrays():
    import numpy as np

    path = EXPLORER_DIR / "test_explorer.npz"
    if not path.is_file():
        return None
    with np.load(path) as z:
        return z["images"], z["gt_masks"]


@router.get("/explorer")
def get_explorer() -> Dict[str, Any]:
    data = _explorer()
    if data is None:
        raise HTTPException(status_code=404, detail="Test-set explorer has not been built (scripts/build_test_explorer.py)")
    return data


ATLAS_TILE, ATLAS_COLS = 48, 24


@lru_cache(maxsize=1)
def _explorer_atlas() -> Optional[bytes]:
    """Every test slice as one contact sheet (ATLAS_COLS per row, ATLAS_TILE px each), in record order."""
    import cv2
    import numpy as np

    arrays = _explorer_arrays()
    if arrays is None:
        return None
    images = arrays[0]
    rows = -(-len(images) // ATLAS_COLS)
    sheet = np.zeros((rows * ATLAS_TILE, ATLAS_COLS * ATLAS_TILE), np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, ATLAS_COLS)
        tile = cv2.resize(img, (ATLAS_TILE, ATLAS_TILE), interpolation=cv2.INTER_AREA)
        sheet[r * ATLAS_TILE:(r + 1) * ATLAS_TILE, c * ATLAS_TILE:(c + 1) * ATLAS_TILE] = tile
    ok, buf = cv2.imencode(".png", sheet, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return buf.tobytes() if ok else None


@router.get("/explorer/atlas.png")
def get_explorer_atlas():
    from fastapi.responses import Response

    png = _explorer_atlas()
    if png is None:
        raise HTTPException(status_code=404, detail="Test-set explorer has not been built")
    headers = {**_IMMUTABLE, "X-Atlas-Tile": str(ATLAS_TILE), "X-Atlas-Cols": str(ATLAS_COLS)}
    return Response(content=png, media_type="image/png", headers=headers)


@router.get("/explorer/{slice_id}/{kind}.png")
def get_explorer_image(slice_id: int, kind: str):
    import cv2
    import numpy as np
    from fastapi.responses import Response

    arrays = _explorer_arrays()
    if arrays is None or kind not in ("image", "mask"):
        raise HTTPException(status_code=404, detail="Not found")
    images, masks = arrays
    if not 0 <= slice_id < len(images):
        raise HTTPException(status_code=404, detail="Not found")
    if kind == "image":
        img = images[slice_id]
    else:
        h, w = images.shape[1:]
        img = (np.unpackbits(masks[slice_id])[: h * w].reshape(h, w) * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    return Response(content=buf.tobytes(), media_type="image/png", headers=_IMMUTABLE)


@router.post("/explorer/{slice_id}/analyze", dependencies=[Depends(limit_analysis)])
async def analyze_explorer_slice(slice_id: int) -> Dict[str, Any]:
    """Re-runs a stored test slice through the live model on the model grid (same result as the original file)."""
    from src.serving.slice_service import ServingBundleMissing, get_slice_service

    arrays, data = _explorer_arrays(), _explorer()
    if arrays is None or data is None or not 0 <= slice_id < len(arrays[0]):
        raise HTTPException(status_code=404, detail="Not found")
    record = data["records"][slice_id]
    try:
        service = get_slice_service()
    except ServingBundleMissing as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    img01 = arrays[0][slice_id].astype("float32") / 255.0
    result = await run_in_threadpool(service.analyze_model_grid, img01, tuple(record["native_size"]))
    auth.audit("EXPLORER_SLICE_ANALYZED", "anonymous", {
        "slice_id": slice_id, "label": result["prediction"]["label"], "accepted": result["decision"]["accepted"],
    })
    return result


# ----------------------------------------------------------------------------------------------------------- cases
def _case_path(case_id: str) -> Path:
    if not CASE_ID_RE.match(case_id):
        raise HTTPException(status_code=404, detail="Case not found")
    path = _cases_dir() / case_id
    if not (path / "case.json").is_file():
        raise HTTPException(status_code=404, detail="Case not found")
    return path


@router.get("/cases")
def list_cases() -> Dict[str, Any]:
    root = _cases_dir()
    out = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            case = _read_json(d / "case.json") if d.is_dir() and CASE_ID_RE.match(d.name) else None
            if not case:
                continue
            preds = case.get("predictions", {})
            out.append({
                "case_id": case.get("case_id", d.name),
                "source": case.get("source"),
                "age": case.get("demographics", {}).get("age"),
                "sex": case.get("demographics", {}).get("sex"),
                "integrated_diagnosis": preds.get("integrated_diagnosis"),
                "ground_truth": case.get("ground_truth"),
                "thumbnail_png": case.get("thumbnail_png"),
            })
    return {"cases": out}


@router.get("/cases/{case_id}")
def get_case(case_id: str) -> Dict[str, Any]:
    case = _read_json(_case_path(case_id) / "case.json")
    if case is None:
        raise HTTPException(status_code=500, detail="Case record is unreadable")
    case.pop("thumbnail_png", None)
    return case


@router.get("/cases/{case_id}/files/{name}")
def get_case_file(case_id: str, name: str):
    if not FILE_NAME_RE.match(name):
        raise HTTPException(status_code=404, detail="File not found")
    path = _case_path(case_id) / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, media_type="application/gzip", filename=name,
                        headers={"Cache-Control": "public, max-age=86400"})


# ------------------------------------------------------------------------------------------------------------ jobs
@router.post("/jobs", status_code=202)
async def create_job(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    auth.require_session(authorization, required_role="attending")
    if _pipeline_status()["status"] != "active":
        raise HTTPException(status_code=503, detail="3D pipeline not trained yet")
    raise HTTPException(status_code=501, detail="3D job submission is not wired up in this build")


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    raise HTTPException(status_code=404, detail="Job not found")


# ------------------------------------------------------------------------------------------------------------ auth
@router.post("/auth/session")
def create_session(request: Request, payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    client_key = client_ip(request)
    is_guest = bool(payload.get("is_guest", False))
    session = auth.issue_session(
        client_key, payload.get("name"), payload.get("name"), is_guest, payload.get("access_code")
    )
    return {k: session[k] for k in ("session_token", "role", "name", "expires_in_seconds")}


@router.get("/audit")
def get_audit(limit: int = Query(50, ge=1, le=200), authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    auth.require_session(authorization, required_role="attending")
    return {"events": auth.recent_audit(limit)}
