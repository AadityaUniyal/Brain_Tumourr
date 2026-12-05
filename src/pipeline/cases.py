"""Demo case folders for GET /api/v2/cases/{case_id} (docs/API_V2_CONTRACT.md).

Layout: <cases_dir>/<case_id>/case.json + t1.nii.gz, t1ce.nii.gz, t2.nii.gz, flair.nii.gz, seg.nii.gz.
The NIfTI images are the *preprocessed* volumes (1 mm, brain-cropped, z-scored), so the viewer shows
exactly what the model saw. Segmentation labels: 1 necrotic core, 2 oedema, 3 enhancing tumour.
`location.centroid_mm` is the tumour centroid relative to the brain-mask centroid, in mm, RAS axes.

`validate_case_json` has no dependencies beyond the standard library so the API can import it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
FILE_NAME_RE = re.compile(r"^[a-z0-9_]+\.nii\.gz$")
VOLUME_NAMES = ("t1", "t1ce", "t2", "flair")
SEG_LABELS = {"1": "necrotic core", "2": "oedema", "3": "enhancing tumour"}
QC_METHOD = "TTA flip agreement (Dice)"
IDH_SET_VALUES = {"wildtype", "mutant"}
CODEL_SET_VALUES = {"codeleted", "non-codeleted"}


def file_url(case_id: str, name: str) -> str:
    return f"/api/v2/cases/{case_id}/files/{name}"


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _prob(errors: list[str], path: str, v: Any, nullable: bool = False) -> None:
    if v is None and nullable:
        return
    if not _is_num(v) or not 0.0 <= float(v) <= 1.0:
        errors.append(f"{path} must be a probability in [0, 1]{' or null' if nullable else ''}")


def _require(errors: list[str], obj: Any, path: str, keys: tuple[str, ...]) -> bool:
    if not isinstance(obj, dict):
        errors.append(f"{path} must be an object")
        return False
    for k in keys:
        if k not in obj:
            errors.append(f"{path}.{k} missing")
    return True


def validate_case_json(obj: Any, case_dir: str | Path | None = None) -> list[str]:
    """Return a list of contract violations (empty list = valid). If case_dir is given, files must exist."""
    e: list[str] = []
    top = ("case_id", "source", "demographics", "volumes", "segmentation", "qc", "volumetrics", "location",
           "predictions", "explanations", "ground_truth", "model")
    if not _require(e, obj, "case", top):
        return e
    cid = obj.get("case_id")
    if not isinstance(cid, str) or not CASE_ID_RE.match(cid):
        e.append("case_id must match " + CASE_ID_RE.pattern)
        cid = "?"
    if not isinstance(obj.get("source"), str):
        e.append("source must be a string")
    d = obj.get("demographics")
    if _require(e, d, "demographics", ("age", "sex")):
        if d.get("age") is not None and not _is_num(d.get("age")):
            e.append("demographics.age must be a number or null")
        if d.get("sex") not in ("M", "F", None):
            e.append("demographics.sex must be 'M', 'F' or null")
    vols = obj.get("volumes")
    if not isinstance(vols, list) or [v.get("name") for v in vols if isinstance(v, dict)] != list(VOLUME_NAMES):
        e.append(f"volumes must list {VOLUME_NAMES} in order")
    else:
        for v in vols:
            fname = f"{v['name']}.nii.gz"
            if v.get("url") != file_url(cid, fname):
                e.append(f"volumes[{v['name']}].url must be {file_url(cid, fname)}")
    seg = obj.get("segmentation")
    if _require(e, seg, "segmentation", ("url", "labels")):
        if seg.get("url") != file_url(cid, "seg.nii.gz"):
            e.append("segmentation.url must point to seg.nii.gz")
        if seg.get("labels") != SEG_LABELS:
            e.append(f"segmentation.labels must be {SEG_LABELS}")
    qc = obj.get("qc")
    if _require(e, qc, "qc", ("segmentation_quality", "passed", "method")):
        _prob(e, "qc.segmentation_quality", qc.get("segmentation_quality"))
        if not isinstance(qc.get("passed"), bool):
            e.append("qc.passed must be a boolean")
    vm = obj.get("volumetrics")
    if _require(e, vm, "volumetrics", ("enhancing_cm3", "necrotic_cm3", "oedema_cm3", "total_cm3")):
        for k in ("enhancing_cm3", "necrotic_cm3", "oedema_cm3", "total_cm3"):
            if not _is_num(vm.get(k)) or vm.get(k) < 0:
                e.append(f"volumetrics.{k} must be a non-negative number")
    loc = obj.get("location")
    if _require(e, loc, "location", ("hemisphere", "crosses_midline", "centroid_mm")):
        if loc.get("hemisphere") not in ("left", "right", "bilateral", "none"):
            e.append("location.hemisphere must be left|right|bilateral|none")
        if not isinstance(loc.get("crosses_midline"), bool):
            e.append("location.crosses_midline must be a boolean")
        c = loc.get("centroid_mm")
        if c is not None and (not isinstance(c, list) or len(c) != 3 or not all(_is_num(x) for x in c)):
            e.append("location.centroid_mm must be [x, y, z] or null")
    pr = obj.get("predictions")
    if _require(e, pr, "predictions", ("idh_mutant", "codeletion_1p19q", "integrated_diagnosis", "survival")):
        idh = pr.get("idh_mutant")
        if _require(e, idh, "predictions.idh_mutant", ("probability", "conformal_set", "abstained")):
            _prob(e, "predictions.idh_mutant.probability", idh.get("probability"))
            cs = idh.get("conformal_set")
            if not isinstance(cs, list) or not set(cs) <= IDH_SET_VALUES:
                e.append(f"predictions.idh_mutant.conformal_set must be a list of {sorted(IDH_SET_VALUES)}")
        cod = pr.get("codeletion_1p19q")
        if _require(e, cod, "predictions.codeletion_1p19q", ("probability", "conformal_set", "abstained")):
            _prob(e, "predictions.codeletion_1p19q.probability", cod.get("probability"), nullable=True)
            cs = cod.get("conformal_set")
            if cs is not None and (not isinstance(cs, list) or not set(cs) <= CODEL_SET_VALUES):
                e.append(f"predictions.codeletion_1p19q.conformal_set must be null or a list of {sorted(CODEL_SET_VALUES)}")
            if cod.get("probability") is None and "not_applicable_reason" not in cod:
                e.append("predictions.codeletion_1p19q needs not_applicable_reason when probability is null")
        dx = pr.get("integrated_diagnosis")
        if _require(e, dx, "predictions.integrated_diagnosis", ("label", "abstained", "reasons")):
            if not isinstance(dx.get("abstained"), bool) or not isinstance(dx.get("reasons"), list):
                e.append("integrated_diagnosis.abstained must be bool and reasons a list")
            elif dx["abstained"] and not dx["reasons"]:
                e.append("an abstained diagnosis must give at least one reason")
            elif not dx["abstained"] and not isinstance(dx.get("label"), str):
                e.append("a non-abstained diagnosis needs a label")
        sv = pr.get("survival")
        if sv is not None and _require(e, sv, "predictions.survival",
                                       ("curve", "curve_ci", "baseline_age_sex_curve", "median_months")):
            for pt in sv.get("curve", []):
                _prob(e, "predictions.survival.curve[].survival", pt.get("survival"))
    if not isinstance(obj.get("explanations"), list):
        e.append("explanations must be a list")
    gt = obj.get("ground_truth")
    if gt is not None and not isinstance(gt, dict):
        e.append("ground_truth must be an object or null")
    m = obj.get("model")
    if _require(e, m, "model", ("model_id", "sha256")) and not isinstance(m.get("model_id"), str):
        e.append("model.model_id must be a string")
    if case_dir is not None:
        for name in (*VOLUME_NAMES, "seg"):
            if not (Path(case_dir) / f"{name}.nii.gz").exists():
                e.append(f"file {name}.nii.gz missing in {case_dir}")
    return e


def build_case_json(
    case_id: str,
    source: str,
    demographics: Mapping[str, Any],
    qc: Mapping[str, Any],
    qc_passed: bool,
    volumetrics: Mapping[str, float],
    location: Mapping[str, Any],
    predictions: Mapping[str, Any],
    explanations: list[dict],
    ground_truth: Mapping[str, Any] | None,
    model_id: str,
    model_sha256: str | None,
) -> dict[str, Any]:
    """Assemble the case.json object from pipeline outputs (volumetrics = vol__* dict, location = loc dict)."""
    def r(x: Any, nd: int = 2) -> Any:
        return None if x is None else round(float(x), nd)

    return {
        "case_id": case_id,
        "source": source,
        "demographics": {"age": demographics.get("age"), "sex": demographics.get("sex")},
        "volumes": [{"name": n, "url": file_url(case_id, f"{n}.nii.gz")} for n in VOLUME_NAMES],
        "segmentation": {"url": file_url(case_id, "seg.nii.gz"), "labels": dict(SEG_LABELS)},
        "qc": {"segmentation_quality": r(qc["score"], 4), "passed": bool(qc_passed), "method": qc.get("method", QC_METHOD)},
        "volumetrics": {
            "enhancing_cm3": r(volumetrics["vol__enhancing_cm3"]),
            "necrotic_cm3": r(volumetrics["vol__necrotic_cm3"]),
            "oedema_cm3": r(volumetrics["vol__oedema_cm3"]),
            "total_cm3": r(volumetrics["vol__total_cm3"]),
        },
        "location": {"hemisphere": location.get("hemisphere", "none"),
                     "crosses_midline": bool(location.get("crosses_midline", False)),
                     "centroid_mm": None if location.get("centroid_mm") is None else [round(float(v), 1) for v in location["centroid_mm"]]},
        "predictions": dict(predictions),
        "explanations": list(explanations),
        "ground_truth": None if ground_truth is None else dict(ground_truth),
        "model": {"model_id": model_id, "sha256": model_sha256},
    }


def write_case(cases_dir: str | Path, case_json: dict[str, Any], image, seg, affine) -> Path:
    """Validate case_json, then write case.json and the five NIfTI files. Returns the case folder."""
    from .data.preprocess import save_nifti  # nibabel only needed when writing

    errors = validate_case_json(case_json)
    if errors:
        raise ValueError(f"case.json does not match the API contract: {errors[:5]}")
    folder = Path(cases_dir) / case_json["case_id"]
    folder.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(VOLUME_NAMES):
        save_nifti(image[i], affine, folder / f"{name}.nii.gz")
    save_nifti(seg.astype("uint8"), affine, folder / "seg.nii.gz")
    (folder / "case.json").write_text(json.dumps(case_json, indent=2))
    errors = validate_case_json(case_json, folder)
    if errors:
        raise ValueError(f"case folder incomplete: {errors}")
    return folder
