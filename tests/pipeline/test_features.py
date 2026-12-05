"""Feature extraction on synthetic shapes with analytic answers, and the patient-matched join."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.pipeline.data.preprocess import preprocess_arrays
from src.pipeline.data.synthetic import make_subject
from src.pipeline.features.extract import extract_case, join_features_labels
from src.pipeline.features.location import location_features
from src.pipeline.features.radiomics import NumpyBackend, glcm_features, shape_features
from src.pipeline.features.volumetrics import volumetrics


def sphere(shape, centre, r):
    g = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"))
    return np.sqrt(((g - np.array(centre)[:, None, None, None]) ** 2).sum(0)) <= r


def test_sphere_volume_and_shape_match_analytic_values():
    r = 10.0
    mask = sphere((40, 40, 40), (20, 20, 20), r)
    seg = mask.astype(np.uint8) * 2
    v = volumetrics(seg, (1.0, 1.0, 1.0))
    analytic_cm3 = 4 / 3 * np.pi * r ** 3 / 1000
    assert abs(v["vol__oedema_cm3"] - analytic_cm3) / analytic_cm3 < 0.03
    assert v["vol__enhancing_fraction"] == 0.0 and np.isnan(v["vol__oedema_to_core_ratio"])
    s = shape_features(mask, (1.0, 1.0, 1.0))
    assert 0.85 < s["sphericity"] <= 1.05
    # PyRadiomics definition: major axis = 4 * sqrt(largest PCA eigenvalue) = 4r/sqrt(5) for a solid sphere
    assert abs(s["major_axis_mm"] - 4 * r / np.sqrt(5)) / r < 0.05 and abs(s["elongation"] - 1) < 0.05
    # anisotropic voxels: same physical sphere sampled at 2 mm along z
    mask2 = sphere((40, 40, 20), (20, 20, 10), r)  # in index space; physical z-axis is 2x longer
    v2 = volumetrics(mask2.astype(np.uint8) * 2, (1.0, 1.0, 2.0))
    assert abs(v2["vol__oedema_cm3"] - 2 * analytic_cm3) / (2 * analytic_cm3) < 0.03


def test_glcm_constant_region_and_checkerboard():
    mask = np.ones((6, 6, 6), bool)
    flat = glcm_features(np.zeros((6, 6, 6)), mask, 0.25)
    assert flat["contrast"] == 0 and flat["joint_energy"] == pytest.approx(1.0)
    checker = (np.indices((6, 6, 6)).sum(0) % 2).astype(float)
    g = glcm_features(checker, mask, 0.5)
    assert g["contrast"] > 0 and g["homogeneity"] < 1


def test_location_hemisphere_and_midline():
    brain = np.zeros((40, 30, 30), np.uint8)
    brain[4:36, 4:26, 4:26] = 1
    seg = np.zeros_like(brain)
    seg[26:32, 12:18, 12:18] = 2  # well right of the centre (axis 0 increases to the Right in RAS)
    loc = location_features(seg, brain, (1, 1, 1))
    assert loc["hemisphere"] == "right" and not loc["crosses_midline"] and loc["loc__offset_x_norm"] > 0
    seg[:] = 0
    seg[12:28, 8:22, 8:22] = 2  # straddles the midline
    loc = location_features(seg, brain, (1, 1, 1))
    assert loc["crosses_midline"] and loc["hemisphere"] == "bilateral"


def test_extract_case_and_join_are_patient_matched():
    images, seg = make_subject((32, 32, 32), radius=7)
    case = preprocess_arrays("P1", images, np.eye(4), (1, 1, 1), seg)
    cfg = {"backend": "numpy", "bin_width": 0.25, "min_region_voxels": 27}
    row = extract_case(case, case.seg, cfg, NumpyBackend())
    assert row["subject_id"] == "P1" and row["vol__total_cm3"] > 0
    assert any(k.startswith("rad__flair_et_glcm_") for k in row)
    assert any(k.startswith("rad__wt_shape_") for k in row)
    feats = pd.DataFrame([row])
    manifest = pd.DataFrame({"subject_id": ["P1", "P2"], "idh": ["mutant", "wildtype"]})
    joined = join_features_labels(feats, manifest)
    assert joined.loc[0, "idh"] == "mutant" and len(joined) == 1
    with pytest.raises(ValueError):  # a feature row from an unknown subject can never be labelled
        join_features_labels(pd.DataFrame([{**row, "subject_id": "P9"}]), manifest)
    with pytest.raises(ValueError):  # duplicated subject in features
        join_features_labels(pd.concat([feats, feats]), manifest)
