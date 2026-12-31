"""scripts/baseline_classical.py: the features, and the consistency of its committed results."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports/metrics/baseline_classical.json"
spec = importlib.util.spec_from_file_location("baseline_classical", ROOT / "scripts/baseline_classical.py")
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)


def test_features_are_fixed_length_deterministic_and_normalised():
    img = np.random.default_rng(0).random((256, 256)).astype(np.float16)
    f = bc.features(img)
    assert f.shape == (1806,) and np.isfinite(f).all()
    assert np.array_equal(f, bc.features(img))
    assert f[-42:-32].sum() == pytest.approx(1, abs=1e-5)  # LBP histogram
    assert f[-32:].sum() == pytest.approx(1, abs=1e-5)  # intensity histogram


@pytest.mark.skipif(not RESULTS.exists(), reason="baseline not run")
def test_results_compare_with_the_deployed_model_on_its_own_test_slices():
    r = json.loads(RESULTS.read_text())
    cal = json.loads((ROOT / "reports/metrics/slice_calibration.json").read_text())
    assert r["test_set"] == cal["test_set"]  # same 474 slices, 35 patients
    # The paired side really is the deployed model: same test accuracy as its calibration report.
    assert r["deployed_model"]["accuracy"]["value"] == pytest.approx(cal["test_metrics"]["accuracy"]["value"], abs=1e-3)
    for name, b in r["baselines"].items():
        for k, m in b["test"].items():
            assert m["ci_low"] <= m["value"] <= m["ci_high"], (name, k)
            diff = b["minus_deployed"][k]["value"]
            assert diff == pytest.approx(m["value"] - r["deployed_model"][k]["value"], abs=1e-9), (name, k)
