"""The browser model users download is the file the published parity figures were measured on."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.build_browser_model import MEASURED_MODEL, PARITY_REPORT, measured_sha256, sha256  # noqa: E402

SCRIPT = ROOT / "scripts" / "build_browser_model.py"
SERVING = ROOT / "models" / "serving" / "slice_manifest.json"


def test_committed_browser_model_is_the_measured_one():
    report = json.loads(PARITY_REPORT.read_text(encoding="utf-8"))
    assert sha256(MEASURED_MODEL) == measured_sha256() == report["model_sha256"]["int8"]
    assert round(MEASURED_MODEL.stat().st_size / 1e6, 1) == report["size_mb"]["int8"]


def test_build_refuses_an_unmeasured_int8_file(tmp_path):
    other = tmp_path / "slice_int8.onnx"
    other.write_bytes(MEASURED_MODEL.read_bytes()[:-1] + b"\0")  # one byte different
    r = subprocess.run([sys.executable, str(SCRIPT), "--int8", str(other), "--out", str(tmp_path / "out")],
                       capture_output=True, text=True)
    assert r.returncode == 1
    assert "is not the file on_device_int8.json was measured on" in r.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(not SERVING.exists(), reason="serving bundle not exported")
def test_build_ships_the_measured_file_unchanged(tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPT), "--out", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    bundle = json.loads((tmp_path / "slice_bundle.json").read_text(encoding="utf-8"))
    assert bundle["model_sha256"] == measured_sha256() == sha256(tmp_path / "slice_int8.onnx")
    assert (tmp_path / "slice_int8.onnx.gz").exists() and (tmp_path / "slice_bundle.bin.gz").exists()
