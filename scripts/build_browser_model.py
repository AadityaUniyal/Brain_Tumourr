"""Build the files the in-browser engine needs from the serving bundle (models/serving, made by export_serving_bundle.py).

  <out>/slice_int8.onnx     the slice network, dynamic int8 (about a quarter of the fp32 size)
  <out>/slice_bundle.json   calibration and the layout of the binary file
  <out>/slice_bundle.bin    float32: Grad-CAM head (w1, b1, ln_g, ln_b, w2) and OOD statistics (means, precision)

The int8 network is a committed artifact, models/browser/slice_int8.onnx, not rebuilt here: re-exporting and
re-quantising with other library versions rounds some weights differently, and then the published parity figures
(reports/metrics/on_device_int8.json, from scripts/quantize_for_browser.py) would describe a file nobody downloads.
This script refuses a file whose SHA-256 is not the measured one. To change the browser model, run
quantize_for_browser.py, which quantises, measures and records the new hash together.

Needs numpy, onnx and onnxruntime only, so the image build runs it right after exporting the serving bundle.

--fixtures also writes raw fp32 network outputs for two test slices, with the Python service's own result and a copy
of the calibration bundle, to web/src/engine/__fixtures__ so the TypeScript post-processing is tested against the
server (needs the full stack).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "web" / "src" / "engine" / "__fixtures__"
MEASURED_MODEL = ROOT / "models" / "browser" / "slice_int8.onnx"
PARITY_REPORT = ROOT / "reports" / "metrics" / "on_device_int8.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measured_sha256() -> str:
    """Hash of the int8 file the parity report was measured on."""
    return json.loads(PARITY_REPORT.read_text(encoding="utf-8"))["model_sha256"]["int8"]


def quantise(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8, per_channel=False)


def write_bundle(serving: Path, out: Path, model: Path) -> dict:
    manifest = json.loads((serving / "slice_manifest.json").read_text(encoding="utf-8"))
    cal = manifest["calibration"]
    names = list(manifest["class_names"])
    head = dict(np.load(serving / "slice_head.npz"))
    ood = dict(np.load(serving / "slice_ood.npz"))
    per_class = cal["conformal"].get("q_hat_per_class")
    q_hat = [float(per_class[c]) for c in names] if per_class else [float(cal["conformal"]["q_hat"])] * len(names)

    arrays = [("w1", head["w1"]), ("b1", head["b1"]), ("ln_g", head["ln_g"]), ("ln_b", head["ln_b"]), ("w2", head["w2"]),
              ("ood_means", ood["means"]), ("ood_precision", ood["precision"])]
    layout, blobs, offset = {}, [], 0
    for name, arr in arrays:
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
        layout[name] = {"offset": offset, "shape": list(a.shape)}
        blobs.append(a.tobytes())
        offset += a.size
    blob = b"".join(blobs)
    out.mkdir(parents=True, exist_ok=True)
    (out / "slice_bundle.bin").write_bytes(blob)

    bundle = {
        "model_id": manifest["model_id"],
        "model_file": model.name,
        "model_sha256": sha256(model),
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "calibration_version": cal.get("version"),
        "class_names": names,
        "input_size": list(manifest["input_size"]),
        "temperature": float(cal["temperature"]),
        "q_hat_per_class": q_hat,
        "coverage_target": 1.0 - float(cal["conformal"]["alpha"]),
        "ood_threshold": float(cal["ood"]["mahalanobis_threshold"]),
        "confidence_threshold": float(cal["selective"]["confidence_threshold"]),
        "ln_eps": float(np.asarray(head["ln_eps"])),
        "imagenet_mean": [0.485, 0.456, 0.406],
        "imagenet_std": [0.229, 0.224, 0.225],
        "model_bytes": model.stat().st_size,
        "bin_file": "slice_bundle.bin",
        "bin_bytes": len(blob),
        "bin_sha256": hashlib.sha256(blob).hexdigest(),
        "layout": layout,
    }
    (out / "slice_bundle.json").write_text(json.dumps(bundle, indent=1), encoding="utf-8")
    return bundle


def write_fixtures() -> list:
    """Raw fp32 outputs and the server's result for one answered slice with a lesion and one abstention."""
    import cv2

    sys.path.insert(0, str(ROOT))
    from src.serving.slice_service import SliceService, to_model_input

    svc = SliceService()
    recs = json.loads((ROOT / "reports/explorer/test_explorer.json").read_text(encoding="utf-8"))["records"]
    answered = next(r for r in recs if r["accepted"] and r["dice"] > 0.8)
    abstained = next(r for r in recs if not r["accepted"])
    with np.load(ROOT / "reports/explorer/test_explorer.npz") as z:
        images = z["images"]
    FIX.mkdir(parents=True, exist_ok=True)
    index = []
    for rec in (answered, abstained):
        img01 = images[rec["id"]].astype(np.float32) / 255.0
        outs = svc.session.run(None, {"mri_tensor": to_model_input(img01, svc.preprocessing_version)})
        server = svc.analyze_model_grid(img01, tuple(rec["native_size"]))
        server.pop("images")
        name = f"slice_{rec['id']}"
        (FIX / f"{name}.bin").write_bytes(np.concatenate([a.astype(np.float32).ravel() for a in outs]).tobytes())
        (FIX / f"{name}.png").write_bytes(cv2.imencode(".png", images[rec["id"]])[1].tobytes())
        index.append({"name": name, "id": rec["id"], "native_size": rec["native_size"], "server": server})
    (FIX / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")

    # cv2.resize(INTER_AREA) on a deterministic pattern the test regenerates: shrink, enlarge, and mixed.
    cases = []
    for w, h in ((512, 512), (320, 300), (200, 180), (300, 200)):
        y, x = np.mgrid[0:h, 0:w].astype(np.float64)
        src = (((x * 7 + y * 13) % 97) / 97 + 0.3 * np.sin(x * 0.05) * np.cos(y * 0.07)).astype(np.float32)
        cases.append(cv2.resize(src, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float16))
    (FIX / "resize_area.bin").write_bytes(np.concatenate([c.ravel() for c in cases]).tobytes())
    return [i["name"] for i in index]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serving", default=str(ROOT / "models" / "serving"))
    ap.add_argument("--out", default=str(ROOT / "web" / "public" / "model"))
    ap.add_argument("--int8", default=str(MEASURED_MODEL), help="the measured int8 network to ship")
    ap.add_argument("--fixtures", action="store_true")
    args = ap.parse_args()
    serving, out, src = Path(args.serving), Path(args.out), Path(args.int8)
    if not src.exists():
        print(f"{src} is missing; run scripts/quantize_for_browser.py to make and measure it", file=sys.stderr)
        return 1
    if sha256(src) != measured_sha256():
        print(f"{src} (sha256 {sha256(src)[:12]}) is not the file {PARITY_REPORT.name} was measured on "
              f"({measured_sha256()[:12]}); measure it first: python scripts/quantize_for_browser.py --int8 {src}",
              file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    model = out / "slice_int8.onnx"
    model.write_bytes(src.read_bytes())
    bundle = write_bundle(serving, out, model)
    # Served pre-compressed (api/app.py picks the .gz when the browser accepts gzip): compressing 24 MB per request
    # on a half-vCPU container would be slow.
    for f in (model, out / "slice_bundle.bin"):
        Path(str(f) + ".gz").write_bytes(gzip.compress(f.read_bytes(), compresslevel=9, mtime=0))
    print(f"browser model {model.stat().st_size / 1e6:.1f} MB, sha256 {bundle['model_sha256'][:12]}")
    if args.fixtures:
        print("fixtures", write_fixtures())
        # The calibration bundle the fixtures were produced with (1.6 MB), so CI can run the parity tests without
        # the model files, which are built only inside the image.
        for name in ("slice_bundle.json", "slice_bundle.bin"):
            (FIX / name).write_bytes((out / name).read_bytes())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
