"""
Milestone 2 Verification Tests:
End-to-End ML Pipeline, Multi-Format Preprocessing, Radiogenomics,
Temperature Scaling, Grad-CAM Safety, and Report Escaping/Provenance.
"""
import gzip
import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import scipy.io
import torch
import h5py
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from scripts.train_multimodal_survival import MultimodalRadiogenomicsNet
from src.data.preprocessor import MedicalImagePreprocessor
from src.inference.predictor import ClinicalPredictor
from src.inference.radiogenomics_predictor import (
    RADIOMIC_FEATURE_KEYS,
    RadiogenomicsPredictor,
)
from src.inference.selective_classifier import SelectiveClassifier
from src.reporting.tumor_board_report import (
    DEFAULT_MODEL_SHA256,
    TumorBoardReportGenerator,
)


def _make_dicom_bytes(pixel_array: np.ndarray, slope: float = 1.0, intercept: float = 0.0, rgb: bool = False) -> bytes:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("test.dcm", {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.PatientID = "PT-DICOM-TEST"
    ds.RescaleSlope = slope
    ds.RescaleIntercept = intercept

    if pixel_array.ndim == 2:
        ds.Rows, ds.Columns = pixel_array.shape
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
    elif rgb and pixel_array.ndim == 3 and pixel_array.shape[2] == 3:
        ds.Rows, ds.Columns = pixel_array.shape[:2]
        ds.SamplesPerPixel = 3
        ds.PhotometricInterpretation = "RGB"
        ds.PlanarConfiguration = 0
    elif pixel_array.ndim == 3:
        ds.NumberOfFrames = pixel_array.shape[0]
        ds.Rows, ds.Columns = pixel_array.shape[1], pixel_array.shape[2]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
    else:
        raise ValueError(f"Unsupported test DICOM shape: {pixel_array.shape}")

    arr = pixel_array.astype(np.uint16)
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = arr.tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def _make_nifti_bytes(volume: np.ndarray, compressed: bool = True) -> bytes:
    """Constructs a standards-compliant NIfTI-1 (.nii or .nii.gz) byte buffer."""
    arr = np.asarray(volume, dtype=np.float32)
    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    dims = [arr.ndim] + list(arr.shape) + [1] * (7 - arr.ndim)
    struct.pack_into("<8h", hdr, 40, *dims)
    struct.pack_into("<2h", hdr, 70, 16, 32)  # datatype=16 (float32), bitpix=32
    struct.pack_into("<f", hdr, 108, 352.0)   # vox_offset
    struct.pack_into("<2f", hdr, 112, 1.0, 0.0)  # scl_slope, scl_inter
    hdr[344:348] = b"n+1\x00"
    raw = bytes(hdr) + arr.tobytes(order="F")
    return gzip.compress(raw) if compressed else raw


def _make_synthetic_tumor_slice(h: int = 96, w: int = 112, base: float = 120.0, peak: float = 950.0) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    cy, cx = h // 2, w // 2
    brain = ((yy - cy) ** 2 / (h * 0.42) ** 2 + (xx - cx) ** 2 / (w * 0.42) ** 2) <= 1.0
    tumor = ((yy - (cy - 6)) ** 2 + (xx - (cx + 8)) ** 2) <= 14 ** 2
    img = np.zeros((h, w), dtype=np.float32)
    img[brain] = base + 30.0 * np.sin(yy[brain] * 0.2)
    img[tumor] = peak + 80.0 * np.cos(xx[tumor] * 0.3)
    return img


# ---------------------------------------------------------------------------
# 1. SelectiveClassifier & Calibration / Model Defaults
# ---------------------------------------------------------------------------

def test_selective_classifier_energy_direction_and_defaults():
    sc = SelectiveClassifier()
    assert sc.energy_threshold == -1.60

    # In-distribution scan (low free energy -8.5 <= -1.60) should be approved
    res_in = sc.evaluate_decision(
        predicted_class="Glioma",
        class_probabilities={"Glioma": 0.94, "Meningioma": 0.04, "Pituitary": 0.02},
        conformal_set=["Glioma"],
        energy_score=-8.5,
        is_ood=False,
        tumor_volume_cm3=6.2,
    )
    assert res_in["g_selection"] == 1
    assert res_in["action"] == "AUTOMATED_DIAGNOSIS"
    assert res_in["is_selective_approved"] is True
    assert res_in["abstention_reasons"] == []

    # High-energy OOD scan (-0.5 > -1.60) must be rejected even if is_ood=False
    res_ood = sc.evaluate_decision(
        predicted_class="Glioma",
        class_probabilities={"Glioma": 0.94, "Meningioma": 0.04, "Pituitary": 0.02},
        conformal_set=["Glioma"],
        energy_score=-0.5,
        is_ood=False,
        tumor_volume_cm3=6.2,
    )
    assert res_ood["g_selection"] == 0
    assert res_ood["action"] == "NEUROPATHOLOGIST_TRIAGE"
    assert res_ood["is_selective_approved"] is False
    assert any("Energy score" in r for r in res_ood["abstention_reasons"])

    # Constructor override must be respected
    sc_strict = SelectiveClassifier(energy_threshold=-5.0)
    assert sc_strict.evaluate_decision(
        "Glioma", {"Glioma": 0.95, "Meningioma": 0.03, "Pituitary": 0.02}, ["Glioma"], -4.0, False
    )["g_selection"] == 0
    assert sc_strict.evaluate_decision(
        "Glioma", {"Glioma": 0.95, "Meningioma": 0.03, "Pituitary": 0.02}, ["Glioma"], -6.0, False
    )["g_selection"] == 1


def test_multimodal_net_default_dim_and_calibration_script_energy():
    net = MultimodalRadiogenomicsNet()
    x_rad = torch.randn(2, 48)
    x_clin = torch.randn(2, 3)
    idh, co, haz = net(x_rad, x_clin)
    assert idh.shape == (2,)
    assert co.shape == (2,)
    assert haz.shape == (2,)

    cal_src = Path("scripts/calibrate_risk_coverage.py").read_text(encoding="utf-8")
    assert "test_energies <= -1.60" in cal_src
    assert "test_energies >= -6.5" not in cal_src


# ---------------------------------------------------------------------------
# 2. MedicalImagePreprocessor Multi-Format & Corrupt-Byte Handling
# ---------------------------------------------------------------------------

def test_preprocessor_nifti_uncompressed_compressed_2d_3d_4d():
    prep = MedicalImagePreprocessor(target_size=(128, 128))

    # Uncompressed .nii 3D with blank midpoint -> picks nearest non-empty slice
    vol_3d = np.zeros((32, 32, 7), dtype=np.float32)
    vol_3d[8:24, 8:24, 2] = 420.0
    nii_bytes = _make_nifti_bytes(vol_3d, compressed=False)
    assert nii_bytes[:2] != b"\x1f\x8b"
    sl = prep.load_nifti(nii_bytes)
    assert sl.shape == (32, 32)
    assert float(sl.max()) == pytest.approx(420.0, abs=1e-3)

    # Compressed .nii.gz 4D (H, W, D, T)
    vol_4d = np.zeros((28, 30, 5, 2), dtype=np.float32)
    vol_4d[5:20, 5:22, 2, 0] = 880.0
    niigz_bytes = _make_nifti_bytes(vol_4d, compressed=True)
    assert niigz_bytes[:2] == b"\x1f\x8b"
    sl4 = prep.load_nifti(niigz_bytes)
    assert sl4.shape == (28, 30)
    assert float(sl4.max()) == pytest.approx(880.0, abs=1e-3)

    # 2D NIfTI
    vol_2d = np.full((24, 26), 10.0, dtype=np.float32)
    vol_2d[4:12, 4:12] = 250.0
    nii2_bytes = _make_nifti_bytes(vol_2d, compressed=False)
    sl2 = prep.load_nifti(nii2_bytes)
    assert sl2.shape == (24, 26)
    out2 = prep.preprocess(nii2_bytes, filename="slice.nii")
    assert out2.shape == (128, 128)


def test_preprocessor_nifti_magic_byte_suffix_with_nib(monkeypatch):
    import types
    import src.data.preprocessor as prep_mod

    seen_paths = []
    vol = np.ones((16, 16, 3), dtype=np.float32) * 5.0

    class FakeNii:
        def get_fdata(self):
            return vol

    def fake_load(path):
        seen_paths.append(str(path))
        return FakeNii()

    monkeypatch.setattr(prep_mod, "nib", types.SimpleNamespace(load=fake_load))
    prep = prep_mod.MedicalImagePreprocessor(target_size=(128, 128))
    prep.load_nifti(_make_nifti_bytes(vol, compressed=False))
    prep.load_nifti(_make_nifti_bytes(vol, compressed=True))
    assert seen_paths[0].endswith(".nii")
    assert seen_paths[1].endswith(".nii.gz")


def test_preprocessor_dicom_2d_multiframe_and_rgb():
    prep = MedicalImagePreprocessor(target_size=(128, 128))

    # Multi-frame (5, 48, 56) with RescaleSlope/Intercept
    stack = np.zeros((5, 48, 56), dtype=np.uint16)
    stack[2, 10:30, 12:36] = 500
    dcm_mf = _make_dicom_bytes(stack, slope=2.0, intercept=10.0)
    raw_mf = prep.load_dicom(dcm_mf)
    assert raw_mf.shape == (48, 56)
    assert float(raw_mf.max()) == pytest.approx(1010.0)
    assert prep.preprocess(dcm_mf, filename="stack.dcm").shape == (128, 128)

    # RGB (40, 50, 3) DICOM
    rgb_arr = np.zeros((40, 50, 3), dtype=np.uint16)
    rgb_arr[10:25, 15:35, :] = 200
    dcm_rgb = _make_dicom_bytes(rgb_arr, rgb=True)
    raw_rgb = prep.load_dicom(dcm_rgb)
    assert raw_rgb.shape == (40, 50)
    assert prep.preprocess(dcm_rgb, filename="rgb.dcm").shape == (128, 128)


def test_preprocessor_mat_hdf5_1d_pid_and_legacy_mat(tmp_path):
    prep = MedicalImagePreprocessor(target_size=(128, 128))

    # HDF5 v7.3 .mat with 1D PID dataset
    h5_path = tmp_path / "v73.mat"
    with h5py.File(h5_path, "w") as f:
        g = f.create_group("cjdata")
        g.create_dataset("image", data=_make_synthetic_tumor_slice(64, 64))
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[20:44, 20:44] = 1
        g.create_dataset("tumorMask", data=mask)
        g.create_dataset("label", data=np.array([[2]]))
        g.create_dataset("PID", data=np.array([ord(c) for c in "PT991"]))

    img, msk, lbl, pid = prep.load_mat(h5_path.read_bytes())
    assert img.shape == (64, 64)
    assert msk.shape == (64, 64)
    assert lbl == 2
    assert pid == "PT991"

    # Legacy MATLAB v5 .mat
    leg_path = tmp_path / "legacy.mat"
    cj_struct = np.array(
        [(_make_synthetic_tumor_slice(64, 64), mask, np.array([[1]]), np.array(["PT-LEG"]))],
        dtype=[("image", "O"), ("tumorMask", "O"), ("label", "O"), ("PID", "O")],
    )
    scipy.io.savemat(str(leg_path), {"cjdata": cj_struct})
    img_l, _, lbl_l, pid_l = prep.load_mat(leg_path.read_bytes())
    assert img_l.shape == (64, 64)
    assert lbl_l == 1
    assert "PT-LEG" in pid_l


@pytest.mark.parametrize(
    "fname",
    ["bad.png", "bad.dcm", "bad.nii", "bad.nii.gz", "bad.mat"],
)
def test_preprocessor_corrupt_bytes_raise_value_error(fname):
    prep = MedicalImagePreprocessor(target_size=(128, 128))
    with pytest.raises(ValueError):
        prep.preprocess(b"not-a-valid-medical-image-payload", filename=fname)
    with pytest.raises(ValueError):
        prep.preprocess(b"", filename=fname)


# ---------------------------------------------------------------------------
# 3. RadiogenomicsPredictor: Native Scale, Otsu Fallback, 48-dim Order, Autograd
# ---------------------------------------------------------------------------

def test_radiogenomics_native_resolution_intensity_and_multi_format():
    rad_pred = RadiogenomicsPredictor()
    synthetic = _make_synthetic_tumor_slice(h=96, w=112, base=180.0, peak=1200.0)

    # DICOM at native (96, 112) and native rescaled intensity (~1200)
    dcm_bytes = _make_dicom_bytes(synthetic.astype(np.uint16))
    img_dcm, mask_dcm, feats_dcm = rad_pred.extract_features_from_source(dcm_bytes, "native.dcm")
    assert img_dcm.shape == (96, 112)
    assert mask_dcm.shape == (96, 112)
    assert feats_dcm["intensity_mean"] > 100.0  # native scale preserved, NOT [0, 1]

    # NIfTI 3D volume (24 slices -> capped <= 16 slices, real cross-slice std)
    vol = np.stack([synthetic * (0.8 + 0.02 * i) for i in range(24)], axis=-1)
    nii_bytes = _make_nifti_bytes(vol, compressed=True)
    _, _, _, slice_feats = rad_pred._extract_features_and_slices(nii_bytes, "vol.nii.gz")
    assert 1 < len(slice_feats) <= 16

    vec_48 = rad_pred._build_interleaved_rad_vector(slice_feats)
    assert vec_48.shape == (48,)
    # Verify exact interleaved [mean_0, std_0, mean_1, std_1, ...]
    vals_0 = [sf[RADIOMIC_FEATURE_KEYS[0]] for sf in slice_feats]
    assert vec_48[0] == pytest.approx(float(np.mean(vals_0)), rel=1e-4)
    assert vec_48[1] == pytest.approx(float(np.std(vals_0, ddof=1)), rel=1e-4)
    vals_10 = [sf[RADIOMIC_FEATURE_KEYS[10]] for sf in slice_feats]
    assert vec_48[20] == pytest.approx(float(np.mean(vals_10)), rel=1e-4)
    assert vec_48[21] == pytest.approx(float(np.std(vals_10, ddof=1)), rel=1e-4)

    # Full predict on NIfTI & DICOM
    res_nii = rad_pred.predict(nii_bytes, "vol.nii.gz", age=61.0, sex="FEMALE", is_gbm=True)
    assert res_nii["status"] == "success"
    assert len(res_nii["shap_attributions"]) == 7


def test_radiogenomics_empty_neural_mask_falls_back_to_otsu(monkeypatch):
    rad_pred = RadiogenomicsPredictor()
    synthetic = _make_synthetic_tumor_slice(h=96, w=96, base=100.0, peak=900.0)
    png_buf = io.BytesIO()
    Image.fromarray(np.clip(synthetic / 4.0, 0, 255).astype(np.uint8)).save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    class EmptyMaskPredictor:
        def predict(self, *args, **kwargs):
            return {"visualizations": {"seg_mask": np.full((128, 128), 0.1, dtype=np.float32)}}

    import src.inference.predictor as pred_mod
    monkeypatch.setattr(pred_mod, "get_shared_predictor", lambda: EmptyMaskPredictor())

    img, mask, feats = rad_pred.extract_features_from_source(png_bytes, "scan.png")
    assert img.shape == (96, 96)
    assert int(np.sum(mask > 0)) >= 10
    assert feats["shape_area"] >= 10.0


def test_radiogenomics_autograd_attributions_immune_to_no_grad():
    rad_pred = RadiogenomicsPredictor()
    synthetic = _make_synthetic_tumor_slice(h=96, w=96, base=120.0, peak=950.0)
    dcm_bytes = _make_dicom_bytes(synthetic.astype(np.uint16))

    with torch.no_grad():
        res_young = rad_pred.predict(dcm_bytes, "case.dcm", age=28.0, sex="FEMALE", is_gbm=False)
        res_old_gbm = rad_pred.predict(dcm_bytes, "case.dcm", age=74.0, sex="MALE", is_gbm=True)

    for res in (res_young, res_old_gbm):
        attrs = res["shap_attributions"]
        assert len(attrs) == 7
        for item in attrs:
            assert set(item.keys()) == {"feature_name", "shap_value", "effect"}
            assert item["effect"] in ("risk_increasing", "protective")
            assert np.isfinite(item["shap_value"])

    map_young = {a["feature_name"]: a["shap_value"] for a in res_young["shap_attributions"]}
    map_old = {a["feature_name"]: a["shap_value"] for a in res_old_gbm["shap_attributions"]}
    assert map_young["Patient Age"] != map_old["Patient Age"]
    assert map_young["Tumor Histological Grade"] != map_old["Tumor Histological Grade"]


# ---------------------------------------------------------------------------
# 4. ClinicalPredictor: Parity, Checkpoint Temperature Scaling, Grad-CAM Safety
# ---------------------------------------------------------------------------

def test_clinical_predictor_parity_temperature_and_gradcam_safety(tmp_path):
    predictor = ClinicalPredictor()
    expected = {
        "frontend/samples/glioma_sample.png": "Glioma",
        "frontend/samples/meningioma_sample.png": "Meningioma",
        "frontend/samples/pituitary_sample.png": "Pituitary",
    }
    for rel_path, expected_label in expected.items():
        res = predictor.predict(Path(rel_path).read_bytes(), filename=rel_path)
        assert res["diagnostic"]["predicted_tumor_type"] == expected_label
        assert res["diagnostic"]["confidence"] >= 0.90
        assert res["is_ood"] is False

    # Checkpoint with calibrated temperature=2.5 softens confidence vs T=1.0
    base_ckpt = torch.load("models/checkpoints/neurovision_dualhead_best.pt", map_location="cpu", weights_only=False)
    state_dict = base_ckpt["model_state_dict"] if isinstance(base_ckpt, dict) and "model_state_dict" in base_ckpt else base_ckpt
    temp_ckpt_path = tmp_path / "temp_ckpt.pt"
    torch.save({"model_state_dict": state_dict, "temperature": 2.5}, temp_ckpt_path)

    temp_predictor = ClinicalPredictor(checkpoint_path=str(temp_ckpt_path))
    assert temp_predictor.temperature == pytest.approx(2.5)
    sample_bytes = Path("frontend/samples/glioma_sample.png").read_bytes()
    res_t1 = predictor.predict(sample_bytes, filename="glioma_sample.png")
    res_t25 = temp_predictor.predict(sample_bytes, filename="glioma_sample.png")
    assert res_t25["diagnostic"]["confidence"] < res_t1["diagnostic"]["confidence"]

    # Grad-CAM safety with zero / non-finite gradients
    x = torch.randn(1, 3, 128, 128)
    orig_layer = predictor.grad_cam.target_layer

    def zero_grad_hook(module, grad_in, grad_out):
        return (torch.zeros_like(grad_out[0]),)

    h1 = orig_layer.register_full_backward_hook(zero_grad_hook)
    try:
        hm_zero, _ = predictor.grad_cam.generate_heatmap(x, target_class=0)
        assert np.all(np.isfinite(hm_zero))
        assert float(np.max(hm_zero)) == 0.0
    finally:
        h1.remove()

    def inf_grad_hook(module, grad_in, grad_out):
        bad = torch.full_like(grad_out[0], float("inf"))
        return (bad,)

    h2 = orig_layer.register_full_backward_hook(inf_grad_hook)
    try:
        hm_inf, _ = predictor.grad_cam.generate_heatmap(x, target_class=0)
        assert np.all(np.isfinite(hm_inf))
        assert float(hm_inf.min()) >= 0.0
        assert float(hm_inf.max()) <= 1.0
    finally:
        h2.remove()


# ---------------------------------------------------------------------------
# 5. TumorBoardReportGenerator: XML Escaping & Registry Provenance Hash
# ---------------------------------------------------------------------------

def test_tumor_board_report_xml_escaping_and_registry_hash(tmp_path):
    custom_reg = tmp_path / "model_registry.json"
    custom_hash = "abc123def4567890abc123def4567890abc123def4567890abc123def4567890"
    custom_reg.write_text(
        json.dumps(
            {
                "active_production_models": [
                    {"model_id": "test-model", "status": "Production-Active", "sha256": custom_hash}
                ]
            }
        ),
        encoding="utf-8",
    )

    gen = TumorBoardReportGenerator(registry_path=custom_reg)
    assert gen._get_provenance_sha256() == custom_hash

    gen_missing = TumorBoardReportGenerator(registry_path=tmp_path / "missing.json")
    assert gen_missing._get_provenance_sha256() == DEFAULT_MODEL_SHA256

    raw_mri = np.random.randint(0, 255, size=(128, 128), dtype=np.uint8)
    seg_mask = np.zeros((128, 128), dtype=np.uint8)
    seg_mask[30:70, 30:70] = 1
    gradcam = np.random.uniform(0, 1, size=(128, 128)).astype(np.float32)

    case_data = {
        "patient_id": "PT-<XML>&001",
        "manufacturer": "GE & Siemens <3.0T>",
        "adjuvant_regimen": "RT & TMZ (<60 Gy)",
        "attending_notes": "Margin > 5mm & < 12mm from CST; consider <awake> resection & TMZ.",
    }
    pdf_bytes = gen.generate_dossier_pdf(case_data, raw_mri, seg_mask, gradcam)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5000
