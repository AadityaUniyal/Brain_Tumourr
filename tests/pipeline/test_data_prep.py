"""Preprocessing shapes/normalisation and manifest building from a synthetic BraTS-style layout."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.pipeline.config import load_layouts
from src.pipeline.data.loaders import build_manifest, build_ucsf_pdgm
from src.pipeline.data.manifest import read_manifest, write_manifest
from src.pipeline.data.preprocess import load_case, preprocess_arrays, preprocess_subject, save_case
from src.pipeline.data.synthetic import make_subject, write_brats_like_subject


def test_preprocess_resamples_crops_and_zscores():
    images, seg = make_subject((40, 40, 20), radius=5)
    # Pretend the voxels are 1 x 1 x 2 mm: resampling to 1 mm doubles the last axis.
    case = preprocess_arrays("s1", images, np.diag([1, 1, 2, 1.0]), (1.0, 1.0, 2.0), seg, margin=2)
    brain = case.brain_mask.astype(bool)
    assert case.image.shape[0] == 4 and case.image.shape[1:] == case.seg.shape == brain.shape
    assert case.image.shape[3] > 20  # z was upsampled
    full_extent = np.argwhere(np.any(images > 0, 0))
    assert case.image.shape[1] <= np.ptp(full_extent[:, 0]) + 1 + 2 * 2  # cropped to brain bbox + margin
    for c in range(4):
        vals = case.image[c][brain]
        assert abs(vals.mean()) < 1e-3 and abs(vals.std() - 1) < 1e-3
        assert np.all(case.image[c][~brain] == 0)
    assert set(np.unique(case.seg)) <= {0, 1, 2, 3}
    assert case.affine[2, 2] == 1.0  # voxel size after resampling


def test_save_and_load_round_trip(tmp_path):
    images, seg = make_subject((24, 24, 24), radius=4)
    case = preprocess_arrays("s2", images, np.eye(4), (1.0, 1.0, 1.0), seg)
    loaded = load_case(save_case(case, tmp_path, write_nifti=True))
    assert loaded.subject_id == "s2" and np.allclose(loaded.image, case.image) and (loaded.seg == case.seg).all()
    assert (tmp_path / "s2" / "flair.nii.gz").exists()


def test_build_brats_manifest_and_preprocess_from_nifti(tmp_path):
    root = tmp_path / "brats"
    for i in range(3):
        write_brats_like_subject(root, f"BraTS2021_0000{i}", seed=i)
    layouts = load_layouts()
    df = build_manifest("brats2021", root, layouts)
    assert len(df) == 3 and df["seg"].notna().all() and (df["dataset"] == "BraTS2021").all()
    assert df["idh"].isna().all()  # no molecular labels for BraTS: missing, not wildtype
    path = write_manifest(df, tmp_path / "m.csv")
    df2 = read_manifest(path)
    case = preprocess_subject(df2.iloc[0], layouts["brats2021"]["seg_label_map"])
    assert 3 in np.unique(case.seg)  # BraTS label 4 mapped to 3


def test_ucsf_metadata_join_normalises_ids_and_keeps_missing(tmp_path):
    root = tmp_path / "ucsf"
    layout = load_layouts()["ucsf_pdgm"]
    sfx = {"t1": "T1", "t1ce": "T1c", "t2": "T2", "flair": "FLAIR", "seg": "tumor_segmentation"}
    for sid in ("UCSF-PDGM-0004", "UCSF-PDGM-0005"):
        folder = write_brats_like_subject(root, sid, suffixes=sfx)
        folder.rename(root / f"{sid}_nifti")
    cols = layout["columns"]
    pd.DataFrame({cols["subject_id"]: ["UCSF-PDGM-004", "UCSF-PDGM-005"], cols["age"]: [45, 70],
                  cols["sex"]: ["F", "M"], cols["idh"]: ["mutated", ""], cols["codel_1p19q"]: ["co-deleted", ""],
                  cols["mgmt"]: ["positive", "negative"], cols["os"]: [3044, 300], cols["deceased"]: [0, 1],
                  "WHO CNS Grade": [2, 4]}).to_csv(root / layout["metadata_csv"], index=False)
    df = build_ucsf_pdgm(root, layout, load_layouts()["label_vocab"]).set_index("subject_id")
    assert df.loc["UCSF-PDGM-0004", "idh"] == "mutant" and df.loc["UCSF-PDGM-0004", "codel_1p19q"] == "codeleted"
    assert pd.isna(df.loc["UCSF-PDGM-0005", "idh"])  # blank stays missing
    assert abs(df.loc["UCSF-PDGM-0004", "os_months"] - 100.0) < 0.1  # days -> months
    assert "WHO CNS Grade" not in df.columns and "grade" not in " ".join(df.columns).lower()
