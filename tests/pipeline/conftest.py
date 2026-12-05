"""Shared synthetic fixtures for the pipeline tests. No real data is used anywhere in tests/pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.pipeline.data.manifest import normalise  # noqa: E402
from src.pipeline.data.splits import make_splits  # noqa: E402


def synthetic_table(n_dev: int = 240, n_ext: int = 80, seed: int = 0, n_rad: int = 30) -> pd.DataFrame:
    """Labelled feature table with a known signal: IDH-mutant subjects are younger and have a lower
    enhancing fraction; among IDH-mutant, codeletion shifts one radiomics feature; survival depends on IDH."""
    rng = np.random.default_rng(seed)
    n = n_dev + n_ext
    idh_mut = rng.random(n) < 0.4
    age = np.where(idh_mut, rng.normal(40, 10, n), rng.normal(62, 10, n)).clip(18, 90)
    sex = rng.choice(["M", "F"], n)
    codel = np.where(idh_mut, rng.random(n) < 0.4, False)
    df = pd.DataFrame({
        "subject_id": [f"S{i:04d}" for i in range(n)],
        "dataset": ["UCSF-PDGM"] * n_dev + ["TCGA"] * n_ext,
        "site": ["UCSF"] * n_dev + list(rng.choice(["02", "06", "HT"], n_ext)),
        "t1": "x", "t1ce": "x", "t2": "x", "flair": "x",
        "age": age.round(1), "sex": sex,
        "idh": np.where(idh_mut, "mutant", "wildtype"),
        "codel_1p19q": np.where(idh_mut, np.where(codel, "codeleted", "non-codeleted"), "non-codeleted"),
    })
    df["vol__enhancing_fraction"] = np.where(idh_mut, rng.normal(0.1, 0.08, n), rng.normal(0.35, 0.1, n)).clip(0, 1)
    df["vol__total_cm3"] = rng.lognormal(4, 0.5, n)
    df["loc__offset_x_norm"] = rng.normal(0, 0.3, n)
    for j in range(n_rad):
        df[f"rad__t1ce_wt_feat{j:02d}"] = rng.normal(0, 1, n)
    df["rad__flair_wt_feat00"] = rng.normal(0, 1, n) + np.where(codel, 1.5, 0.0)
    hazard = np.where(idh_mut, 0.01, 0.06) * np.exp(0.02 * (age - 50))
    t_event = rng.exponential(1 / hazard)
    t_cens = rng.uniform(6, 80, n)
    df["os_months"] = np.minimum(t_event, t_cens).round(2)
    df["deceased"] = (t_event <= t_cens).astype(int)
    # Some labels are genuinely missing and must stay missing.
    df.loc[rng.choice(n, 10, replace=False), "idh"] = np.nan
    df = normalise(df)
    return make_splits(df, n_folds=3, calibration_fraction=0.25, seed=seed)


@pytest.fixture(scope="session")
def table() -> pd.DataFrame:
    return synthetic_table()


@pytest.fixture(scope="session")
def small_cfg() -> dict:
    return {
        "seed": 0,
        "models": {"logistic": {"C": 1.0}, "hgb": {"max_iter": 30, "max_depth": 2},
                   "max_features_selected": 10, "survival": {"penalizer": 0.1, "radiomics_pca_components": 2}},
        "uncertainty": {"alpha": 0.1, "ood_quantile": 0.99},
        "evaluation": {"n_bootstrap": 50, "ece_bins": 10, "survival_horizons_months": [12, 24],
                       "dca_thresholds": [0.1, 0.9, 0.2], "age_bands": [0, 40, 60, 200]},
        "segmentation": {"qc_threshold": 0.8},
        "features": {"backend": "numpy", "bin_width": 0.25, "min_region_voxels": 27},
    }


@pytest.fixture(scope="session")
def bundle(table, small_cfg) -> dict:
    from src.pipeline.workflow import fit_bundle

    return fit_bundle(table, small_cfg, n_survival_boot=3)
