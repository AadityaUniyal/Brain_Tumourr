"""Loading of the YAML settings in configs/pipeline/."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "pipeline"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file into a dict (empty dict for an empty file)."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_pipeline_config(path: str | Path | None = None) -> dict[str, Any]:
    """Return configs/pipeline/pipeline.yaml (or the file given)."""
    return load_yaml(path or CONFIG_DIR / "pipeline.yaml")


def load_layouts(path: str | Path | None = None) -> dict[str, Any]:
    """Return configs/pipeline/dataset_layouts.yaml (or the file given)."""
    return load_yaml(path or CONFIG_DIR / "dataset_layouts.yaml")
