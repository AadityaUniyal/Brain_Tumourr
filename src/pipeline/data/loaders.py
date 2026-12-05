"""Build manifests from the BraTS 2021, UCSF-PDGM and TCGA folder layouts.

All layout-specific strings (folder globs, file suffixes, metadata column names, units) live in
configs/pipeline/dataset_layouts.yaml. They were written from memory of the public releases and
MUST be checked against the real downloads (docs/PIPELINE.md lists them).

Labels are only ever taken from a table keyed by the *same* subject/patient ID as the images.
Subjects without a label row keep empty labels; they are never filled with a default class.
Grade/histology/cohort columns present in the source tables are deliberately not read.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .labels import curate_labels, normalise_value
from .manifest import SEQUENCES, normalise, validate_manifest


def _find_file(folder: Path, pattern: str, sid: str) -> str | float:
    """Resolve one file pattern inside a subject folder; NaN if absent, error if ambiguous."""
    pat = pattern.format(sid=sid)
    matches = sorted(folder.glob(pat))
    if len(matches) > 1:
        raise ValueError(f"pattern {pat!r} matched {len(matches)} files in {folder}")
    return str(matches[0]) if matches else np.nan


def _scan_subjects(root: Path, layout: dict[str, Any]) -> list[dict[str, Any]]:
    """List subject folders under root and resolve their image/seg paths."""
    rows = []
    id_re = re.compile(layout["subject_id_regex"]) if layout.get("subject_id_regex") else None
    for folder in sorted(p for p in root.glob(layout["subject_glob"]) if p.is_dir()):
        sid = folder.name
        if id_re:
            m = id_re.match(folder.name)
            if not m:
                continue
            sid = m.group(1)
        row: dict[str, Any] = {"subject_id": sid, "_folder_sid": folder.name}
        for key, pattern in layout["files"].items():
            # Patterns use {sid} = the canonical ID (prefix of every file name in all three layouts).
            row[key] = _find_file(folder, pattern, sid)
        rows.append(row)
    return rows


def _norm_id(value: object, regex: str | None) -> str:
    text = str(value).strip()
    if regex:
        m = re.match(regex, text)
        if m:
            return f"{m.group(1)}-{int(m.group(2))}"
    return text


def _labels_from_table(
    table: pd.DataFrame, cols: dict[str, str], vocab: dict[str, Any], os_unit: str
) -> pd.DataFrame:
    """Extract curated labels from a clinical table using the configured column names."""
    out = pd.DataFrame(index=table.index)
    out["age"] = pd.to_numeric(table[cols["age"]], errors="coerce") if cols.get("age") in table else np.nan
    for key in ("sex", "idh", "codel_1p19q", "mgmt"):
        src = cols.get(key)
        out[key] = table[src].map(lambda v, k=key: normalise_value(v, vocab[k])) if src in table else np.nan
    os_col = cols.get("os")
    if os_col in table:
        os_val = pd.to_numeric(table[os_col], errors="coerce")
        out["os_months"] = os_val / 30.4375 if os_unit == "days" else os_val
    else:
        out["os_months"] = np.nan
    status_col = cols.get("deceased") or cols.get("os_status")
    if status_col in table:
        out["deceased"] = pd.to_numeric(
            table[status_col].map(lambda v: normalise_value(v, vocab["deceased"])), errors="coerce"
        )
    else:
        out["deceased"] = np.nan
    return out


def _finish(rows: list[dict[str, Any]], dataset: str) -> pd.DataFrame:
    df = pd.DataFrame(rows).drop(columns=["_folder_sid"], errors="ignore")
    if df.empty:
        df = pd.DataFrame(columns=["subject_id", *SEQUENCES])
    df["dataset"] = dataset
    df = normalise(df)
    df, warnings = curate_labels(df)
    for w in warnings:
        print(f"[curation] {w}")
    validate_manifest(df)
    return df


def build_brats2021(root: str | Path, layout: dict[str, Any]) -> pd.DataFrame:
    """BraTS 2021 training data: images + expert segmentations, no molecular labels."""
    rows = _scan_subjects(Path(root), layout)
    for r in rows:
        r["site"] = layout.get("site", "unknown")
    return _finish(rows, layout["dataset_name"])


def build_ucsf_pdgm(root: str | Path, layout: dict[str, Any], vocab: dict[str, Any]) -> pd.DataFrame:
    """UCSF-PDGM: images + segmentations + metadata CSV joined on the normalised subject ID."""
    root = Path(root)
    rows = _scan_subjects(root, layout)
    meta_path = Path(layout["metadata_csv"])
    meta_path = meta_path if meta_path.is_absolute() else root / meta_path
    regex = layout.get("id_normalise_regex")
    labels = pd.DataFrame()
    if meta_path.exists():
        meta = pd.read_csv(meta_path)
        cols = layout["columns"]
        labels = _labels_from_table(meta, cols, vocab, layout.get("os_unit", "days"))
        labels["_key"] = meta[cols["subject_id"]].map(lambda v: _norm_id(v, regex))
        dup = labels["_key"][labels["_key"].duplicated()]
        if len(dup):
            raise ValueError(f"metadata has duplicate subject IDs: {dup.tolist()[:5]}")
        labels = labels.set_index("_key")
    else:
        print(f"[warn] UCSF-PDGM metadata not found at {meta_path}; labels left empty")
    for r in rows:
        r["site"] = layout.get("site", "UCSF")
        key = _norm_id(r["subject_id"], regex)
        if key in labels.index:
            r.update(labels.loc[key].to_dict())
    return _finish(rows, layout["dataset_name"])


def build_tcga(root: str | Path, layout: dict[str, Any], vocab: dict[str, Any]) -> pd.DataFrame:
    """TCGA (BraTS-TCGA segmentations) + cBioPortal clinical TSV joined on the TCGA patient barcode.

    The dataset name is always "TCGA" (no GBM/LGG qualifier) so the cohort label cannot leak.
    """
    root = Path(root)
    rows = _scan_subjects(root, layout)
    tsv = Path(layout["clinical_tsv"])
    tsv = tsv if tsv.is_absolute() else root / tsv
    labels = pd.DataFrame()
    if tsv.exists():
        clin = pd.read_csv(tsv, sep="\t", comment="#")
        cols = layout["columns"]
        labels = _labels_from_table(clin, cols, vocab, layout.get("os_unit", "months"))
        labels["_key"] = clin[cols["patient_id"]].astype(str).str.strip().str[:12]
        labels = labels.drop_duplicates("_key").set_index("_key")
    else:
        print(f"[warn] TCGA clinical table not found at {tsv}; labels left empty")
    site_re = re.compile(layout.get("site_from_id_regex", r"^TCGA-([A-Z0-9]{2})-"))
    for r in rows:
        m = site_re.match(r["subject_id"])
        r["site"] = m.group(1) if m else "unknown"
        r["patient_id"] = r["subject_id"][:12]
        if r["patient_id"] in labels.index:
            r.update(labels.loc[r["patient_id"]].to_dict())
    return _finish(rows, layout["dataset_name"])


def build_manifest(kind: str, root: str | Path, layouts: dict[str, Any]) -> pd.DataFrame:
    """Dispatch on kind in {"brats2021", "ucsf_pdgm", "tcga"}."""
    layout = layouts[kind]
    vocab = layouts["label_vocab"]
    if kind == "brats2021":
        return build_brats2021(root, layout)
    if kind == "ucsf_pdgm":
        return build_ucsf_pdgm(root, layout, vocab)
    if kind == "tcga":
        return build_tcga(root, layout, vocab)
    raise ValueError(f"unknown dataset kind {kind!r}")


def missing_file_report(df: pd.DataFrame) -> dict[str, int]:
    """Count missing paths per column (for the --dry-run printout)."""
    return {c: int(df[c].isna().sum()) for c in (*SEQUENCES, "seg")}
