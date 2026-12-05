"""Cross-dataset overlap audit.

Public glioma collections overlap: BraTS 2021 contains TCGA cases (and, very likely, UCSF cases).
A subject that is in the external test set must not be in any training set, including Stage A
segmentation training. This module links identities across datasets with mapping tables and
produces exclusion lists.

Identity model: a node is "<dataset>:<id>". Edges come from
  (a) mapping tables (e.g. BraTS2021 ID -> TCGA barcode, UCSF-PDGM metadata "BraTS21 ID" column), and
  (b) identical patient_id strings in different manifests (e.g. the same TCGA barcode).
Connected components (union-find) are physical patients.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def node(dataset: str, ident: str) -> str:
    return f"{dataset}:{str(ident).strip()}"


@dataclass
class OverlapReport:
    """Result of an overlap audit. `groups` maps a canonical ID to its member nodes (>1 dataset only)."""

    groups: dict[str, list[str]] = field(default_factory=dict)
    exclusions: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_dict(self) -> dict:
        return {
            "n_overlapping_groups": len(self.groups),
            "groups": self.groups,
            "n_excluded": int(len(self.exclusions)),
            "excluded": self.exclusions.to_dict(orient="records"),
        }


def audit_overlap(
    manifests: dict[str, pd.DataFrame],
    mappings: list[tuple[str, str, pd.DataFrame]],
    protected_datasets: tuple[str, ...] = ("TCGA",),
) -> OverlapReport:
    """Find subjects shared between datasets and list what to exclude.

    Args:
        manifests: dataset name -> manifest (uses subject_id and patient_id).
        mappings: (dataset_a, dataset_b, table) where table has two columns: IDs in a, IDs in b.
            TCGA IDs are truncated to the 12-character patient barcode.
        protected_datasets: evaluation datasets; any other-dataset subject linked to one of them is
            excluded from that other dataset (reason recorded).

    Returns:
        OverlapReport with all multi-dataset groups and an exclusions table
        (dataset, subject_id, linked_to, reason).
    """
    uf = _UnionFind()
    members: dict[str, tuple[str, str]] = {}  # node -> (dataset, subject_id)

    def ident(dataset: str, value: str) -> str:
        value = str(value).strip()
        return value[:12] if dataset == "TCGA" and value.startswith("TCGA-") else value

    for ds, df in manifests.items():
        for sid, pid in zip(df["subject_id"], df["patient_id"].fillna(df["subject_id"])):
            n_pid = node(ds, ident(ds, pid))
            n_sid = node(ds, sid)
            uf.union(n_sid, n_pid)
            members[n_sid] = (ds, sid)
            # Same patient string across datasets (e.g. a TCGA barcode) is the same person.
            uf.union(n_pid, node("PATIENT", ident(ds, pid)))
    for ds_a, ds_b, table in mappings:
        col_a, col_b = table.columns[:2]
        for a, b in zip(table[col_a], table[col_b]):
            if pd.isna(a) or pd.isna(b) or str(a).strip() == "" or str(b).strip() == "":
                continue
            uf.union(node(ds_a, ident(ds_a, a)), node(ds_b, ident(ds_b, b)))

    comps: dict[str, list[str]] = {}
    for n, (ds, sid) in members.items():
        comps.setdefault(uf.find(n), []).append(n)
    groups = {root: sorted(ns) for root, ns in comps.items() if len({members[n][0] for n in ns}) > 1}

    rows = []
    for ns in groups.values():
        datasets = {members[n][0] for n in ns}
        protected = sorted(datasets & set(protected_datasets))
        if not protected:
            continue
        linked = ", ".join(n for n in ns if members[n][0] in protected)
        for n in ns:
            ds, sid = members[n]
            if ds not in protected_datasets:
                rows.append({"dataset": ds, "subject_id": sid, "linked_to": linked,
                             "reason": f"same patient as protected evaluation subject(s) in {protected}"})
    exclusions = pd.DataFrame(rows, columns=["dataset", "subject_id", "linked_to", "reason"])
    return OverlapReport(groups=groups, exclusions=exclusions)


def apply_exclusions(manifest: pd.DataFrame, exclusions: pd.DataFrame) -> pd.DataFrame:
    """Mark excluded subjects with split = "excluded" (rows are kept for traceability)."""
    out = manifest.copy()
    if exclusions.empty:
        return out
    keys = set(zip(exclusions["dataset"], exclusions["subject_id"]))
    mask = [(d, s) in keys for d, s in zip(out["dataset"], out["subject_id"])]
    out.loc[mask, "split"] = "excluded"
    out.loc[mask, "cv_fold"] = -1
    return out
