"""Integrated WHO CNS5 diagnosis with abstention.

The pipeline answers only when every check passes:
1. segmentation QC passed (tumour found and TTA-flip agreement >= threshold),
2. input is not out of distribution (Mahalanobis check),
3. the IDH conformal set is a singleton, and, if IDH-mutant, the 1p/19q conformal set is a singleton.
Otherwise it abstains and lists the reasons.

Labels follow the WHO CNS5 adult-type diffuse glioma names used in docs/API_V2_CONTRACT.md. Note: an
"IDH-wildtype" call here is reported as glioblastoma, IDH-wildtype, as the contract specifies; WHO
CNS5 also requires histological or molecular GBM criteria that MRI cannot confirm.
"""
from __future__ import annotations

from typing import Any

GBM = "Glioblastoma, IDH-wildtype"
ASTRO = "Astrocytoma, IDH-mutant"
OLIGO = "Oligodendroglioma, IDH-mutant and 1p/19q-codeleted"
IDH_CLASSES = ("wildtype", "mutant")
CODEL_CLASSES = ("non-codeleted", "codeleted")


def integrated_diagnosis(
    p_idh: float,
    idh_set: list[str],
    p_codel: float | None,
    codel_set: list[str] | None,
    qc_passed: bool = True,
    is_ood: bool = False,
) -> dict[str, Any]:
    """Return the `predictions` block of case.json (idh_mutant, codeletion_1p19q, integrated_diagnosis)."""
    reasons: list[str] = []
    if not qc_passed:
        reasons.append("segmentation quality check failed")
    if is_ood:
        reasons.append("out of distribution")
    if len(idh_set) != 1:
        reasons.append(f"IDH conformal set has {len(idh_set)} classes")
    idh_call = idh_set[0] if len(idh_set) == 1 else None

    idh_block = {"probability": float(p_idh), "conformal_set": list(idh_set),
                 "abstained": len(idh_set) != 1 or not qc_passed or is_ood}
    if idh_call == "wildtype":
        codel_block: dict[str, Any] = {"probability": None, "conformal_set": None, "abstained": False,
                                       "not_applicable_reason": "IDH-wildtype"}
        label = GBM
    else:
        codel_block = {"probability": None if p_codel is None else float(p_codel),
                       "conformal_set": None if codel_set is None else list(codel_set), "abstained": False}
        label = None
        if idh_call == "mutant":
            if codel_set is None or p_codel is None:
                reasons.append("1p/19q model unavailable")
                codel_block["abstained"] = True
            elif len(codel_set) != 1:
                reasons.append(f"1p/19q conformal set has {len(codel_set)} classes")
                codel_block["abstained"] = True
            else:
                label = OLIGO if codel_set[0] == "codeleted" else ASTRO
        else:
            codel_block["abstained"] = True
            codel_block["not_applicable_reason"] = "IDH status undetermined"
        if not qc_passed or is_ood:
            codel_block["abstained"] = True
    abstained = bool(reasons) or label is None
    return {
        "idh_mutant": idh_block,
        "codeletion_1p19q": codel_block,
        "integrated_diagnosis": {"label": None if abstained else label, "abstained": abstained, "reasons": reasons},
    }
