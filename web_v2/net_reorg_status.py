"""Artifact presence for Net Reorg Job Status badges.

Presence checks are filesystem-only. Missing folders or unreadable paths
are treated as missing so a caller can always render three badges.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rns_net_reorg.config import LL_DUR, PATIENTS_DIR
from rns_net_reorg.connectivity.aggregate import patient_plv_path
from rns_net_reorg.connectivity.plv import EPOCH_FULL, EPOCH_PRE_TRIGGER
from rns_net_reorg.modeling.glm_poisson import (
    daily_ntf_clinical_path,
    poisson_therapy_glm_path,
)
from rns_net_reorg.preproc.line_length import get_linelength_dir

_DAILY_PLV_MISSING = [
    "Pre-trigger",
    "Pre-trigger despiked",
    "Full",
    "Full despiked",
]
_GLM_MISSING = ["Daily_NTF_Clinical", "Poisson_Therapy_GLM"]


def pretrigger_ll_path(patient_id: str, ll_dur: float = LL_DUR) -> Path:
    """Canonical/explore Step 3d LL Pre_Trigger NPZ path."""
    return (
        get_linelength_dir(patient_id, ll_dur)
        / f"LL_FEAT.Pre_Trigger.{patient_id}.npz"
    )


def pretrigger_desai_path(patient_id: str) -> Path:
    """Step 3d Desai Pre_Trigger NPZ path."""
    return (
        PATIENTS_DIR
        / str(patient_id)
        / "rns_net_reorg"
        / "npspkdetect"
        / f"NPSPKDETECT_FEAT.Pre_Trigger.{patient_id}.npz"
    )


def daily_plv_presence(patient_id: str) -> dict:
    """Return existence flags for all four Step 5c patient PLV NPZ variants."""
    flags = {
        "pre_trigger": patient_plv_path(
            patient_id, EPOCH_PRE_TRIGGER, despiked=False
        ).is_file(),
        "pre_trigger_despiked": patient_plv_path(
            patient_id, EPOCH_PRE_TRIGGER, despiked=True
        ).is_file(),
        "full": patient_plv_path(patient_id, EPOCH_FULL, despiked=False).is_file(),
        "full_despiked": patient_plv_path(
            patient_id, EPOCH_FULL, despiked=True
        ).is_file(),
    }
    present_count = sum(1 for value in flags.values() if value)
    flags["present_count"] = present_count
    flags["any"] = present_count > 0
    flags["all"] = present_count == 4
    missing = []
    if not flags["pre_trigger"]:
        missing.append("Pre-trigger")
    if not flags["pre_trigger_despiked"]:
        missing.append("Pre-trigger despiked")
    if not flags["full"]:
        missing.append("Full")
    if not flags["full_despiked"]:
        missing.append("Full despiked")
    flags["missing_labels"] = missing
    return flags


def poisson_glm_presence(patient_id: str) -> dict:
    """Return existence flags for Step 7 daily + Poisson GLM pickles."""
    daily_exists = daily_ntf_clinical_path(patient_id).is_file()
    glm_exists = poisson_therapy_glm_path(patient_id).is_file()
    missing = []
    if not daily_exists:
        missing.append("Daily_NTF_Clinical")
    if not glm_exists:
        missing.append("Poisson_Therapy_GLM")
    if daily_exists and glm_exists:
        state = "complete"
    elif daily_exists or glm_exists:
        state = "partial"
    else:
        state = "missing"
    return {
        "daily": daily_exists,
        "glm": glm_exists,
        "state": state,
        "missing_labels": missing,
    }


def job_status_badges(patient_id: str) -> list[dict[str, Any]]:
    """Return Pre-trigger, Daily PLV, and Poisson GLM pills for one patient."""
    pid = str(patient_id)
    return [
        _pretrigger_badge(pid),
        _daily_plv_badge(pid),
        _poisson_glm_badge(pid),
    ]


def _pretrigger_badge(patient_id: str) -> dict[str, Any]:
    ll_exists = False
    desai_exists = False
    try:
        ll_exists = pretrigger_ll_path(patient_id).is_file()
        desai_exists = pretrigger_desai_path(patient_id).is_file()
    except Exception:
        pass
    if ll_exists and desai_exists:
        title = "LL + Desai present"
    elif ll_exists:
        title = "LL only"
    elif desai_exists:
        title = "Desai only"
    else:
        title = "Run Step 3d aggregation"
    return {
        "id": "pretrigger",
        "label": "Pre-trigger features",
        "state": "complete" if (ll_exists or desai_exists) else "missing",
        "title": title,
        "href": f"/net-reorg-explorer?patient_id={patient_id}",
    }


def _daily_plv_badge(patient_id: str) -> dict[str, Any]:
    try:
        daily = daily_plv_presence(patient_id)
    except Exception:
        daily = {
            "present_count": 0,
            "all": False,
            "missing_labels": list(_DAILY_PLV_MISSING),
        }
    count = int(daily.get("present_count") or 0)
    if daily.get("all") or count == 4:
        state = "complete"
        title = "All Pre-trigger/Full raw and despiked patient PLV NPZs present"
    elif count > 0:
        state = "partial"
        title = "Missing: " + ", ".join(daily.get("missing_labels") or [])
    else:
        state = "missing"
        title = (
            "Run Step 5c (scripts/009_aggregate_plv.py) for "
            "Pre-trigger/Full raw and despiked PLV NPZs"
        )
    return {
        "id": "daily_plv",
        "label": "Daily PLV",
        "state": state,
        "title": title,
        "href": f"/net-reorg/daily-plv?patient_id={patient_id}",
    }


def _poisson_glm_badge(patient_id: str) -> dict[str, Any]:
    try:
        glm = poisson_glm_presence(patient_id)
    except Exception:
        glm = {"state": "missing", "missing_labels": list(_GLM_MISSING)}
    state = glm.get("state") or "missing"
    if state == "complete":
        title = "Step 7 Daily_NTF_Clinical and Poisson_Therapy_GLM pickles present"
    elif state == "partial":
        title = "Missing: " + ", ".join(glm.get("missing_labels") or [])
    else:
        state = "missing"
        title = "Run Step 7 (scripts/012_fit_poisson_glm.py)"
    return {
        "id": "poisson_glm",
        "label": "Poisson GLM",
        "state": state,
        "title": title,
        "href": f"/net-reorg/poisson-glm?patient_id={patient_id}",
    }
