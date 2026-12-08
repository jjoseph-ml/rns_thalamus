"""Implant-relative recording coverage / gap payload for the EDA page."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import pandas as pd

from rns_net_reorg.io.catalog import load_catalog_unfiltered, to_central_datetime
from rns_net_reorg.io.npref import get_patient_implant_date, load_outcome_labels

KNOWN_TRIGGER_ORDER = (
    "Scheduled",
    "Long_Episode",
    "Real_Time",
    "Magnet",
    "Saturation",
)


def _runs_from_days(
    covered_days: Set[int], lo: int, hi: int
) -> Tuple[List[Dict[str, int]], List[Dict[str, int]]]:
    covered: List[Dict[str, int]] = []
    gaps: List[Dict[str, int]] = []
    if hi < lo:
        return covered, gaps
    kind = None
    start = lo
    for day in range(lo, hi + 1):
        is_covered = day in covered_days
        if kind is None:
            kind = is_covered
            start = day
        elif is_covered != kind:
            run = {"start": start, "end": day - 1}
            (covered if kind else gaps).append(run)
            kind = is_covered
            start = day
    if kind is not None:
        run = {"start": start, "end": hi}
        (covered if kind else gaps).append(run)
    return covered, gaps


def _ordered_triggers(found: Iterable[str]) -> List[str]:
    found_set = {str(name).strip() for name in found if str(name).strip()}
    ordered = [name for name in KNOWN_TRIGGER_ORDER if name in found_set]
    rest = sorted(found_set.difference(KNOWN_TRIGGER_ORDER))
    return ordered + rest


def _is_thalamic_row(row: pd.Series) -> bool:
    localization = str(row.get("Localization", "")).strip().lower()
    return "thalamic" in localization


def _clip_days(
    catalog: pd.DataFrame,
    implant: date,
    selected: Optional[Set[str]],
) -> Tuple[Set[int], int]:
    days: Set[int] = set()
    n_clips = 0
    if catalog is None or catalog.empty:
        return days, n_clips
    ts_col = "Raw UTC Timestamp" if "Raw UTC Timestamp" in catalog.columns else None
    if ts_col is None:
        return days, n_clips
    has_trigger = "ECoG trigger" in catalog.columns
    for _, row in catalog.iterrows():
        if selected is not None and has_trigger:
            trigger = str(row.get("ECoG trigger", "")).strip()
            if trigger not in selected:
                continue
        dt_central = to_central_datetime(row.get(ts_col))
        if dt_central is None:
            continue
        offset = (dt_central.date() - implant).days
        if offset < 0:
            continue
        days.add(offset)
        n_clips += 1
    return days, n_clips


def coverage_payload(
    catalogs: Mapping[str, pd.DataFrame],
    implants: Mapping[str, Optional[date]],
    labels: pd.DataFrame,
    trigger_types: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build implant-relative coverage/gap runs for thalamic patients."""
    if not isinstance(labels, pd.DataFrame) or "Patient ID" not in labels.columns:
        raise ValueError("NP_Reference is missing Patient ID")

    observed: Set[str] = set()
    for catalog in catalogs.values():
        if catalog is None or "ECoG trigger" not in catalog.columns:
            continue
        for value in catalog["ECoG trigger"].dropna():
            text = str(value).strip()
            if text and text.lower() != "nan":
                observed.add(text)
    trigger_list = _ordered_triggers(observed)

    requested = [str(name).strip() for name in (trigger_types or []) if str(name).strip()]
    selected: Optional[Set[str]] = set(requested) if requested else None

    patients: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    seen: Set[str] = set()

    for _, row in labels.iterrows():
        patient_value = row.get("Patient ID")
        if pd.isna(patient_value):
            continue
        pid = str(patient_value).strip()
        if not pid or pid in seen:
            continue
        if not _is_thalamic_row(row):
            continue
        seen.add(pid)
        if pid not in catalogs:
            skipped.append({"patient_id": pid, "reason": "no catalog"})
            continue
        implant = implants.get(pid)
        if implant is None:
            skipped.append({"patient_id": pid, "reason": "no implant date"})
            continue
        days, n_clips = _clip_days(catalogs[pid], implant, selected)
        if not days:
            skipped.append({"patient_id": pid, "reason": "no post-implant timestamps"})
            continue
        last_day = int(max(days))
        covered, gaps = _runs_from_days(days, 0, last_day)
        patients.append(
            {
                "patient_id": pid,
                "implant_date": implant.isoformat(),
                "last_day": last_day,
                "n_clips": int(n_clips),
                "n_covered_days": len(days),
                "n_gap_days": int(last_day + 1 - len(days)),
                "covered": covered,
                "gaps": gaps,
            }
        )

    patients.sort(key=lambda item: item["patient_id"])
    x_max = max((item["last_day"] for item in patients), default=0)
    return {
        "patients": patients,
        "x_max": x_max,
        "trigger_types": trigger_list,
        "skipped": skipped,
    }


def load_coverage_payload(
    trigger_types: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    labels = load_outcome_labels()
    catalogs: Dict[str, pd.DataFrame] = {}
    implants: Dict[str, Optional[date]] = {}
    if "Patient ID" not in labels.columns:
        raise ValueError("NP_Reference is missing Patient ID")
    for _, row in labels.iterrows():
        patient_value = row.get("Patient ID")
        if pd.isna(patient_value):
            continue
        pid = str(patient_value).strip()
        if not pid or not _is_thalamic_row(row):
            continue
        implants[pid] = get_patient_implant_date(pid)
        try:
            catalogs[pid] = load_catalog_unfiltered(pid)
        except FileNotFoundError:
            pass
    return coverage_payload(catalogs, implants, labels, trigger_types)
