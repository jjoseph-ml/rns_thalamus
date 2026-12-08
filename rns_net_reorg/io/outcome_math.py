"""Percent change and rank-only responder labels from stored fits and baselines.

Intentional deviation from CSV ResponderStatus: labels are a 30% tail split by rank.
"""
from __future__ import annotations

import math

HORIZONS = (6, 12, 18)
RESPONDER_FRACTION = 0.3
RESPONDER_LABEL = "Responders"
NON_RESPONDER_LABEL = "Non Responders"
RULE_SLOPE = "slope"
RULE_TAIL = "tail"
RESPONDER_RULES = (RULE_SLOPE, RULE_TAIL)
OVERRIDE_EXCLUDE = "Exclude"
RESPONDER_OVERRIDES = (RESPONDER_LABEL, NON_RESPONDER_LABEL, OVERRIDE_EXCLUDE)


def pct_change(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None or not (baseline > 0) or not math.isfinite(value):
        return None
    return (value - baseline) / baseline * 100


def assign_responder_labels(patients: list[dict]) -> None:
    """Rank-only 30% tails at each horizon. Intentional deviation from CSV ResponderStatus."""
    for month in HORIZONS:
        pct_key = f"pct_change_{month}mo"
        status_key = f"responder_{month}mo"
        ranked = sorted(
            (
                patient for patient in patients
                if patient.get(pct_key) is not None and math.isfinite(patient[pct_key])
            ),
            key=lambda patient: (patient[pct_key], patient["patient_id"]),
        )
        for patient in patients:
            patient[status_key] = None
        k = math.floor(RESPONDER_FRACTION * len(ranked))
        if k == 0:
            continue
        for patient in ranked[:k]:
            patient[status_key] = RESPONDER_LABEL
        for patient in ranked[-k:]:
            patient[status_key] = NON_RESPONDER_LABEL


def slope_from_fits(row: dict) -> float | None:
    """Fit slope from the stored 6 and 18 month values, which lie on the same line."""
    fit_6, fit_18 = row.get("fit_6mo"), row.get("fit_18mo")
    if fit_6 is None or fit_18 is None:
        return None
    return (fit_18 - fit_6) / 12


def slope_responder_label(slope: float | None, excluded: bool) -> str | None:
    """Responder by slope sign: negative = Responders, positive = Non Responders.

    Excluded, missing, and zero slopes are unlabeled. Intentional deviation from CSV ResponderStatus.
    """
    if excluded or slope is None or slope == 0:
        return None
    return RESPONDER_LABEL if slope < 0 else NON_RESPONDER_LABEL


def assign_slope_tail_labels(rows: list[dict]) -> None:
    """Bottom 30% of slopes = Responders, top 30% = Non Responders. Same label at every horizon."""
    ranked = sorted(
        (row for row in rows if slope_responder_label(slope_from_fits(row), bool(row.get("slope_exclusion"))) is not None),
        key=lambda row: (slope_from_fits(row), row["patient_id"]),
    )
    k = math.floor(RESPONDER_FRACTION * len(ranked))
    responders = {id(row) for row in ranked[:k]}
    non_responders = {id(row) for row in ranked[len(ranked) - k:]}
    for row in rows:
        label = RESPONDER_LABEL if id(row) in responders else NON_RESPONDER_LABEL if id(row) in non_responders else None
        for month in HORIZONS:
            row[f"responder_{month}mo"] = label


def apply_stored_fit_outcomes(rows: list[dict], rule: str = RULE_SLOPE) -> None:
    """Recompute percent change from stored fits and baselines, then responder labels by rule.

    A row's `responder_override` then replaces the rule label at every horizon; Exclude blanks it.
    Overrides are applied after ranking, so they never move the tail rule's 30% cut.
    """
    for row in rows:
        baseline = row.get("baseline")
        for month in HORIZONS:
            row[f"pct_change_{month}mo"] = pct_change(row.get(f"fit_{month}mo"), baseline)
    if rule == RULE_TAIL:
        assign_slope_tail_labels(rows)
    else:
        for row in rows:
            label = slope_responder_label(slope_from_fits(row), bool(row.get("slope_exclusion")))
            for month in HORIZONS:
                row[f"responder_{month}mo"] = label
    for row in rows:
        override = row.get("responder_override")
        if override is None:
            continue
        for month in HORIZONS:
            row[f"responder_{month}mo"] = None if override == OVERRIDE_EXCLUDE else override
