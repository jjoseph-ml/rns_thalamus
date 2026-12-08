"""Seizure-outcome views for /eda: standalone-page calculations on live inputs.

Encounter rates follow rns_from_scratch/docs/sz_outcomes/build_baseline_fit.py.
Percent change matches web_v2/static/js/components/seizure_outcomes.js analyze/pctChange.
Responder labels are a rank-only 30% tail split (intentional deviation from the CSV).
Implant dates come from MySQL. Cohort and notes come from the state.sqlite3 snapshot.
GET payloads are read-only; EDA Save writes fit rates and computed baselines only.
"""

from __future__ import annotations

import calendar
import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction

from rns_net_reorg.io.outcome_math import (
    HORIZONS,
    assign_responder_labels,
    pct_change,
    slope_responder_label,
)
from rns_net_reorg.io.reference_db import FIT_COLUMNS, read_snapshot, save_eda_fits, save_np_baselines
from web_v2.config import Config

logger = logging.getLogger(__name__)

UNIT_DAYS = {"daily": 1, "weekly": 7, "biweekly": 14, "monthly": 30, "yearly": 365}
MONTH_DAYS = 365.25 / 12
SLOPE_MAX_FIT_MONTH = 24
SLOPE_EXCLUSION_NOTE = "no kept fit point by month 24"


class DatabaseUnavailable(Exception):
    """Raised with a generic message; details are logged server-side only."""


@dataclass
class Encounter:
    encounter_id: int
    patient_id: str
    visit_date: date
    avail_szcount: str | None = None
    szcount_est_avg: object = None
    szcount_est_min: object = None
    szcount_est_max: object = None
    szcount_est_time: str | None = None
    szcount_exact_total: object = None
    period_start: date | None = None
    period_end: date | None = None
    period_days: int | None = None


@dataclass
class ImplantRow:
    implant_id: int
    patient_id: str
    rns_hip_thal: object = None
    rns_date: date | None = None
    rns_firstimplant: date | None = None


def add_calendar_months(day: date, months: int) -> date:
    year, month0 = divmod(day.year * 12 + day.month - 1 + months, 12)
    month = month0 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def _as_date(value) -> date | None:
    return value.date() if isinstance(value, datetime) else value if isinstance(value, date) else None


def _iso(day: date | None) -> str | None:
    return day.isoformat() if day is not None and day != date.min else None


def _num(value) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _as_fraction(value) -> Fraction | None:
    if value is None or value is False:
        return None
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (Decimal, int)):
        return Fraction(value)
    text = str(value).strip()
    return Fraction(text) if text else None


def resolve_implant_clock(rows: list[ImplantRow]) -> tuple[date | None, str]:
    """MySQL implant date: rns_date first, then rns_firstimplant. Conflicts and gaps are reported."""
    if not rows:
        return None, "missing_implant_date"
    for key in ("rns_date", "rns_firstimplant"):
        dates = {getattr(row, key) for row in rows if getattr(row, key)}
        if len(dates) > 1:
            return None, "implant_date_conflict"
        if dates:
            return next(iter(dates)), "ok"
    return None, "missing_implant_date"


def _stored_zero_duration(enc: Encounter) -> bool:
    return bool((enc.period_start and enc.period_end and enc.period_start == enc.period_end)
                or (enc.period_days is not None and enc.period_days <= 0))


def _stored_span_days(enc: Encounter) -> int | None:
    if enc.period_start and enc.period_end:
        span = (enc.period_end - enc.period_start).days
        if span > 0:
            return span
    if enc.period_days is not None and enc.period_days > 0:
        return enc.period_days
    return None


def _resolve_first_start(enc: Encounter, implant: date | None) -> tuple[date | None, str]:
    stored_days = _stored_span_days(enc)
    if enc.period_start and stored_days:
        return enc.period_start, "documented_period"
    if enc.period_days and enc.period_days > 0 and not enc.period_start:
        return enc.visit_date - timedelta(days=enc.period_days), "period_days"
    if implant and enc.visit_date > implant:
        if enc.visit_date <= add_calendar_months(implant, 6):
            if (enc.avail_szcount or "").strip() == "Dates provided":
                if _stored_zero_duration(enc) or stored_days is None:
                    return None, "unverified_exact_duration"
            return implant, "implant_to_first_visit"
        return None, "first_post_implant_over_six_months"
    return None, "unknown_interval"


def _resolve_later_start(previous: date, enc: Encounter) -> tuple[date | None, str]:
    if enc.visit_date <= previous:
        return None, "non_positive_interval"
    if enc.period_start and enc.period_end and not _stored_zero_duration(enc):
        if (enc.period_end - enc.period_start).days > 0:
            if enc.period_start != previous or enc.period_end != enc.visit_date:
                return None, "interval_conflict"
    if (enc.avail_szcount or "").strip() == "Dates provided" and _stored_zero_duration(enc):
        return None, "unverified_exact_duration"
    return previous, "intervisit"


def _compute_rate(enc: Encounter, start: date | None) -> Fraction | None:
    duration = (enc.visit_date - start).days if start else None
    avail = (enc.avail_szcount or "").strip()
    if avail == "Some estimate":
        count = _as_fraction(enc.szcount_est_avg)
        if count is None:
            low, high = _as_fraction(enc.szcount_est_min), _as_fraction(enc.szcount_est_max)
            count = (low + high) / 2 if low is not None and high is not None else low if low is not None else high
        unit = (enc.szcount_est_time or "").strip().lower()
        unit = {"bi-weekly": "biweekly", "bi weekly": "biweekly"}.get(unit, unit)
        if count is None or count < 0 or unit not in UNIT_DAYS or duration is None or duration <= 0:
            return None
        return count * 30 / UNIT_DAYS[unit]
    if avail == "Dates provided":
        total = _as_fraction(enc.szcount_exact_total)
        if total is None or total < 0 or duration is None or duration <= 0:
            return None
        return total * 30 / duration
    return None


def encounter_points(encounters: list[Encounter], implant: date | None) -> list[dict]:
    """One {date, rate} per encounter; rate is None when the segment cannot be computed."""
    ordered = sorted(encounters, key=lambda e: (e.visit_date, e.encounter_id))
    if implant is None or len({e.visit_date for e in ordered}) != len(ordered):
        return []
    points = []
    for index, enc in enumerate(ordered):
        start, _ = (_resolve_later_start(ordered[index - 1].visit_date, enc) if index
                    else _resolve_first_start(enc, implant))
        rate = _compute_rate(enc, start)
        points.append({"date": _iso(enc.visit_date), "rate": _num(rate)})
    return points


def read_cohort(reference_rows: list[dict]) -> list[dict]:
    """Fixed cohort rows from np_reference, in stable string Patient ID order. Duplicates rejected."""
    cohort = []
    for row in reference_rows:
        pid = (row["patient_id"] or "").strip()
        if not pid:
            raise ValueError("cohort row without Patient ID")
        implant_text = row["date_first_implant"] or ""
        reference = datetime.strptime(implant_text, "%m/%d/%Y").date() if implant_text else None
        cohort.append({
            "patient_id": pid,
            "note_id": (row["note_patient_id"] or "").strip(),
            "reference_implant": reference,
        })
    ids = [c["patient_id"] for c in cohort]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate Patient ID in cohort")
    return sorted(cohort, key=lambda c: (len(c["patient_id"]), c["patient_id"]))


def read_notes(note_rows: list[dict]) -> dict[str, list[dict]]:
    """Dated note readings per note patient ID. Same rules as build_baseline_fit.read_notes."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in note_rows:
        pid = row["pat_id"].strip()
        text = (row["freq_per_month"] or "").strip()
        if not pid or not text or (row["seizure_frequency"] or "").strip().casefold() == "frequency not specified":
            continue
        try:
            rate = float(text)
            day = datetime.fromisoformat(row["appt_time"].strip()).date()
        except ValueError:
            continue
        if math.isfinite(rate) and rate >= 0:
            grouped[pid].append({"date": day.isoformat(), "rate": rate})
    for pid, readings in grouped.items():
        counts = Counter(r["date"] for r in readings)
        grouped[pid] = [r for r in readings if counts[r["date"]] == 1]
    return grouped


def _months_from(origin: str, iso: str) -> float:
    """Months from origin using 365.25/12-day months, matching seizure_outcomes.js monthsFrom."""
    return (date.fromisoformat(iso) - date.fromisoformat(origin)).days / MONTH_DAYS


def _combined_series(patient: dict) -> list[dict]:
    """One point per date; mean of DB and notes rates when both exist. Skip missing rates."""
    by_date: dict[str, list[float]] = {}
    for source in ("db", "notes"):
        for entry in patient.get(source) or []:
            day = entry.get("date")
            rate = entry.get("rate")
            if not day or rate is None:
                continue
            by_date.setdefault(day, []).append(rate)
    return [{"date": day, "value": sum(rates) / len(rates)} for day, rates in sorted(by_date.items())]


def _quantile(sorted_values: list[float], q: float) -> float:
    position = (len(sorted_values) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def _outlier_fence(points: list[dict]) -> float | None:
    if len(points) < 5:
        return None
    sorted_values = sorted(point["value"] for point in points)
    q1 = _quantile(sorted_values, 0.25)
    q3 = _quantile(sorted_values, 0.75)
    return q3 + 1.5 * (q3 - q1)


def _linear_fit(points: list[dict]) -> tuple[float, float] | None:
    count = len(points)
    mean_x = sum(point["x"] for point in points) / count
    mean_y = sum(point["y"] for point in points) / count
    numerator = sum((point["x"] - mean_x) * (point["y"] - mean_y) for point in points)
    denominator = sum((point["x"] - mean_x) ** 2 for point in points)
    if denominator == 0:
        return None
    slope = numerator / denominator
    return slope, mean_y - slope * mean_x


def empty_outcome_fields() -> dict:
    fields = {"baseline": None}
    fields.update({f"fit_{month}mo": None for month in HORIZONS})
    fields.update({f"pct_change_{month}mo": None for month in HORIZONS})
    fields.update({f"responder_{month}mo": None for month in HORIZONS})
    fields.update({"slope": None, "slope_excluded": False, "slope_label": None, "month0": None})
    return fields


def analyze_patient(patient: dict) -> dict:
    """Fit-based percent change at 6/12/18 months. Matches seizure_outcomes.js analyze/pctChange."""
    result = empty_outcome_fields()
    origin = patient.get("implant")
    if not origin:
        return result
    points = _combined_series(patient)
    fence = _outlier_fence(points)
    kept = [point for point in points if fence is None or point["value"] <= fence]
    baseline_points = [point for point in kept if -3 <= _months_from(origin, point["date"]) <= 3]
    baseline = (
        sum(point["value"] for point in baseline_points) / len(baseline_points)
        if baseline_points else None
    )
    fit_points = [
        {"x": _months_from(origin, point["date"]), "y": point["value"]}
        for point in kept
        if _months_from(origin, point["date"]) > 3
    ]
    fit = _linear_fit(fit_points) if len(fit_points) >= 2 else None
    result["baseline"] = baseline
    result["slope"] = fit[0] if fit else None
    result["month0"] = fit[1] if fit else None
    result["slope_excluded"] = fit is not None and not any(
        point["x"] <= SLOPE_MAX_FIT_MONTH for point in fit_points
    )
    for month in HORIZONS:
        value = (fit[0] * month + fit[1]) if fit else None
        result[f"fit_{month}mo"] = value
        result[f"pct_change_{month}mo"] = pct_change(value, baseline)
    return result


def assign_slope_labels(patients: list[dict]) -> None:
    """EDA responder label by fit slope sign, the same rule the NP reference table uses."""
    for patient in patients:
        patient["slope_label"] = slope_responder_label(patient["slope"], patient["slope_excluded"])


def attach_eda_outcomes(patients: list[dict]) -> None:
    """Add EDA percent changes and responder labels to each patient dict."""
    for patient in patients:
        patient.update(analyze_patient(patient))
    assign_responder_labels(patients)
    assign_slope_labels(patients)


def _fetch_db(patient_ids: list[str]) -> tuple[dict[str, list[ImplantRow]], dict[str, list[Encounter]]]:
    import pymysql

    implants: dict[str, list[ImplantRow]] = defaultdict(list)
    encounters: dict[str, list[Encounter]] = defaultdict(list)
    if not patient_ids:
        return implants, encounters
    try:
        conn = pymysql.connect(
            host=Config.DB_HOST,
            port=Config.DB_PORT,
            database=Config.DB_NAME,
            user=Config.DB_USER,
            password=Config.DB_PASSWORD,
            autocommit=False,
        )
    except pymysql.MySQLError as exc:
        logger.error("seizure outcomes: DB connect failed: %s", type(exc).__name__)
        raise DatabaseUnavailable from exc
    try:
        with conn.cursor() as cur:
            cur.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY")
            placeholders = ",".join(["%s"] * len(patient_ids))
            cur.execute("SELECT rns_implant_id, patient_id, rns_hip_thal, rns_date, rns_firstimplant "
                        f"FROM rns_implants WHERE patient_id IN ({placeholders})", patient_ids)
            for ident, pid, hip, day, first in cur.fetchall():
                implants[str(pid)].append(ImplantRow(int(ident), str(pid), hip, _as_date(day), _as_date(first)))
            cur.execute(
                "SELECT encounter_id, patient_id, visit_date, avail_szcount, "
                "szcount_est_avg, szcount_est_min, szcount_est_max, szcount_est_time, "
                "szcount_exact_total, period_start, period_end, period_days "
                f"FROM clinical_encounters WHERE patient_id IN ({placeholders})", patient_ids)
            for row in cur.fetchall():
                enc = Encounter(int(row[0]), str(row[1]), _as_date(row[2]) or date.min,
                                *row[3:9], _as_date(row[9]), _as_date(row[10]), row[11])
                encounters[enc.patient_id].append(enc)
        conn.rollback()
    except pymysql.MySQLError as exc:
        logger.error("seizure outcomes: DB query failed: %s", type(exc).__name__)
        raise DatabaseUnavailable from exc
    finally:
        conn.close()
    return implants, encounters


def load_seizure_outcomes() -> tuple[dict, list[dict]]:
    """Standalone-page payload plus implant-date mismatches (reference vs MySQL). One read-only snapshot.

    Plot origin is np_reference Date_First_Implant, falling back to MySQL, matching
    build_baseline_fit.build_payload. Encounter interval reconstruction still uses MySQL.
    """
    reference_rows, note_rows = read_snapshot()
    cohort = read_cohort(reference_rows)
    notes = read_notes(note_rows)
    implants, encounters = _fetch_db([c["patient_id"] for c in cohort])

    patients = []
    mismatches = []
    for entry in cohort:
        pid = entry["patient_id"]
        db_implant, status = resolve_implant_clock(implants[pid])
        if db_implant is None:
            logger.error("seizure outcomes: implant date %s for patient %s", status, pid)
            raise ValueError("MySQL implant date is missing or conflicting for a cohort patient; see server log")
        origin = entry["reference_implant"] or db_implant
        if entry["reference_implant"] and entry["reference_implant"] != db_implant:
            mismatches.append({
                "patient_id": pid,
                "reference_implant": _iso(entry["reference_implant"]),
                "mysql_implant": _iso(db_implant),
            })
        patients.append({
            "patient_id": pid,
            "implant": _iso(origin),
            "db": encounter_points(encounters[pid], db_implant),
            "notes": notes.get(entry["note_id"], []),
        })
    attach_eda_outcomes(patients)
    return {
        "snapshot_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "patients": patients,
    }, mismatches


def save_eda_outcomes(db_path=None) -> dict:
    """Write EDA fit rates, set stored baselines to each month-0 fit value, and recompute % and ranks.

    Patients whose month-0 value is not above 0 keep their stored baseline. Each replaced baseline
    records the previous value in its comment.
    """
    payload, _mismatches = load_seizure_outcomes()
    save_eda_fits(
        [
            {
                "patient_id": patient["patient_id"],
                "baseline": None,
                "slope_exclusion": SLOPE_EXCLUSION_NOTE if patient["slope_excluded"] else None,
                **{column: patient.get(column) for column in FIT_COLUMNS},
            }
            for patient in payload["patients"]
        ],
        db_path=db_path,
    )
    stored = {row["patient_id"].strip(): row["baseline"] for row in read_snapshot(db_path)[0]}
    updates = []
    for patient in payload["patients"]:
        month0 = patient.get("month0")
        if month0 is None or not month0 > 0:
            continue
        previous = stored.get(patient["patient_id"])
        if previous is not None and abs(previous - month0) < 1e-9:
            continue
        note = (
            f"EDA Slope fit month-0 value; previous baseline {previous}"
            if previous is not None
            else "EDA Slope fit month-0 value; previous baseline blank"
        )
        updates.append({"patient_id": patient["patient_id"], "baseline": month0, "comment": note})
    return {"updated": save_np_baselines(updates, db_path=db_path)}
