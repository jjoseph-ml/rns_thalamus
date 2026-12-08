from datetime import date
from typing import Optional

import pandas as pd
import logging
from rns_net_reorg.io.reference_db import FLOAT_COLUMNS, REF_COLUMNS, read_snapshot

logger = logging.getLogger("rns_net_reorg")

def load_outcome_labels(db_path=None) -> pd.DataFrame:
    """Loads patient outcome labels (NP_Reference table), with the original CSV column names."""
    reference, _ = read_snapshot(db_path)
    columns = [csv_name for _, csv_name in REF_COLUMNS]
    df = pd.DataFrame(
        [{csv_name: row.get(sql) for sql, csv_name in REF_COLUMNS} for row in reference],
        columns=columns,
    )
    for sql, csv_name in REF_COLUMNS:
        if sql in FLOAT_COLUMNS:
            df[csv_name] = pd.to_numeric(df[csv_name])
    return df


def _find_patient_row(patient_id_str: str) -> Optional[pd.Series]:
    """Return the reference row for a patient, or None (with a warning) if absent.

    Read/parse failures propagate; they are never reported as a missing patient.
    """
    df = load_outcome_labels()
    df["Patient ID"] = df["Patient ID"].astype(str).str.strip()
    df_match = df[df["Patient ID"] == patient_id_str]
    if df_match.empty:
        logger.warning("Patient %s not found in NP_Reference", patient_id_str)
        return None
    return df_match.iloc[0]


def get_patient_implant_date(patient_id: str) -> Optional[date]:
    """Return Date_First_Implant as a calendar date, or None if missing/unparseable."""
    patient_id_str = str(patient_id).strip()
    row = _find_patient_row(patient_id_str)
    if row is None:
        return None
    parsed = pd.to_datetime(row.get("Date_First_Implant"), errors="coerce")
    if pd.isna(parsed):
        logger.warning("Patient %s has unparseable Date_First_Implant", patient_id_str)
        return None
    return parsed.date()


def is_thalamic_localization(value) -> bool:
    """Return True if a Localization value indicates Thalamic or Cortico-Thalamic."""
    if pd.isna(value):
        return False
    return "thalamic" in str(value).strip().lower()


def is_thalamic_patient(patient_id: str) -> bool:
    """
    Checks if a patient has Thalamic or Cortico-Thalamic implant localization.
    Looks up status from the NP_Reference table. Missing patient -> False; read errors raise.
    """
    patient_id_str = str(patient_id).strip()
    row = _find_patient_row(patient_id_str)
    if row is None:
        return False
    raw_localization = row.get("Localization", "")
    is_thal = is_thalamic_localization(raw_localization)
    localization = "" if pd.isna(raw_localization) else str(raw_localization).strip().lower()
    logger.info("NP_Reference lookup: Patient %s has localization '%s' (is_thalamic=%s)", patient_id_str, localization, is_thal)
    return is_thal
