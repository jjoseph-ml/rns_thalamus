import os
import importlib
import logging
import pandas as pd
import numpy as np
import copy
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from fastapi import APIRouter, Request, Depends, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, Response

import rns_net_reorg.config
from rns_net_reorg.config import LL_DUR, PATIENTS_DIR
from rns_net_reorg.connectivity.aggregate import patient_plv_path
from rns_net_reorg.connectivity.plv import (
    EPOCH_FULL,
    EPOCH_PRE_TRIGGER,
    plv_clip_path,
)
from rns_net_reorg.io.catalog import (
    analysis_date_from_central,
    build_data_dict,
    classify_day_night_central,
    format_timestamp_central,
    iso_week_monday,
    load_catalog,
    to_central_datetime,
)
from rns_net_reorg.preproc.line_length import get_linelength_dir
from rns_net_reorg.preproc.stim_blank import nan_hold_sample, merge_intervals, stim_pad_samples
from rns_net_reorg.preproc.wavelet import get_wavelet_dir
from web_v2 import plv_trends
from web_v2.templating import templates
from web_v2.net_reorg_status import (
    daily_plv_presence as _daily_plv_presence,
    poisson_glm_presence as _poisson_glm_presence,
)
from web_v2.plv_trends import PLVTrendError
from web_v2.dependencies import get_ecog_repo, get_patient_repo, get_spike_bookmark_store
from web_v2.thumbnails import patient_session_thumbnail
from rns_ecog.thumbnails import fresh_session_ids, session_availability
from rns_net_reorg.io.npref import is_thalamic_patient
from rns_net_reorg.modeling.glm_dashboard import (
    GLMDashboardError,
    build_therapy_glm_dashboard_payload,
)
from rns_net_reorg.modeling.glm_poisson import (
    daily_ntf_clinical_path,
    poisson_therapy_glm_path,
)

from rns_ecog import load_ecog_as_mne_raw, list_available_sessions
from rns_ecog.plotting import plot_raw_shared_scale_fixed_to_png_bytes

logger = logging.getLogger("web_v2.routers.net_reorg")

router = APIRouter()

_CENTRAL_TZ = ZoneInfo("America/Chicago")

_STFT_CACHE: dict[tuple[str, str, bool, int, float], dict] = {}
_STFT_FREQ_LOW = 3.0
_STFT_FREQ_HIGH = 96.0
_STFT_WINDOW_SEC = 0.5


def _reload_stim_config() -> None:
    importlib.reload(rns_net_reorg.config)


def _format_timestamp_central(ts) -> str:
    """Convert catalog UTC timestamp to America/Chicago display string."""
    return format_timestamp_central(ts)


def _wavelet_path(patient_id: str, filename: str) -> Path:
    """Step 4 Wavelet NPZ path for one clip."""
    return get_wavelet_dir(patient_id) / f"Wavelet.{patient_id}.{filename}.npz"


def _has_wavelet_file(patient_id: str, filename: str) -> bool:
    """Return True when the Step 4 Wavelet NPZ exists on disk."""
    try:
        return _wavelet_path(patient_id, filename).is_file()
    except Exception:
        return False


def _normalize_plv_epoch(epoch: str) -> str:
    """Keep the clip endpoints' HTTP validation while sharing epoch parsing."""
    try:
        return plv_trends.normalize_epoch(epoch)
    except PLVTrendError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _parse_iso_date(value: str | None, field: str) -> date | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"{field} must be YYYY-MM-DD",
        ) from exc


def _analysis_filter_label(
    analysis_date: date, analysis_bin: str, clip_period: str
) -> str:
    period = "Day" if clip_period == "day" else "Night"
    pretty = analysis_date.strftime("%b %d").replace(" 0", " ")
    if analysis_bin == "week":
        return f"{period}, week of {pretty}"
    weekday = analysis_date.strftime("%A")
    return f"{weekday} {period.lower()} (analysis date {pretty})"


def _patient_plv_clip_filenames(
    patient_id: str, epoch: str, despiked: bool
) -> set[str]:
    path = patient_plv_path(patient_id, epoch, despiked=despiked)
    if not path.is_file():
        twin = "despiked" if despiked else "raw"
        raise HTTPException(
            status_code=400,
            detail=(
                f"Missing patient-level {twin} PLV NPZ. "
                "Run Step 5c (scripts/009_aggregate_plv.py) for this patient."
            ),
        )
    try:
        with np.load(path, allow_pickle=True) as npz:
            if "clip_filename" not in npz.files:
                raise ValueError("clip_filename missing")
            names = np.asarray(npz["clip_filename"]).astype(str).ravel()
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read patient PLV NPZ: {exc}",
        ) from exc
    return {str(name) for name in names.tolist() if str(name).strip()}


def _normalize_explorer_clip_filters(
    patient_id: str | None,
    date_from: str = "",
    date_to: str = "",
    analysis_date: str = "",
    analysis_bin: str = "",
    clip_period: str = "",
    plv_epoch: str = "",
    plv_despiked: str = "",
) -> dict:
    """Parse Explorer clip query params shared by the page and catalog API."""

    parsed_from = _parse_iso_date(date_from, "date_from")
    parsed_to = _parse_iso_date(date_to, "date_to")
    if (parsed_from is None) != (parsed_to is None):
        raise HTTPException(
            status_code=400,
            detail="date_from and date_to must be supplied together",
        )
    if parsed_from is not None and parsed_from > parsed_to:
        raise HTTPException(
            status_code=400,
            detail="date_from must be on or before date_to",
        )

    parsed_analysis = _parse_iso_date(analysis_date, "analysis_date")
    bin_key = str(analysis_bin or "").strip().lower()
    period_key = str(clip_period or "").strip().lower()
    analysis_fields = [parsed_analysis, bin_key, period_key]
    analysis_present = any(analysis_fields)
    analysis_complete = parsed_analysis is not None and bool(bin_key) and bool(period_key)
    if analysis_present and not analysis_complete:
        raise HTTPException(
            status_code=400,
            detail="analysis_date, analysis_bin, and clip_period must be supplied together",
        )
    if bin_key and bin_key not in ("day", "week"):
        raise HTTPException(
            status_code=400,
            detail="analysis_bin must be 'day' or 'week'",
        )
    if period_key and period_key not in ("day", "night"):
        raise HTTPException(
            status_code=400,
            detail="clip_period must be 'day' or 'night'",
        )

    epoch_text = str(plv_epoch or "").strip()
    despiked_text = str(plv_despiked or "").strip().lower()
    if bool(epoch_text) != bool(despiked_text):
        raise HTTPException(
            status_code=400,
            detail="plv_epoch and plv_despiked must be supplied together",
        )
    plv_epoch_tag = None
    plv_despiked_flag = None
    plv_filenames = None
    if epoch_text:
        plv_epoch_tag = _normalize_plv_epoch(epoch_text)
        if despiked_text not in ("true", "false", "1", "0"):
            raise HTTPException(
                status_code=400,
                detail="plv_despiked must be true or false",
            )
        plv_despiked_flag = despiked_text in ("true", "1")
        if not patient_id:
            raise HTTPException(
                status_code=400,
                detail="patient_id is required with PLV membership filters",
            )
        plv_filenames = _patient_plv_clip_filenames(
            patient_id, plv_epoch_tag, plv_despiked_flag
        )

    analysis_label = None
    if analysis_complete:
        analysis_label = _analysis_filter_label(
            parsed_analysis, bin_key, period_key
        )

    api_epoch = None
    if plv_epoch_tag == EPOCH_FULL:
        api_epoch = "full"
    elif plv_epoch_tag:
        api_epoch = "pre_trigger"

    return {
        "date_from": parsed_from,
        "date_to": parsed_to,
        "analysis_date": parsed_analysis,
        "analysis_bin": bin_key or None,
        "clip_period": period_key or None,
        "plv_epoch": api_epoch,
        "plv_despiked": plv_despiked_flag,
        "plv_filenames": plv_filenames,
        "analysis_label": analysis_label,
    }


def _catalog_row_utc(row) -> str:
    return row.get("Raw UTC Timestamp", row.get("Raw UTC timestamp", ""))


def _clip_matches_explorer_filters(row, filters: dict) -> bool:
    filename = str(row["Filename"])
    if filters["plv_filenames"] is not None and filename not in filters["plv_filenames"]:
        return False

    needs_time = filters["date_from"] is not None or filters["analysis_date"] is not None
    if not needs_time:
        return True
    dt_central = to_central_datetime(_catalog_row_utc(row))
    if dt_central is None:
        return False
    if filters["date_from"] is not None:
        local_date = dt_central.date()
        if local_date < filters["date_from"] or local_date > filters["date_to"]:
            return False
    if filters["analysis_date"] is not None:
        if classify_day_night_central(dt_central) != filters["clip_period"]:
            return False
        analysis = analysis_date_from_central(dt_central)
        if filters["analysis_bin"] == "week":
            if iso_week_monday(analysis) != filters["analysis_date"]:
                return False
        elif analysis != filters["analysis_date"]:
            return False
    return True


def _has_plv_file(patient_id: str, filename: str) -> bool:
    """Return True when any per-clip PLV/PLVDespiked NPZ exists."""
    try:
        for epoch in (EPOCH_PRE_TRIGGER, EPOCH_FULL):
            for despiked in (False, True):
                if plv_clip_path(patient_id, filename, epoch, despiked).is_file():
                    return True
    except Exception:
        return False
    return False


def _json_float_list(values: np.ndarray) -> list:
    """Convert a 1-D float array to JSON-safe numbers/nulls."""
    out = []
    for value in np.asarray(values, dtype=float).ravel():
        out.append(None if not np.isfinite(value) else float(value))
    return out


def _json_float_matrix(matrix: np.ndarray) -> list:
    """Convert a 2-D float array to nested JSON lists (non-finite -> null)."""
    matrix = np.asarray(matrix, dtype=float)
    rows = []
    for row in matrix:
        rows.append(
            [None if not np.isfinite(value) else float(value) for value in row]
        )
    return rows


def _heatmap_matrix_to_json(mag_ft: np.ndarray) -> list:
    """Convert [freq, time] floats to nested JSON lists (non-finite -> null)."""
    mag_ft = np.asarray(mag_ft, dtype=np.float32)
    rows = []
    for row in mag_ft:
        rows.append(
            [None if not np.isfinite(v) else float(v) for v in row]
        )
    return rows


def _catalog_row(patient_id: str, filename: str):
    """Load catalog and return the matching clip row."""
    try:
        df_cat = load_catalog(patient_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Patient catalog not found") from exc
    row_match = df_cat[df_cat["Filename"] == filename]
    if row_match.empty:
        raise HTTPException(
            status_code=404, detail=f"Clip {filename} not found in catalog"
        )
    return row_match.iloc[0]


def _stim_segments_for_clip(
    patient_id: str,
    filename: str,
    detect_dict=None,
) -> list[dict]:
    """Load stim intervals from Summary.Stim_Detect, falling back to detect_dict."""
    stim_path = (
        PATIENTS_DIR
        / str(patient_id)
        / "rns_net_reorg"
        / "stim_detect"
        / f"Summary.Stim_Detect.{patient_id}.pkl"
    )
    segments: list[dict] = []
    if stim_path.is_file():
        try:
            df_stim = pd.read_pickle(stim_path)
            df_match = df_stim[df_stim["Filename"] == filename]
            raw_segs = [
                (int(s_row["StimOnset_ix"]), int(s_row["StimOffset_ix"]))
                for _, s_row in df_match.iterrows()
            ]
            for i1, i2 in merge_intervals(raw_segs):
                segments.append({"onset_ix": i1, "offset_ix": i2})
        except Exception as e:
            logger.warning(f"Error loading segments from pickle: {e}")

    if not segments and detect_dict:
        raw_segs = list(zip(detect_dict["onset_ix"], detect_dict["offset_ix"]))
        for i1, i2 in merge_intervals(raw_segs):
            segments.append({"onset_ix": int(i1), "offset_ix": int(i2)})
    return segments


def _pretrigger_ll_path(patient_id: str, ll_dur: float = LL_DUR) -> Path:
    """Canonical/explore Step 3d LL Pre_Trigger NPZ path."""
    return (
        get_linelength_dir(patient_id, ll_dur)
        / f"LL_FEAT.Pre_Trigger.{patient_id}.npz"
    )


def _pretrigger_desai_path(patient_id: str) -> Path:
    """Step 3d Desai Pre_Trigger NPZ path."""
    return (
        PATIENTS_DIR
        / str(patient_id)
        / "rns_net_reorg"
        / "npspkdetect"
        / f"NPSPKDETECT_FEAT.Pre_Trigger.{patient_id}.npz"
    )


def _pretrigger_channel_labels(channel_label: np.ndarray) -> list[str]:
    """Return one set of channel labels from [clip, channel] metadata."""
    labels = np.asarray(channel_label)
    if labels.ndim == 1:
        row = labels
    elif labels.ndim == 2 and labels.shape[0] > 0:
        row = labels[0]
    else:
        raise ValueError("channel_label must have shape [channel] or [clip, channel]")
    return [str(label) for label in row]


def _mean_feature_by_channel(
    signal: np.ndarray,
    feature_names: np.ndarray,
    feature_thresholds: np.ndarray,
    feature: str,
    threshold: float | None,
) -> tuple[list[float], float | None, str]:
    """Select one feature row and average across clips for each channel."""
    signal = np.asarray(signal, dtype=float)
    names = np.asarray(feature_names).astype(str)
    thresholds = np.asarray(feature_thresholds, dtype=float)
    if signal.ndim != 3 or signal.shape[1] != names.size:
        raise ValueError("signal must have shape [clip, feature, channel]")

    if feature in ("ll_mean", "ll_variance"):
        matches = np.flatnonzero(names == feature)
        selected_threshold = None
    elif feature in ("ll_spike_rate", "desai_rate"):
        if threshold is None:
            raise ValueError("threshold is required for rate features")
        prefix = "spike_rate" if feature == "ll_spike_rate" else "frac_above"
        rate_mask = np.array([str(name).startswith(prefix) for name in names])
        thr_mask = np.isclose(thresholds, float(threshold), equal_nan=False)
        matches = np.flatnonzero(rate_mask & thr_mask)
        selected_threshold = float(threshold)
    else:
        raise ValueError(f"Unsupported feature: {feature}")

    if matches.size == 0:
        raise ValueError(f"Feature {feature} (threshold={threshold}) not found")
    index = int(matches[0])
    means = np.nanmean(signal[:, index, :], axis=0)
    return (
        [None if not np.isfinite(value) else float(value) for value in means],
        selected_threshold,
        str(names[index]),
    )


@router.get("/net-reorg-explorer", response_class=HTMLResponse)
async def net_reorg_explorer_page(
    request: Request,
    patient_id: str = Query(default=None),
    with_stimulation: int = Query(default=0),
    spike_bookmarked: int = Query(default=0),
    filename: str = Query(default=""),
    date_from: str = Query(default=""),
    date_to: str = Query(default=""),
    analysis_date: str = Query(default=""),
    analysis_bin: str = Query(default=""),
    clip_period: str = Query(default=""),
    plv_epoch: str = Query(default=""),
    plv_despiked: str = Query(default=""),
    ecog_repo = Depends(get_ecog_repo),
    patient_repo = Depends(get_patient_repo)
):
    """Render the Khambhati 2021 Network Reorganization Explorer."""
    patient_ids = list(ecog_repo.list_patient_ids())
    
    patient_name = None
    is_thalamic = False
    pregen_percent = 0
    catalog_total = 0
    catalog_present = 0
    catalog_missing = 0
    catalog_percent = 0
    stim_cache_exists = False
    pretrigger_ll_exists = False
    pretrigger_desai_exists = False
    daily_plv_presence = {
        "pre_trigger": False,
        "pre_trigger_despiked": False,
        "full": False,
        "full_despiked": False,
        "present_count": 0,
        "any": False,
        "all": False,
        "missing_labels": [
            "Pre-trigger",
            "Pre-trigger despiked",
            "Full",
            "Full despiked",
        ],
    }
    poisson_glm_presence = {
        "daily": False,
        "glm": False,
        "state": "missing",
        "missing_labels": ["Daily_NTF_Clinical", "Poisson_Therapy_GLM"],
    }

    if patient_id:
        is_thalamic = is_thalamic_patient(patient_id)
        try:
            patient_record = patient_repo.get_patient_by_id(patient_id)
            if patient_record and (patient_record.get("first_name") or patient_record.get("last_name")):
                patient_name = " ".join(
                    filter(None, [
                        patient_record.get("first_name"),
                        patient_record.get("middle_name"),
                        patient_record.get("last_name"),
                    ])
                ).strip()
        except Exception:
            pass

        try:
            # Check pregenerated thumbnails percentage (only against sessions with .dat files)
            df_cat = load_catalog(patient_id)
            catalog_total = len(df_cat)
            patient_folder = ecog_repo.get_patient_folder(patient_id)
            catalog_path, dat_folder = ecog_repo.get_catalog_and_dat_folder(patient_id)
            available, any_dat = session_availability(catalog_path, dat_folder)

            catalog_present = sum(1 for oi in df_cat["original_index"] if int(oi) in available)
            catalog_missing = catalog_total - catalog_present
            catalog_percent = int(catalog_present * 100 / catalog_total) if catalog_total > 0 else 0

            if patient_folder and not df_cat.empty:
                fresh = fresh_session_ids(patient_folder, catalog_path, dat_folder)
                eligible = df_cat[df_cat["original_index"].isin(available)]
                pregen_count = sum(1 for orig_idx in eligible["original_index"] if int(orig_idx) in fresh)
                if len(eligible) > 0:
                    pregen_percent = int(pregen_count * 100 / len(eligible))
        except Exception:
            pass

        try:
            stim_path = PATIENTS_DIR / str(patient_id) / "rns_net_reorg" / "stim_detect" / f"Summary.Stim_Detect.{patient_id}.pkl"
            stim_cache_exists = stim_path.is_file()
        except Exception:
            pass

        try:
            # Canonical 40 ms LL Pre_Trigger for button color only.
            pretrigger_ll_exists = _pretrigger_ll_path(patient_id).is_file()
            pretrigger_desai_exists = _pretrigger_desai_path(patient_id).is_file()
        except Exception:
            pass

        try:
            daily_plv_presence = _daily_plv_presence(patient_id)
        except Exception:
            pass

        try:
            poisson_glm_presence = _poisson_glm_presence(patient_id)
        except Exception:
            pass

    clip_filters = _normalize_explorer_clip_filters(
        patient_id,
        date_from=date_from,
        date_to=date_to,
        analysis_date=analysis_date,
        analysis_bin=analysis_bin,
        clip_period=clip_period,
        plv_epoch=plv_epoch,
        plv_despiked=plv_despiked,
    )
    plv_despiked_query = ""
    if clip_filters["plv_despiked"] is True:
        plv_despiked_query = "true"
    elif clip_filters["plv_despiked"] is False:
        plv_despiked_query = "false"

    return templates.TemplateResponse(
        request=request,
        name="net_reorg_explorer.html",
        context={
            "patients": patient_ids,
            "patient_id": patient_id,
            "patient_name": patient_name,
            "is_thalamic": is_thalamic,
            "with_stimulation_filter": with_stimulation == 1,
            "spike_bookmarked_filter": spike_bookmarked == 1,
            "filename_filter": (filename or "").strip(),
            "date_from_filter": (
                clip_filters["date_from"].isoformat()
                if clip_filters["date_from"]
                else ""
            ),
            "date_to_filter": (
                clip_filters["date_to"].isoformat() if clip_filters["date_to"] else ""
            ),
            "analysis_date_filter": (
                clip_filters["analysis_date"].isoformat()
                if clip_filters["analysis_date"]
                else ""
            ),
            "analysis_bin_filter": clip_filters["analysis_bin"] or "",
            "clip_period_filter": clip_filters["clip_period"] or "",
            "plv_epoch_filter": clip_filters["plv_epoch"] or "",
            "plv_despiked_filter": plv_despiked_query,
            "analysis_filter_label": clip_filters["analysis_label"] or "",
            "active_tab": "step2",
            "pregen_percent": pregen_percent,
            "catalog_total": catalog_total,
            "catalog_present": catalog_present,
            "catalog_missing": catalog_missing,
            "catalog_percent": catalog_percent,
            "stim_cache_exists": stim_cache_exists,
            "pretrigger_ll_exists": pretrigger_ll_exists,
            "pretrigger_desai_exists": pretrigger_desai_exists,
            "daily_plv_presence": daily_plv_presence,
            "poisson_glm_presence": poisson_glm_presence,
        }
    )

@router.get("/api/net-reorg/patient/{patient_id}/catalog")
async def api_patient_catalog(
    patient_id: str,
    page: int = Query(default=1),
    per_page: int = Query(default=25),
    with_stimulation: int = Query(default=0),
    spike_bookmarked: int = Query(default=0),
    filename: str = Query(default=""),
    date_from: str = Query(default=""),
    date_to: str = Query(default=""),
    analysis_date: str = Query(default=""),
    analysis_bin: str = Query(default=""),
    clip_period: str = Query(default=""),
    plv_epoch: str = Query(default=""),
    plv_despiked: str = Query(default=""),
    ecog_repo = Depends(get_ecog_repo),
    spike_store = Depends(get_spike_bookmark_store),
):
    """Return a paginated catalog of Scheduled clips for a patient, and counts of detected stims."""
    clip_filters = _normalize_explorer_clip_filters(
        patient_id,
        date_from=date_from,
        date_to=date_to,
        analysis_date=analysis_date,
        analysis_bin=analysis_bin,
        clip_period=clip_period,
        plv_epoch=plv_epoch,
        plv_despiked=plv_despiked,
    )
    try:
        df_cat = load_catalog(patient_id)
    except FileNotFoundError:
        return JSONResponse(status_code=404, content={"detail": f"Patient {patient_id} catalog not found"})
        
    # Load stim detect summary if it exists
    stim_path = PATIENTS_DIR / str(patient_id) / "rns_net_reorg" / "stim_detect" / f"Summary.Stim_Detect.{patient_id}.pkl"
    stim_counts = {}
    if stim_path.is_file():
        try:
            df_stim = pd.read_pickle(stim_path)
            # Group by Filename to count segments after merging overlapping/adjacent ones dynamically
            if not df_stim.empty:
                for fn, group in df_stim.groupby("Filename"):
                    raw_segs = list(zip(group["StimOnset_ix"], group["StimOffset_ix"]))
                    merged_segs = merge_intervals(raw_segs)
                    stim_counts[fn] = len(merged_segs)
        except Exception as e:
            logger.warning(f"Failed to read stim summary for patient {patient_id}: {e}")
            pass

    # Only include sessions whose .dat resolves on disk (flat or nested, as rendering does)
    catalog_path, dat_folder = ecog_repo.get_catalog_and_dat_folder(patient_id)
    available, any_dat = session_availability(catalog_path, dat_folder)

    identified_spikes = spike_store.load(patient_id)
    clips = []
    for _, row in df_cat.iterrows():
        fn = row["Filename"]
        if any_dat and int(row["original_index"]) not in available:
            continue
        stim_count = int(stim_counts.get(fn, 0))
        
        # Filter by stimulation if requested
        if with_stimulation == 1 and stim_count == 0:
            continue

        original_index = int(row["original_index"])
        is_spike_bookmarked = str(original_index) in identified_spikes
        if spike_bookmarked == 1 and not is_spike_bookmarked:
            continue

        # Filter by filename stem / substring (e.g. 100000000000000005 or *.dat)
        needle = (filename or "").strip()
        if needle and needle not in fn:
            continue
        if not _clip_matches_explorer_filters(row, clip_filters):
            continue

        clips.append({
            "filename": fn,
            "original_index": original_index,
            "timestamp": _format_timestamp_central(
                row.get("Raw UTC Timestamp", row.get("Raw UTC timestamp"))
            ),
            "sampling_rate": float(row["Sampling rate"]),
            "duration": float(row["ECoG length"]),
            "stim_count": stim_count,
            "spike_bookmarked": is_spike_bookmarked,
        })
        
    total_clips = len(clips)
    total_pages = max(1, (total_clips + per_page - 1) // per_page)
    current_page = min(max(1, page), total_pages)
    
    # Slice clips for pagination
    sliced_clips = clips[(current_page - 1) * per_page : current_page * per_page]
    
    return {
        "clips": sliced_clips,
        "total_clips": total_clips,
        "page": current_page,
        "per_page": per_page,
        "total_pages": total_pages
    }


@router.get("/api/net-reorg/patient/{patient_id}/pretrigger-features")
async def api_pretrigger_features(
    patient_id: str,
    feature: str = Query(default="ll_mean"),
    threshold: float | None = Query(default=None),
    ll_dur: float = Query(default=LL_DUR),
):
    """Return mean Step 3d pre-trigger feature values by channel for one selection."""
    try:
        ll_path = _pretrigger_ll_path(patient_id, ll_dur)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    desai_path = _pretrigger_desai_path(patient_id)
    ll_present = ll_path.is_file()
    desai_present = desai_path.is_file()

    available_features = []
    if ll_present:
        available_features.extend(["ll_mean", "ll_variance", "ll_spike_rate"])
    if desai_present:
        available_features.append("desai_rate")

    empty = {
        "included": 0,
        "epoch_sec": None,
        "ll_duration": None,
        "channels": [],
        "feature": feature,
        "feature_name": None,
        "threshold": threshold,
        "values_by_channel": [],
        "y_label": None,
        "available_features": available_features,
        "available_thresholds": [],
        "ll_present": ll_present,
        "desai_present": desai_present,
        "message": None,
    }

    if not ll_present and not desai_present:
        empty["message"] = (
            "No Pre_Trigger feature files found. "
            "Run scripts/006_aggregate_pretrigger_features.py for this patient."
        )
        return empty

    if feature not in available_features:
        feature = available_features[0]

    try:
        if feature in ("ll_mean", "ll_variance", "ll_spike_rate"):
            with np.load(ll_path, allow_pickle=False) as npz:
                signal = npz["signal"]
                feature_names = npz["feature_name"]
                feature_thresholds = npz["feature_threshold"]
                channels = _pretrigger_channel_labels(npz["channel_label"])
                included = int(signal.shape[0])
                epoch_sec = float(np.asarray(npz["epoch_sec"]).flat[0])
                ll_duration = float(np.asarray(npz["ll_duration"]).flat[0])
                rate_thresholds = [
                    float(t)
                    for t, name in zip(feature_thresholds, feature_names.astype(str))
                    if str(name).startswith("spike_rate") and np.isfinite(t)
                ]
                if feature == "ll_spike_rate" and threshold is None and rate_thresholds:
                    threshold = rate_thresholds[0]
                values, selected_threshold, selected_name = _mean_feature_by_channel(
                    signal,
                    feature_names,
                    feature_thresholds,
                    feature,
                    threshold,
                )
            y_label = (
                "spikes/sec"
                if feature == "ll_spike_rate"
                else ("LL mean" if feature == "ll_mean" else "LL variance")
            )
            return {
                "included": included,
                "epoch_sec": epoch_sec,
                "ll_duration": ll_duration,
                "channels": channels,
                "feature": feature,
                "feature_name": selected_name,
                "threshold": selected_threshold,
                "values_by_channel": values,
                "y_label": y_label,
                "available_features": available_features,
                "available_thresholds": rate_thresholds if feature == "ll_spike_rate" else [],
                "ll_present": ll_present,
                "desai_present": desai_present,
                "message": None,
            }

        with np.load(desai_path, allow_pickle=False) as npz:
            signal = npz["signal"]
            feature_names = npz["feature_name"]
            feature_thresholds = npz["feature_threshold"]
            channels = _pretrigger_channel_labels(npz["channel_label"])
            included = int(signal.shape[0])
            epoch_sec = float(np.asarray(npz["epoch_sec"]).flat[0])
            rate_thresholds = [
                float(t)
                for t in feature_thresholds
                if np.isfinite(t)
            ]
            if threshold is None and rate_thresholds:
                threshold = rate_thresholds[0]
            values, selected_threshold, selected_name = _mean_feature_by_channel(
                signal,
                feature_names,
                feature_thresholds,
                "desai_rate",
                threshold,
            )
            ll_duration = None
            if ll_present:
                with np.load(ll_path, allow_pickle=False) as ll_npz:
                    ll_duration = float(np.asarray(ll_npz["ll_duration"]).flat[0])
        return {
            "included": included,
            "epoch_sec": epoch_sec,
            "ll_duration": ll_duration,
            "channels": channels,
            "feature": "desai_rate",
            "feature_name": selected_name,
            "threshold": selected_threshold,
            "values_by_channel": values,
            "y_label": "fraction of samples",
            "available_features": available_features,
            "available_thresholds": rate_thresholds,
            "ll_present": ll_present,
            "desai_present": desai_present,
            "message": None,
        }
    except Exception as exc:
        logger.warning("Failed to load pre-trigger features for %s: %s", patient_id, exc)
        empty["message"] = f"Failed to load Pre_Trigger features: {exc}"
        return empty


@router.get("/api/net-reorg/patient/{patient_id}/daily-plv-features")
async def api_daily_plv_features(
    patient_id: str,
    epoch: str = Query(default="pre_trigger"),
    band: str = Query(default="Alpha (8-15Hz)"),
    metric: str = Query(default="global"),
    despiked: bool = Query(default=False),
    bin_value: str = Query(default="day", alias="bin"),
    split: str = Query(default="all"),
):
    """Return one daily/weekly PLV trend series for Step 5d QA plots."""
    try:
        return plv_trends.series_payload(
            patient_id, epoch=epoch, band=band, metric=metric,
            despiked=despiked, bin_value=bin_value, split=split,
        )
    except PLVTrendError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/net-reorg/patient/{patient_id}/daily-plv-grid")
async def api_daily_plv_grid(
    patient_id: str,
    epoch: str = Query(default="pre_trigger"),
    despiked: bool = Query(default=False),
    bin_value: str = Query(default="day", alias="bin"),
):
    """Return all band × metric daily/weekly PLV series for the Overview grid."""
    try:
        return plv_trends.grid_payload(
            patient_id, epoch=epoch, despiked=despiked, bin_value=bin_value,
        )
    except PLVTrendError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/net-reorg/daily-plv", response_class=HTMLResponse)
async def net_reorg_daily_plv_page(
    request: Request,
    patient_id: str = Query(default=""),
    ecog_repo=Depends(get_ecog_repo),
    patient_repo=Depends(get_patient_repo),
):
    """Render the patient-level Daily PLV trend page."""
    patients = list(ecog_repo.list_patient_ids())
    selected_patient_id = (
        patient_id.strip() if patient_id.strip() in patients else ""
    )
    patient_name = None
    if selected_patient_id:
        try:
            patient_record = patient_repo.get_patient_by_id(selected_patient_id)
            if patient_record and (
                patient_record.get("first_name") or patient_record.get("last_name")
            ):
                patient_name = " ".join(
                    filter(
                        None,
                        [
                            patient_record.get("first_name"),
                            patient_record.get("middle_name"),
                            patient_record.get("last_name"),
                        ],
                    )
                ).strip()
        except Exception:
            pass

    return templates.TemplateResponse(
        request=request,
        name="net_reorg_daily_plv.html",
        context={
            "patients": patients,
            "selected_patient_id": selected_patient_id,
            "patient_name": patient_name,
        },
    )


@router.get("/net-reorg/poisson-glm", response_class=HTMLResponse)
async def net_reorg_poisson_glm_page(
    request: Request,
    patient_id: str = Query(default=""),
    ecog_repo=Depends(get_ecog_repo),
    patient_repo=Depends(get_patient_repo),
):
    """Render the patient-level Poisson GLM therapy explorer."""
    patients = list(ecog_repo.list_patient_ids())
    selected_patient_id = (
        patient_id.strip() if patient_id.strip() in patients else ""
    )
    patient_name = None
    if selected_patient_id:
        try:
            patient_record = patient_repo.get_patient_by_id(selected_patient_id)
            if patient_record and (
                patient_record.get("first_name") or patient_record.get("last_name")
            ):
                patient_name = " ".join(
                    filter(
                        None,
                        [
                            patient_record.get("first_name"),
                            patient_record.get("middle_name"),
                            patient_record.get("last_name"),
                        ],
                    )
                ).strip()
        except Exception:
            pass

    return templates.TemplateResponse(
        request=request,
        name="net_reorg_poisson_glm.html",
        context={
            "patients": patients,
            "selected_patient_id": selected_patient_id,
            "patient_name": patient_name,
        },
    )


@router.get("/api/net-reorg/patient/{patient_id}/poisson-glm")
async def api_poisson_glm(patient_id: str):
    """Return Step 7 Poisson GLM dashboard JSON for one patient."""
    daily_path = daily_ntf_clinical_path(patient_id)
    glm_path = poisson_therapy_glm_path(patient_id)
    missing = []
    if not daily_path.is_file():
        missing.append("Daily_NTF_Clinical")
    if not glm_path.is_file():
        missing.append("Poisson_Therapy_GLM")
    if missing:
        return {
            "available": False,
            "reason": "missing_artifacts",
            "missing": missing,
            "message": (
                "Step 7 Poisson GLM artifacts are missing: "
                + ", ".join(missing)
                + ". Run scripts/012_fit_poisson_glm.py."
            ),
        }
    try:
        daily = pd.read_pickle(daily_path)
        glm = pd.read_pickle(glm_path)
        return build_therapy_glm_dashboard_payload(daily, glm, patient_id)
    except GLMDashboardError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Step 7 Poisson GLM artifacts are unreadable",
        )


@router.post("/api/net-reorg/patient/{patient_id}/clip/{filename}/identified-spike")
async def api_set_identified_spike(
    patient_id: str,
    filename: str,
    request: Request,
    spike_store = Depends(get_spike_bookmark_store),
):
    """Set or clear a Net Reorg whole-ECoG spike bookmark."""
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(status_code=400, detail="Expected a JSON request body")
    if not isinstance(body, dict) or not isinstance(body.get("identified"), bool):
        raise HTTPException(status_code=400, detail="'identified' must be a boolean")

    try:
        df_cat = load_catalog(patient_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Patient catalog not found")
    row_match = df_cat[df_cat["Filename"] == filename]
    if row_match.empty:
        raise HTTPException(status_code=404, detail=f"Clip {filename} not found in catalog")

    context = None
    if body["identified"]:
        z_scale = body.get("z_scale", "per_clip")
        if z_scale not in {"per_clip", "patient_wide"}:
            raise HTTPException(status_code=400, detail="Invalid z_scale")

        context = {"z_scale": z_scale}
        for key in ("ll_z_threshold", "desai_z_threshold"):
            try:
                context[key] = float(body[key])
            except (KeyError, TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"'{key}' must be numeric")
        for key in ("ll_spikes_visible", "desai_spikes_visible"):
            value = body.get(key)
            if not isinstance(value, bool):
                raise HTTPException(status_code=400, detail=f"'{key}' must be a boolean")
            context[key] = value

    original_index = int(row_match.iloc[0]["original_index"])
    try:
        bookmark = spike_store.set_identified(
            patient_id,
            original_index,
            filename,
            body["identified"],
            context,
        )
    except OSError as exc:
        logger.exception("Failed to save Net Reorg spike bookmark")
        raise HTTPException(status_code=500, detail=f"Failed to save spike bookmark: {exc}")

    return {
        "ok": True,
        "spike_bookmarked": body["identified"],
        "bookmark": bookmark,
    }


@router.get("/api/net-reorg/patient/{patient_id}/session/{session_id}/plot/raw")
async def net_reorg_session_plot(
    patient_id: str,
    session_id: int,
    thumbnail: int = Query(default=0),
    ecog_repo = Depends(get_ecog_repo),
):
    """Serve raw ECoG plot thumbnail for the given session_id, utilizing the shared cache directory."""
    if thumbnail == 1:
        try:
            return Response(content=patient_session_thumbnail(ecog_repo, patient_id, session_id), media_type="image/png")
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    catalog_path, dat_folder = ecog_repo.get_catalog_and_dat_folder(patient_id)
    if catalog_path is None or not os.path.isfile(catalog_path):
        raise HTTPException(status_code=404, detail="Patient not found")
        
    sessions = list_available_sessions(str(catalog_path), str(dat_folder))
    indices = {s["index"] for s in sessions}
    if session_id not in indices:
        raise HTTPException(status_code=404, detail="Session not found or raw dat missing")
        
    raw = load_ecog_as_mne_raw(str(catalog_path), str(dat_folder), session_index=session_id)
    
    raise HTTPException(status_code=404, detail="Plot must request thumbnail=1")

@router.get("/api/net-reorg/patient/{patient_id}/clip/{filename}/data")
async def api_clip_data(
    patient_id: str,
    filename: str,
    ll_dur: float = Query(default=0.04),
):
    """Return raw and stim-blanked ECoG signal data for a given clip."""
    # LL_DUR_EXPLORE — validate against the fixed temporary storage mapping.
    try:
        ll_dir = get_linelength_dir(patient_id, ll_dur)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        df_cat = load_catalog(patient_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Patient catalog not found")
        
    row_match = df_cat[df_cat["Filename"] == filename]
    if row_match.empty:
        raise HTTPException(status_code=404, detail=f"Clip {filename} not found in catalog")
        
    row = row_match.iloc[0]
    fs = float(row["Sampling rate"])
    
    try:
        # Load raw data dictionary
        data_dict_raw = build_data_dict(patient_id, row)
        T, n_chan = data_dict_raw["signal"].shape
        
        # Clone and apply stim blanking in-memory
        data_dict_blanked = copy.deepcopy(data_dict_raw)
        
        _reload_stim_config()
        
        logger.info(f"DEBUG: Reloaded STIM_PAD_SAMPLE_SEC = {rns_net_reorg.config.STIM_PAD_SAMPLE_SEC}")
        
        detect_dict = nan_hold_sample(
            data_dict_blanked, 
            hold_sample=rns_net_reorg.config.STIM_HOLD_SAMPLE, 
            pad_sample=stim_pad_samples(fs)
        )
        
        # Extract stim segments from saved Summary.Stim_Detect if available
        segments = _stim_segments_for_clip(patient_id, filename, detect_dict)
                    
        # Construct time array
        times = (np.arange(T) / fs).tolist()

        has_wavelet = _has_wavelet_file(patient_id, filename)
        has_plv = _has_plv_file(patient_id, filename)
        
        # Check and load Step 3a Line-Length if it exists
        # LL_DUR_EXPLORE — LineLength and SpikeTimes come from one matched folder.
        ll_path = ll_dir / f"LineLength.{patient_id}.{filename}.npz"
        has_line_length = False
        ll_signals = None
        ll_times = None
        
        if ll_path.is_file():
            try:
                with np.load(str(ll_path), allow_pickle=True) as ll_npz:
                    ll_signals = np.array(ll_npz["signal"])
                    stored_ll_dur = float(
                        np.asarray(ll_npz["kernel"][()]["duration"]).flat[0]
                    )
                    if not np.isclose(stored_ll_dur, ll_dur):
                        raise ValueError(
                            f"stored duration {stored_ll_dur} does not match {ll_dur}"
                        )
                    T_dec = ll_signals.shape[0]
                    ll_sample = ll_npz["sample"][()]
                    ll_timestamps = np.asarray(ll_sample["timestamp"], dtype=float)
                    if len(ll_timestamps) != T_dec:
                        raise ValueError("LineLength signal/timestamp lengths do not match")
                    ll_times = (ll_timestamps - ll_timestamps[0]).tolist()
                    has_line_length = True
            except Exception as e:
                logger.warning(f"Failed to load Line-Length npz for clip {filename}: {e}")
                pass

        # Check and load Step 3c SpikeTimes if it exists
        spk_path = ll_dir / f"SpikeTimes.{patient_id}.{filename}.npz"
        has_spikes = False
        spikes_dict = {}  # channel_idx -> threshold_str -> list of spike times
        
        if spk_path.is_file():
            try:
                with np.load(str(spk_path), allow_pickle=True) as spk_npz:
                    spk_signal = spk_npz["signal"]  # shape: [20 thresholds x 1 kernel x 4 channels]
                    stored_spk_dur = float(
                        np.asarray(spk_npz["kernel"][()]["duration"]).flat[0]
                    )
                    if not np.isclose(stored_spk_dur, ll_dur):
                        raise ValueError(
                            f"stored duration {stored_spk_dur} does not match {ll_dur}"
                        )
                    thresholds = spk_npz["threshold"][()]["name"] if "threshold" in spk_npz else list(range(1, 21))
                    for ch in range(n_chan):
                        spikes_dict[ch] = {}
                        for thr_idx, thr_val in enumerate(thresholds):
                            thr_str = str(thr_val)
                            ch_spikes = spk_signal[thr_idx, 0, ch]
                            if isinstance(ch_spikes, (np.ndarray, list)):
                                spikes_dict[ch][thr_str] = [float(t) for t in ch_spikes]
                            else:
                                spikes_dict[ch][thr_str] = []
                    has_spikes = True
            except Exception as e:
                logger.warning(f"Failed to load SpikeTimes npz for clip {filename}: {e}")
                pass

        # Check and load Step 3b Desai NPSpkDetect if it exists
        desai_path = PATIENTS_DIR / str(patient_id) / "rns_net_reorg" / "npspkdetect" / f"NPSpkDetect.{patient_id}.{filename}.npz"
        has_desai_spikes = False
        desai_spikes_dict = {}  # channel_idx -> threshold_str -> list of spike times (onsets)
        
        if desai_path.is_file():
            try:
                with np.load(str(desai_path), allow_pickle=True) as desai_npz:
                    desai_signal = desai_npz["signal"]  # shape: [T x 39 thresholds x 4 channels] (bool)
                    desai_thresholds = desai_npz["kernel"][()]["threshold"] if "kernel" in desai_npz else []
                    for ch in range(n_chan):
                        desai_spikes_dict[ch] = {}
                        for thr_idx, thr_val in enumerate(desai_thresholds):
                            thr_str = f"{float(thr_val):.1f}"
                            thr_binary = desai_signal[:, thr_idx, ch]
                            # Find indices where it goes from False to True
                            thr_binary_prepended = np.concatenate(([False], thr_binary))
                            crossings = np.flatnonzero(np.diff(thr_binary_prepended.astype(int)) > 0)
                            desai_spikes_dict[ch][thr_str] = (crossings / fs).tolist()
                    has_desai_spikes = True
            except Exception as e:
                logger.warning(f"Failed to load Desai NPSpkDetect npz for clip {filename}: {e}")
                pass

        # PATIENT_WIDE_EXPLORE — on-the-fly patient-wide Z spikes (no NPZ writes)
        spikes_patient_wide = None
        desai_spikes_patient_wide = None
        has_spikes_patient_wide = False
        has_desai_spikes_patient_wide = False
        try:
            from rns_net_reorg.preproc.patient_wide_spikes import (
                build_patient_wide_desai_spikes,
                build_patient_wide_ll_spikes,
            )

            if has_line_length:
                # LL_DUR_EXPLORE — patient-wide stars follow the selected LL window.
                spikes_patient_wide = build_patient_wide_ll_spikes(
                    patient_id, filename, ll_dur
                )
                has_spikes_patient_wide = spikes_patient_wide is not None
            desai_spikes_patient_wide = build_patient_wide_desai_spikes(
                patient_id, filename, data_dict_raw
            )
            has_desai_spikes_patient_wide = desai_spikes_patient_wide is not None
        except Exception as e:
            logger.warning(f"PATIENT_WIDE_EXPLORE failed for clip {filename}: {e}")
        
        channels = []
        labels = data_dict_raw["channel"]["label"]
        for ch in range(n_chan):
            # Replace NaNs in raw/blanked with None so it translates to JSON nulls (Plotly handles nulls as gaps/NaNs)
            raw_vals = [None if np.isnan(v) else float(v) for v in data_dict_raw["signal"][:, ch]]
            blanked_vals = [None if np.isnan(v) else float(v) for v in data_dict_blanked["signal"][:, ch]]
            
            ch_dict = {
                "name": str(labels[ch]),
                "raw": raw_vals,
                "blanked": blanked_vals
            }
            
            if has_line_length and ll_signals is not None:
                ll_vals = ll_signals[:, 0, ch]
                ch_dict["line_length"] = [None if np.isnan(v) else float(v) for v in ll_vals]
            else:
                ch_dict["line_length"] = None
                
            if has_spikes:
                ch_dict["spikes"] = spikes_dict.get(ch, {})
            else:
                ch_dict["spikes"] = None
                
            if has_desai_spikes:
                ch_dict["desai_spikes"] = desai_spikes_dict.get(ch, {})
            else:
                ch_dict["desai_spikes"] = None

            # PATIENT_WIDE_EXPLORE
            if has_spikes_patient_wide and spikes_patient_wide is not None:
                ch_dict["spikes_patient_wide"] = spikes_patient_wide.get(ch, {})
            else:
                ch_dict["spikes_patient_wide"] = None

            if has_desai_spikes_patient_wide and desai_spikes_patient_wide is not None:
                ch_dict["desai_spikes_patient_wide"] = desai_spikes_patient_wide.get(ch, {})
            else:
                ch_dict["desai_spikes_patient_wide"] = None
                
            channels.append(ch_dict)
            
        return JSONResponse(
            content={
                "filename": filename,
                "fs": fs,
                "times": times,
                "channels": channels,
                "segments": segments,
                "has_line_length": has_line_length,
                "has_spikes": has_spikes,
                "has_desai_spikes": has_desai_spikes,
                "has_spikes_patient_wide": has_spikes_patient_wide,
                "has_desai_spikes_patient_wide": has_desai_spikes_patient_wide,
                "has_wavelet": has_wavelet,
                "has_plv": has_plv,
                "line_length_times": ll_times,
                # LL_DUR_EXPLORE
                "ll_dur": ll_dur,
            },
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"
            }
        )
    except Exception as e:
        logger.exception("Failed to load clip data")
        raise HTTPException(status_code=500, detail=f"Failed to load clip data: {e}")


@router.get("/api/net-reorg/patient/{patient_id}/clip/{filename}/plv")
async def api_clip_plv(
    patient_id: str,
    filename: str,
    epoch: str = Query(default="pre_trigger"),
    despiked: bool = Query(default=False),
):
    """Return Step 5 per-clip PLV for the dedicated PLV modal."""
    epoch_tag = _normalize_plv_epoch(epoch)
    empty = {
        "filename": filename,
        "has_plv": False,
        "epoch": epoch_tag,
        "despiked": bool(despiked),
        "freqs": [],
        "pair_labels": [],
        "channel_labels": [],
        "plv": [],
        "epoch_sec": None,
        "n_samples": None,
        "fs_output": None,
        "masked_fraction_channel": [],
        "masked_fraction_pair": [],
        "message": (
            "No PLV NPZ found for this clip/epoch. "
            "Run scripts/008_extract_plv.py."
        ),
    }

    # Validate the clip exists in the Scheduled catalog.
    _catalog_row(patient_id, filename)
    path = plv_clip_path(patient_id, filename, epoch_tag, despiked=bool(despiked))
    if not path.is_file():
        return JSONResponse(
            content=empty,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    try:
        with np.load(str(path), allow_pickle=False) as npz:
            signal = np.asarray(npz["signal"], dtype=float)
            freqs = np.asarray(npz["freqs"], dtype=float)
            pair_labels = np.asarray(npz["pair_label"]).astype(str)
            channel_labels = np.asarray(npz["channel_label"]).astype(str)
            epoch_sec = float(np.asarray(npz["epoch_sec"]).flat[0])
            n_samples = int(np.asarray(npz["n_samples"]).flat[0])
            fs_output = float(np.asarray(npz["fs_output"]).flat[0])
            masked_channel = np.asarray(
                npz["masked_fraction_channel"], dtype=float
            )
            masked_pair = np.asarray(npz["masked_fraction_pair"], dtype=float)
            stored_epoch = str(np.asarray(npz["epoch"]).flat[0])
            stored_despiked = bool(np.asarray(npz["despiked"]).flat[0])

        if signal.ndim != 2 or signal.shape != (freqs.size, 6):
            raise ValueError(
                f"PLV signal must have shape [n_freq, 6], got {signal.shape}"
            )
        if freqs.size != 25:
            raise ValueError(f"expected 25 frequencies, got {freqs.size}")
        if pair_labels.shape != (6,) or channel_labels.shape != (4,):
            raise ValueError("pair/channel label axes are malformed")
        if masked_channel.shape != (4,) or masked_pair.shape != (6,):
            raise ValueError("masked-fraction axes are malformed")
        if stored_epoch != epoch_tag:
            raise ValueError(
                f"stored epoch {stored_epoch!r} does not match request {epoch_tag!r}"
            )
        if stored_despiked != bool(despiked):
            raise ValueError("stored despiked flag does not match request")
        finite = signal[np.isfinite(signal)]
        if finite.size and (finite.min() < -1e-9 or finite.max() > 1.0 + 1e-9):
            raise ValueError("PLV values are outside the expected [0, 1] range")

        return JSONResponse(
            content={
                "filename": filename,
                "has_plv": True,
                "epoch": epoch_tag,
                "despiked": bool(despiked),
                "freqs": freqs.tolist(),
                "pair_labels": pair_labels.tolist(),
                "channel_labels": channel_labels.tolist(),
                "plv": _json_float_matrix(signal),
                "epoch_sec": None if not np.isfinite(epoch_sec) else float(epoch_sec),
                "n_samples": int(n_samples),
                "fs_output": float(fs_output),
                "masked_fraction_channel": _json_float_list(masked_channel),
                "masked_fraction_pair": _json_float_list(masked_pair),
                "message": None,
            },
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )
    except Exception as e:
        logger.warning("Failed to load PLV NPZ for %s: %s", filename, e)
        empty["message"] = f"Failed to load PLV NPZ: {e}"
        return JSONResponse(
            content=empty,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )


@router.get("/api/net-reorg/patient/{patient_id}/clip/{filename}/wavelet")
async def api_clip_wavelet(patient_id: str, filename: str):
    """Return Step 4 Morlet magnitude heatmaps for the spectrogram modal."""
    empty = {
        "filename": filename,
        "has_wavelet": False,
        "times": [],
        "freqs": [],
        "channels": [],
        "segments": [],
        "fs_output": None,
        "fs": None,
        "message": (
            "No Wavelet NPZ found for this clip. "
            "Run scripts/007_extract_wavelets.py or switch to Raw STFT."
        ),
    }
    path = _wavelet_path(patient_id, filename)
    if not path.is_file():
        return JSONResponse(
            content=empty,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    try:
        row = _catalog_row(patient_id, filename)
        fs = float(row["Sampling rate"])
        with np.load(str(path), allow_pickle=True) as npz:
            signal = np.asarray(npz["signal"])
            sample = npz["sample"][()]
            wavelet_meta = npz["wavelet"][()]
            channel_meta = npz["channel"][()]
            timestamps = np.asarray(sample["timestamp"], dtype=float)
            freqs = np.asarray(wavelet_meta["freqs"], dtype=float)
            labels = np.asarray(channel_meta["label"]).astype(str)
            fs_output = float(np.asarray(sample["fs_output"]).flat[0])

        if signal.ndim != 3:
            raise ValueError("wavelet signal must have shape [sample, wavelet, channel]")
        n_time, n_freq, n_chan = signal.shape
        if timestamps.size != n_time or freqs.size != n_freq or labels.size != n_chan:
            raise ValueError("wavelet axes do not match signal shape")

        times = (timestamps - timestamps[0]).tolist()
        mag = np.abs(signal).astype(np.float32)
        channels = []
        for ch in range(n_chan):
            # Plotly heatmap z is [freq][time]
            channels.append(
                {
                    "name": str(labels[ch]),
                    "mag": _heatmap_matrix_to_json(mag[:, :, ch].T),
                }
            )

        segments = _stim_segments_for_clip(patient_id, filename)
        return JSONResponse(
            content={
                "filename": filename,
                "has_wavelet": True,
                "times": times,
                "freqs": freqs.tolist(),
                "channels": channels,
                "segments": segments,
                "fs_output": fs_output,
                "fs": fs,
                "message": None,
            },
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )
    except Exception as e:
        logger.warning(f"Failed to load wavelet NPZ for {filename}: {e}")
        empty["message"] = f"Failed to load Wavelet NPZ: {e}"
        return JSONResponse(
            content=empty,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )


def _compute_clip_stft(
    patient_id: str,
    filename: str,
    blank_stims: bool,
) -> dict:
    """Compute (or return cached) Raw STFT magnitude heatmaps for one clip."""
    _reload_stim_config()
    cache_key = (
        str(patient_id),
        str(filename),
        bool(blank_stims),
        rns_net_reorg.config.STIM_HOLD_SAMPLE,
        rns_net_reorg.config.STIM_PAD_SAMPLE_SEC,
    )
    cached = _STFT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    row = _catalog_row(patient_id, filename)
    fs = float(row["Sampling rate"])
    data_dict = build_data_dict(patient_id, row)
    detect_dict = None
    if blank_stims:
        data_dict = copy.deepcopy(data_dict)
        detect_dict = nan_hold_sample(
            data_dict,
            hold_sample=rns_net_reorg.config.STIM_HOLD_SAMPLE,
            pad_sample=stim_pad_samples(fs),
        )

    from scipy.signal import stft

    signal = np.asarray(data_dict["signal"], dtype=float)
    labels = np.asarray(data_dict["channel"]["label"]).astype(str)
    _n_time, n_chan = signal.shape
    nperseg = max(8, int(round(fs * _STFT_WINDOW_SEC)))
    noverlap = nperseg // 2

    channels = []
    times_out = None
    freqs_out = None
    for ch in range(n_chan):
        x = signal[:, ch]
        x = np.where(np.isfinite(x), x, 0.0)
        freqs, times, zxx = stft(
            x,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            boundary=None,
        )
        mask = (freqs >= _STFT_FREQ_LOW) & (freqs <= _STFT_FREQ_HIGH)
        freqs_sel = freqs[mask]
        mag = np.abs(zxx[mask, :]).astype(np.float32)
        if times_out is None:
            times_out = times.astype(float)
            freqs_out = freqs_sel.astype(float)
        channels.append(
            {
                "name": str(labels[ch]),
                "mag": _heatmap_matrix_to_json(mag),
            }
        )

    segments = _stim_segments_for_clip(patient_id, filename, detect_dict)
    payload = {
        "filename": filename,
        "blank_stims": bool(blank_stims),
        "times": times_out.tolist() if times_out is not None else [],
        "freqs": freqs_out.tolist() if freqs_out is not None else [],
        "channels": channels,
        "segments": segments,
        "fs": fs,
        "nperseg": nperseg,
        "noverlap": noverlap,
        "freq_low": _STFT_FREQ_LOW,
        "freq_high": _STFT_FREQ_HIGH,
        "message": None,
    }
    _STFT_CACHE[cache_key] = payload
    return payload


@router.get("/api/net-reorg/patient/{patient_id}/clip/{filename}/stft")
async def api_clip_stft(
    patient_id: str,
    filename: str,
    blank_stims: bool = Query(default=True),
):
    """Return on-demand Raw STFT magnitude heatmaps (3–96 Hz) for one clip."""
    try:
        payload = _compute_clip_stft(patient_id, filename, blank_stims)
        return JSONResponse(
            content=payload,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to compute clip STFT")
        raise HTTPException(status_code=500, detail=f"Failed to compute STFT: {e}") from e

