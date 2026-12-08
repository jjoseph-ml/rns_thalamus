import math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from fastapi import APIRouter, Request, Depends, Query, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from rns_ecog import list_available_sessions
from rns_net_reorg.io.outcome_math import RULE_SLOPE
from rns_net_reorg.io.reference_db import read_snapshot, save_np_baselines
from web_v2.fig2_significance import FIG2_DEFAULT_METHOD
from web_v2.paper_viz import (
    FIG2_DEFAULT_BASELINE,
    load_fig1d_payload,
    load_fig2_payload,
    load_fig3_payload,
    load_fig4_payload,
)
from web_v2.recording_coverage import load_coverage_payload
from web_v2.seizure_outcomes import DatabaseUnavailable, load_seizure_outcomes, save_eda_outcomes
from web_v2.dependencies import get_patient_repo, get_bookmark_repo, get_ecog_repo
from web_v2.net_reorg_status import job_status_badges
from web_v2.templating import templates

router = APIRouter()

BOOKMARK_LIST_STATUS_FILTERS = frozenset({"all", "UnVerified", "Reviewed", "Verified"})
_BOOKMARK_STATUS_CANON = frozenset({"UnVerified", "Reviewed", "Verified"})


def _normalized_bookmark_event_status(bookmark_dict):
    """Return canonical status for event bookmarks; None for session bookmarks."""
    if (bookmark_dict.get("bookmark_type") or "session").strip().lower() != "event":
        return None
    s = (bookmark_dict.get("status") or "UnVerified").strip()
    if s not in _BOOKMARK_STATUS_CANON:
        return "UnVerified"
    return s


@router.get("/", response_class=HTMLResponse)
async def index(
    request: Request,
    localization: str | None = Query(default=None),
    patient_repo = Depends(get_patient_repo),
    bookmark_repo = Depends(get_bookmark_repo),
    ecog_repo = Depends(get_ecog_repo),
):
    """Patients page: all patients from PostgreSQL/MySQL; rows without local data are greyed out."""
    ids_with_data = set(ecog_repo.list_patient_ids())
    try:
        patients = patient_repo.list_patients(ids_with_data=ids_with_data)
    except Exception:
        # Fallback to local files only if MySQL is unreachable or not configured
        patients = []
        for pid in sorted(list(ids_with_data)):
            patients.append({
                "patient_id": pid,
                "first_name": "Unknown",
                "middle_name": "",
                "last_name": f"Patient {pid}",
                "localization": None,
                "has_data": True
            })

    # Compile unique localizations from full patient list (unfiltered);
    # dual-localization patients ("A + B") contribute each part separately.
    unique_localizations = sorted({
        part.strip()
        for p in patients
        if p.get("localization") and p.get("localization").strip()
        for part in str(p["localization"]).split("+")
        if part.strip()
    })

    # Load and map bookmarks
    bookmarks = bookmark_repo.load_bookmarks()
    bookmarked_sessions_by_patient = {}
    bookmarked_event_rows_by_patient = {}
    
    for b in bookmarks:
        patient_id = str(b.get("patient_id") or "").strip()
        if not patient_id:
            continue
        session_raw = b.get("session_id")
        try:
            session_id = int(session_raw)
        except (TypeError, ValueError):
            continue
            
        bookmarked_sessions_by_patient.setdefault(patient_id, set()).add(session_id)
        if (b.get("bookmark_type") or "session").strip().lower() != "event":
            continue
            
        row = {
            "session_id": session_id,
            "channel": b.get("channel"),
            "time_sec": b.get("time_sec"),
            "z_value": b.get("z_value"),
            "ll_value": b.get("ll_value"),
            "status": b.get("status"),
            "waveform": b.get("waveform"),
            "comment": b.get("comment"),
            "created_at": b.get("created_at"),
        }
        bookmarked_event_rows_by_patient.setdefault(patient_id, []).append(row)

    n_total_patients = len(patients)

    # Filter localization (a patient matches any of its localizations, e.g. "Hippocampal + Thalamic")
    localization_filter = (localization or "").strip().lower()
    if localization_filter and localization_filter != "all":
        if localization_filter == "none":
            patients = [p for p in patients if not p.get("localization")]
        else:
            patients = [
                p for p in patients
                if localization_filter in {part.strip().lower() for part in str(p.get("localization") or "").split("+")}
            ]

    # Attach stats to patients
    for p in patients:
        pid = str(p.get("patient_id") or "")
        event_rows = bookmarked_event_rows_by_patient.get(pid, [])
        event_rows = sorted(
            event_rows,
            key=lambda r: (
                str(r.get("created_at") or ""),
                int(r.get("session_id") or 0),
                float(r.get("time_sec") or 0) if r.get("time_sec") is not None else -1.0,
            ),
            reverse=True,
        )
        p["bookmarked_event_rows"] = event_rows
        p["bookmarked_event_count"] = len(event_rows)
        p["bookmarked_sessions"] = sorted(bookmarked_sessions_by_patient.get(pid, set()))
        try:
            p["job_status"] = job_status_badges(pid)
        except Exception:
            # One unreadable patient folder must not blank the directory.
            p["job_status"] = []

    return templates.TemplateResponse(
        request=request,
        name="patient_list.html",
        context={
            "patients": patients,
            "localization_filter": localization_filter,
            "unique_localizations": unique_localizations,
            "n_shown_patients": len(patients),
            "n_total_patients": n_total_patients
        }
    )


@router.get("/bookmarks", response_class=HTMLResponse)
async def bookmarks_list_page(
    request: Request,
    status: str = Query(default="all"),
    bookmark_repo = Depends(get_bookmark_repo)
):
    """List all bookmarked sessions with links to line length page."""
    bookmarks = bookmark_repo.load_bookmarks()
    bookmarks = sorted(bookmarks, key=lambda b: b.get("created_at") or "", reverse=True)
    
    status_filter = status.strip()
    if status_filter not in BOOKMARK_LIST_STATUS_FILTERS:
        status_filter = "all"
        
    if status_filter != "all":
        bookmarks = [
            b for b in bookmarks
            if _normalized_bookmark_event_status(b) == status_filter
        ]
        
    return templates.TemplateResponse(
        request=request,
        name="bookmarks_list.html",
        context={
            "bookmarks": bookmarks,
            "status_filter": status_filter,
        }
    )


@router.get("/patient/{patient_id}")
async def patient_sessions(patient_id: str, request: Request):
    """Redirect to thumbnails view (session table view removed)."""
    query_params = str(request.query_params)
    url = f"/patient/{patient_id}/sessions/thumbnails"
    if query_params:
        url += f"?{query_params}"
    return RedirectResponse(url)


@router.get("/patient/{patient_id}/sessions/thumbnails", response_class=HTMLResponse)
async def patient_sessions_thumbnails(
    request: Request,
    patient_id: str,
    trigger_type: str = Query(default=""),
    with_stimulation: str = Query(default="0"),
    hvlt_only: str = Query(default="0"),
    filename: str = Query(default=""),
    page: int = Query(default=1),
    per_page: int = Query(default=25),
    patient_repo = Depends(get_patient_repo),
    ecog_repo = Depends(get_ecog_repo),
):
    """Session list as raw ECoG thumbnails (5 per row)."""
    catalog_path, dat_folder = ecog_repo.get_catalog_and_dat_folder(patient_id)
    if catalog_path is None or not catalog_path.is_file():
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found")
        
    sessions = list_available_sessions(str(catalog_path), str(dat_folder))

    trigger_types = sorted(
        set(s.get("trigger") for s in sessions if s.get("trigger") not in (None, "nan"))
    )
    if trigger_type:
        sessions = [s for s in sessions if s.get("trigger") == trigger_type]

    stim_session_ids = {
        sid for (pid, sid) in ecog_repo.load_stim_session_ids() if pid == str(patient_id)
    }
    with_stimulation_filter = with_stimulation == "1"
    if with_stimulation_filter:
        sessions = [s for s in sessions if s["index"] in stim_session_ids]

    filename_filter = (filename or "").strip()
    if filename_filter:
        sessions = [s for s in sessions if filename_filter in (s.get("filename") or "")]

    hvlt_dates = ecog_repo.get_hvlt_dates(patient_id)
    hvlt_only_filter = hvlt_only == "1"

    central_tz = ZoneInfo("America/Chicago")
    for s in sessions:
        ts = s.get("timestamp")
        if not ts or str(ts).strip().lower() in ("", "nan"):
            s["timestamp_central"] = "—"
            s["date_central"] = None
            continue
        try:
            dt_utc = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            if dt_utc.tzinfo is None:
                dt_utc = dt_utc.replace(tzinfo=timezone.utc)
            dt_central = dt_utc.astimezone(central_tz)
            s["timestamp_central"] = dt_central.strftime("%b %d, %Y %H:%M:%S")
            s["date_central"] = dt_central.strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            s["timestamp_central"] = "—"
            s["date_central"] = None

    if hvlt_only_filter:
        sessions = [s for s in sessions if s.get("date_central") in hvlt_dates]

    # Pagination
    per_page_options = [10, 25, 50, 100]
    if per_page not in per_page_options:
        per_page = 25
        
    total_sessions = len(sessions)
    total_pages = max(1, (total_sessions + per_page - 1) // per_page) if total_sessions else 1
    page = min(max(1, page), total_pages)
    
    sessions = sessions[(page - 1) * per_page : page * per_page]
    show_end = min(page * per_page, total_sessions)

    # Patient record info
    try:
        patient_record = patient_repo.get_patient_by_id(patient_id)
    except Exception:
        patient_record = None
        
    if patient_record and (patient_record.get("first_name") or patient_record.get("last_name")):
        patient_name = " ".join(
            filter(None, [
                patient_record.get("first_name"),
                patient_record.get("middle_name"),
                patient_record.get("last_name"),
            ])
        ).strip()
    else:
        patient_name = None

    return templates.TemplateResponse(
        request=request,
        name="session_thumbnails.html",
        context={
            "patient_id": patient_id,
            "patient_name": patient_name,
            "patients": ecog_repo.list_patient_ids(),
            "sessions": sessions,
            "trigger_types": trigger_types,
            "trigger_type_filter": trigger_type or "",
            "with_stimulation_filter": with_stimulation_filter,
            "filename_filter": filename_filter,
            "hvlt_only_filter": hvlt_only_filter,
            "hvlt_dates": hvlt_dates,
            "stim_session_ids": stim_session_ids,
            "total_sessions": total_sessions,
            "page": page,
            "per_page": per_page,
            "total_pages": total_pages,
            "per_page_options": per_page_options,
            "show_end": show_end,
        }
    )


@router.get("/patient/{patient_id}/session/{session_id}/line-length", response_class=HTMLResponse)
async def session_plot_line_length_page(
    request: Request,
    patient_id: str,
    session_id: int,
    channel: str = Query(default=""),
    source: str = Query(default=""),
    max_z_time: str = Query(default=None),
    bookmark_repo = Depends(get_bookmark_repo),
    ecog_repo = Depends(get_ecog_repo),
):
    """Interactive Plotly line length page (full session)."""
    session = ecog_repo.get_session_info(patient_id, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found or .dat missing")
        
    bookmarks = bookmark_repo.load_bookmarks()
    bookmark = next((b for b in bookmarks if str(b.get("patient_id")) == str(patient_id) and int(b.get("session_id", -1)) == int(session_id) and (b.get("bookmark_type") or "session").strip().lower() == "session"), None)
    
    try:
        highlight_time = float(max_z_time) if max_z_time is not None else None
    except (TypeError, ValueError):
        highlight_time = None
        
    return templates.TemplateResponse(
        request=request,
        name="line_length_plotly.html",
        context={
            "patient_id": patient_id,
            "session_id": session_id,
            "session": session,
            "bookmark": bookmark,
            "highlight_channel": channel.strip(),
            "highlight_time": highlight_time,
            "highlight_source": source.strip().lower(),
        }
    )


@router.get("/iea-detection", response_class=HTMLResponse)
async def iea_detection_page(
    request: Request,
    patient_id: str = Query(default=""),
    ecog_repo = Depends(get_ecog_repo)
):
    """IEA detection page: select patient and window, run detection, show Base LL / Max LL table."""
    patients = ecog_repo.list_patient_ids()
    selected_patient_id = patient_id.strip() if patient_id.strip() in patients else ""
    return templates.TemplateResponse(
        request=request,
        name="iea_detection.html",
        context={
            "patients": patients,
            "selected_patient_id": selected_patient_id,
        }
    )


@router.get("/iea-detection-global", response_class=HTMLResponse)
async def iea_detection_global_page(
    request: Request,
    ecog_repo = Depends(get_ecog_repo)
):
    """Global cohort-level IEA detection page."""
    patients = ecog_repo.list_patient_ids()
    return templates.TemplateResponse(
        request=request,
        name="iea_detection_global.html",
        context={"patients": patients}
    )


@router.get("/paper_viz", response_class=HTMLResponse)
async def paper_viz_page(request: Request):
    """Khambati 2021 publication plots from current pipeline artifacts."""
    return templates.TemplateResponse(
        request=request,
        name="paper_viz.html",
        context={},
    )


@router.get("/api/paper_viz/fig1d")
async def paper_viz_fig1d():
    """Fig 1D analog: 6/12/18-month panels from the np_reference table in state.sqlite3."""
    try:
        return JSONResponse(load_fig1d_payload())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/paper_viz/fig2")
async def paper_viz_fig2(request: Request):
    """Khambati Fig 2 layout analog from pre-trigger PLV NPZs (thalamic cohort)."""
    try:
        horizon = int(request.query_params.get("horizon", "12"))
        fill_raw = request.query_params.get("fill", "0")
        fill_aliases = {"0": "off", "1": "ma", "ma": "ma", "line": "line", "locf": "locf", "off": "off"}
        if fill_raw not in fill_aliases:
            raise ValueError("Fig 2 fill must be 0, 1, ma, line, or locf")
        return JSONResponse(
            load_fig2_payload(
                horizon_months=horizon,
                fill_mode=fill_aliases[fill_raw],
                method=request.query_params.get("method", FIG2_DEFAULT_METHOD),
                baseline=request.query_params.get("baseline", FIG2_DEFAULT_BASELINE),
            )
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except TypeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/paper_viz/fig3")
async def paper_viz_fig3(horizon_months: int = Query(default=12)):
    """Khambati Fig 3 analog from Step 8 Binomial_Prediction_Horizon pickle."""
    try:
        return JSONResponse(load_fig3_payload(horizon_months=horizon_months))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/paper_viz/fig4")
async def paper_viz_fig4(patient_id: str | None = Query(default=None)):
    """Khambati Fig 4 analog from Step 7 Daily_NTF_Clinical + Poisson GLM pickles."""
    try:
        return JSONResponse(load_fig4_payload(patient_id=patient_id))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/eda", response_class=HTMLResponse)
async def eda_page(request: Request):
    """Exploratory plots from catalogs and implant dates."""
    return templates.TemplateResponse(
        request=request,
        name="eda.html",
        context={},
    )


@router.get("/api/eda/recording-gaps")
async def eda_recording_gaps(trigger: list[str] | None = Query(default=None)):
    """Thalamic recording coverage and gaps, implant-relative days."""
    try:
        return JSONResponse(load_coverage_payload(trigger_types=trigger))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/eda/seizure-outcomes")
def eda_seizure_outcomes():
    """Seizure-outcome data and reference-vs-MySQL implant-date mismatches."""
    try:
        payload, mismatches = load_seizure_outcomes()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Required local input is missing") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatabaseUnavailable as exc:
        raise HTTPException(status_code=503, detail="Database is unavailable") from exc
    return JSONResponse({**payload, "implant_mismatches": mismatches}, headers={"Cache-Control": "no-store"})


@router.post("/api/eda/seizure-outcomes/pct-changes")
def eda_save_pct_changes():
    """Write EDA fit rates and computed baselines to np_reference. Does not write percent or responder columns."""
    try:
        result = save_eda_outcomes()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Required local input is missing") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatabaseUnavailable as exc:
        raise HTTPException(status_code=503, detail="Database is unavailable") from exc
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


def _json_ref_value(value):
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if not math.isfinite(value):
            return "inf" if value > 0 else "-inf"
    return value


NP_REFERENCE_DISPLAY_COLUMNS = [
    ("patient_id", "ID"),
    ("date_first_implant", "Implant date"),
    ("baseline", "Baseline"),
    ("fit_6mo", "Fit 6mo"),
    ("fit_12mo", "Fit 12mo"),
    ("fit_18mo", "Fit 18mo"),
    ("pct_change_6mo", "% 6mo"),
    ("pct_change_12mo", "% 12mo"),
    ("pct_change_18mo", "% 18mo"),
    ("responder_6mo", "Resp 6mo"),
    ("responder_12mo", "Resp 12mo"),
    ("responder_18mo", "Resp 18mo"),
    ("responder_override", "Override"),
    ("implant_location", "Implant loc"),
    ("localization", "Localization"),
]


@router.get("/api/np-reference")
def np_reference():
    """np_reference rows, short display headers, cohort id order."""
    try:
        reference, _notes = read_snapshot()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Required local input is missing") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    rows = sorted(
        reference,
        key=lambda row: (len((row.get("patient_id") or "")), row.get("patient_id") or ""),
    )
    return JSONResponse(
        {
            "rule": next((row["responder_rule"] for row in reference if row.get("responder_rule")), RULE_SLOPE),
            "columns": [{"key": sql, "header": header} for sql, header in NP_REFERENCE_DISPLAY_COLUMNS],
            "rows": [
                {sql: _json_ref_value(row.get(sql)) for sql, _ in NP_REFERENCE_DISPLAY_COLUMNS}
                for row in rows
            ],
        },
        headers={"Cache-Control": "no-store"},
    )


@router.post("/api/np-reference/baselines")
def np_save_baselines_route(payload: dict):
    """Merge newly typed baselines and responder overrides, then recompute percent change and labels for the whole table."""
    try:
        result = {
            "updated": save_np_baselines(
                payload.get("baselines") or [],
                rule=payload.get("rule") or RULE_SLOPE,
                overrides=payload.get("overrides") or [],
            )
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Required local input is missing") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result, headers={"Cache-Control": "no-store"})




