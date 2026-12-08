import os
import json
import logging
from io import BytesIO
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, Depends, Query, HTTPException, Request
from fastapi.responses import JSONResponse, FileResponse, Response, StreamingResponse

from rns_ecog import (
    list_available_sessions,
    load_ecog_as_mne_raw,
    detect_stim_segments,
    compute_line_length,
    plot_psd_to_png_bytes,
)
from rns_ecog.core import (
    compute_rolling_z,
    compute_z_whole_duration,
)
from web_v2.config import Config
from web_v2.dependencies import get_bookmark_repo, get_ecog_repo
from web_v2 import iea_analysis
from web_v2.iea_analysis import IEADataNotFound, IEA_Z_HISTOGRAM_BIN_EDGES
from web_v2.repositories.sqlite_bookmark import normalize_time_sec
from web_v2.thumbnails import patient_session_thumbnail

logger = logging.getLogger("web_v2.router.api")
router = APIRouter()

def _stims_path(patient_repo, patient_id, session_id):
    """Return path to metadata/stims/<session_id>.json for this patient, or None if patient not found."""
    folder = patient_repo.get_patient_folder(patient_id)
    if folder is None:
        return None
    return os.path.join(folder, "metadata", "stims", f"{session_id}.json")


# --- ROUTE HANDLERS ---

@router.get("/status")
async def get_status():
    return {"status": "ok", "app": "web_v2"}


@router.get("/iea-detection/trigger-types")
async def iea_detection_trigger_types(
    patient_id: str = Query(...),
    ecog_repo = Depends(get_ecog_repo),
):
    """Return list of trigger types for a patient (for IEA detection filter dropdown)."""
    try:
        return iea_analysis.trigger_types(ecog_repo, patient_id)
    except IEADataNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/iea-detection/run")
async def iea_detection_run(
    patient_id: str = Query(...),
    window_sec: float = Query(default=0.04),
    exclude_stim: bool = Query(default=False),
    trigger_type: str = Query(default=""),
    ecog_repo = Depends(get_ecog_repo),
    bookmark_repo = Depends(get_bookmark_repo),
):
    """Run line length + baseline for all sessions of a patient; return JSON."""
    try:
        return iea_analysis.run_detection(
            ecog_repo, bookmark_repo, patient_id,
            window_sec=window_sec, exclude_stim=exclude_stim, trigger_type=trigger_type,
        )
    except IEADataNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/iea-detection/z-histogram")
async def iea_detection_z_histogram(
    patient_id: str = Query(...),
    window_sec: float = Query(default=0.04),
    z_window_sec: float = Query(default=0),
    exclude_stim: bool = Query(default=False),
    trigger_type: str = Query(default=""),
    ecog_repo = Depends(get_ecog_repo),
):
    """Return binned histogram of all z(t) for the patient."""
    return iea_analysis.z_histogram(
        ecog_repo, patient_id, window_sec=window_sec, z_window_sec=z_window_sec,
        exclude_stim=exclude_stim, trigger_type=trigger_type,
    )


@router.get("/iea-detection-global/run")
async def iea_detection_global_run(
    patient_id: str = Query(...),
    window_sec: float = Query(default=0.04),
    exclude_stim: bool = Query(default=False),
    trigger_type: str = Query(default=""),
    ecog_repo = Depends(get_ecog_repo),
):
    """Run IEA with global (whole-patient) baseline: Phase 1 compute global mean/std, Phase 2 per-session z."""
    try:
        return iea_analysis.run_global_detection(
            ecog_repo, patient_id,
            window_sec=window_sec, exclude_stim=exclude_stim, trigger_type=trigger_type,
        )
    except IEADataNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/patient/{patient_id}/session/{session_id}/bookmark")
async def get_session_bookmark(
    patient_id: str,
    session_id: int,
    bookmark_type: str = Query(default="session"),
    channel: str = Query(default=""),
    time_sec: float = Query(default=None),
    bookmark_repo = Depends(get_bookmark_repo),
):
    """GET bookmark state or list for this session."""
    b_type = bookmark_type.strip().lower()

    if b_type == "event_list":
        out = []
        for b in bookmark_repo.load_bookmarks():
            if (b.get("bookmark_type") or "session").strip().lower() != "event":
                continue
            if str(b.get("patient_id")) != str(patient_id) or int(b.get("session_id", -1)) != int(session_id):
                continue
            out.append({
                "channel": b.get("channel"),
                "time_sec": b.get("time_sec"),
                "comment": b.get("comment") or "",
                "created_at": b.get("created_at"),
                "status": b.get("status") or "UnVerified",
                "waveform": b.get("waveform") or "",
            })
        out.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
        return {"ok": True, "events": out}

    if b_type == "event":
        if not channel or time_sec is None:
            return {"bookmarked": False, "comment": None, "created_at": None, "status": None, "waveform": None}
        b = bookmark_repo.get_bookmark("event", patient_id, session_id, channel, time_sec)
        if b is not None:
            return {
                "bookmarked": True,
                "comment": b.get("comment") or "",
                "created_at": b.get("created_at"),
                "status": b.get("status") or "UnVerified",
                "waveform": b.get("waveform") or "",
            }
        return {"bookmarked": False, "comment": None, "created_at": None, "status": None, "waveform": None}

    # Default: session-level
    b = bookmark_repo.get_bookmark("session", patient_id, session_id)
    if b is not None:
        return {
            "bookmarked": True,
            "comment": b.get("comment") or "",
            "created_at": b.get("created_at"),
        }
    return {"bookmarked": False, "comment": None, "created_at": None}


@router.post("/patient/{patient_id}/session/{session_id}/bookmark")
async def save_session_bookmark(
    patient_id: str,
    session_id: int,
    request: Request,
    bookmark_repo = Depends(get_bookmark_repo),
):
    """POST: save/update or remove bookmark."""
    body = await request.json()
    bookmark_type = (body.get("bookmark_type") or "session").strip().lower()
    if bookmark_type not in ("session", "event"):
        bookmark_type = "session"

    if body.get("remove"):
        if bookmark_type == "event":
            channel = (body.get("channel") or "").strip()
            tsec = normalize_time_sec(body.get("time_sec"))
            if not channel or tsec is None:
                raise HTTPException(status_code=400, detail="Event remove requires channel and time_sec")
            bookmark_repo.delete_bookmark("event", patient_id, session_id, channel, tsec)
        else:
            bookmark_repo.delete_bookmark("session", patient_id, session_id)
        return {"ok": True, "bookmarked": False}

    comment = (body.get("comment") or "").strip()
    now = datetime.now(timezone.utc).isoformat()
    entry = {
        "bookmark_type": bookmark_type,
        "patient_id": patient_id,
        "session_id": session_id,
        "comment": comment,
        "created_at": now,
    }

    if bookmark_type == "event":
        channel = (body.get("channel") or "").strip()
        tsec = normalize_time_sec(body.get("time_sec"))
        if not channel or tsec is None:
            raise HTTPException(status_code=400, detail="Event bookmark requires channel and time_sec")
        status = (body.get("status") or "").strip()
        waveform = (body.get("waveform") or "").strip()
        if status not in {"UnVerified", "Reviewed", "Verified"}:
            status = "UnVerified"
        if waveform not in {"Epileptiform", "Artifacts"}:
            waveform = ""
        entry.update({
            "channel": channel,
            "time_sec": tsec,
            "status": status,
            "waveform": waveform,
        })
        for k in ("z_value", "ll_value", "threshold", "ll_window_sec"):
            if body.get(k) is not None:
                try:
                    entry[k] = float(body.get(k))
                except (TypeError, ValueError):
                    pass

    saved = bookmark_repo.upsert_bookmark(entry)
    return {
        "ok": True,
        "bookmarked": True,
        "comment": saved["comment"],
        "created_at": saved["created_at"],
        "status": saved.get("status") if bookmark_type == "event" else None,
        "waveform": saved.get("waveform") if bookmark_type == "event" else None,
    }


@router.get("/patient/{patient_id}/session/{session_id}/stims/detect")
async def stims_detect(
    patient_id: str,
    session_id: int,
    ecog_repo = Depends(get_ecog_repo),
):
    """Run stim detection on session raw data; return JSON { segments, summary }."""
    catalog_path, dat_folder = ecog_repo.get_catalog_and_dat_folder(patient_id)
    if catalog_path is None or not os.path.isfile(catalog_path):
        raise HTTPException(status_code=404, detail="Patient not found")
        
    sessions = list_available_sessions(str(catalog_path), str(dat_folder))
    if session_id not in {s["index"] for s in sessions}:
        raise HTTPException(status_code=404, detail="Session not found or raw dat missing")
        
    raw = load_ecog_as_mne_raw(str(catalog_path), str(dat_folder), session_index=session_id)
    result = detect_stim_segments(raw)
    return result


@router.post("/patient/{patient_id}/session/{session_id}/stims/save")
async def stims_save(
    patient_id: str,
    session_id: int,
    request: Request,
    ecog_repo = Depends(get_ecog_repo),
):
    """Save stim segments to metadata/stims/<session_id>.json."""
    catalog_path, dat_folder = ecog_repo.get_catalog_and_dat_folder(patient_id)
    if catalog_path is None or not os.path.isfile(catalog_path):
        raise HTTPException(status_code=404, detail="Patient not found")
        
    sessions = list_available_sessions(str(catalog_path), str(dat_folder))
    if session_id not in {s["index"] for s in sessions}:
        raise HTTPException(status_code=404, detail="Session not found or raw dat missing")
        
    payload = await request.json()
    if not payload or not isinstance(payload.get("segments"), list):
        raise HTTPException(status_code=400, detail="Expected JSON body with 'segments' list")
        
    # Write stims to filesystem
    path = _stims_path(ecog_repo, patient_id, session_id)
    if path is None:
        raise HTTPException(status_code=500, detail="Unable to get stim path")
        
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return {"ok": True}
    except OSError:
        raise HTTPException(status_code=500, detail="Failed to write stim file")


@router.get("/patient/{patient_id}/session/{session_id}/ecog/data")
async def session_ecog_data(
    patient_id: str,
    session_id: int,
    max_points: int = Query(default=5000),
    ecog_repo = Depends(get_ecog_repo),
):
    """Return ECoG times and channel data as JSON for Plotly."""
    catalog_path, dat_folder = ecog_repo.get_catalog_and_dat_folder(patient_id)
    if catalog_path is None or not os.path.isfile(catalog_path):
        raise HTTPException(status_code=404, detail="Patient not found")
        
    sessions = list_available_sessions(str(catalog_path), str(dat_folder))
    if session_id not in {s["index"] for s in sessions}:
        raise HTTPException(status_code=404, detail="Session not found or raw dat missing")
        
    # Serve from pre-built cache under patient folder when available (modal: _5000, line-length page: _0)
    if max_points in (0, 5000):
        folder = ecog_repo.get_patient_folder(patient_id)
        if folder:
            cache_path = os.path.join(folder, "cache", "session", f"{session_id}_{max_points}.json")
            if os.path.isfile(cache_path):
                return FileResponse(cache_path, media_type="application/json", headers={"X-ECoG-Source": "cache"})
                
    # Cache miss: load from .dat
    raw = load_ecog_as_mne_raw(str(catalog_path), str(dat_folder), session_index=session_id)
    data, times = raw.get_data(return_times=True)
    if max_points == 0:
        pass
    else:
        max_points = max(100, min(max_points, 50000))
        n = data.shape[1]
        if n > max_points:
            step = max(1, n // max_points)
            idx = np.arange(0, n, step)
            times = times[idx]
            data = data[:, idx]
            
    duration_sec = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    payload = {
        "times": times.tolist(),
        "channels": [{"name": ch, "data": data[i].tolist()} for i, ch in enumerate(raw.ch_names)],
        "duration_sec": duration_sec,
        "sfreq": float(raw.info["sfreq"]),
    }
    return JSONResponse(content=payload)


@router.get("/patient/{patient_id}/session/{session_id}/ecog/z-series")
async def session_ecog_z_series(
    patient_id: str,
    session_id: int,
    window_sec: float = Query(default=0.04),
    z_window_sec: float = Query(default=10.0),
    max_points: int = Query(default=5000),
    ecog_repo = Depends(get_ecog_repo),
):
    """Return z(t) per channel for Plotly."""
    catalog_path, dat_folder = ecog_repo.get_catalog_and_dat_folder(patient_id)
    if catalog_path is None or not os.path.isfile(catalog_path):
        raise HTTPException(status_code=404, detail="Patient not found")
        
    sessions = list_available_sessions(str(catalog_path), str(dat_folder))
    if session_id not in {s["index"] for s in sessions}:
        raise HTTPException(status_code=404, detail="Session not found or raw dat missing")
        
    window_sec = max(0.01, min(10.0, window_sec))
    max_points = max(100, min(max_points, 50000))
    
    try:
        raw = load_ecog_as_mne_raw(str(catalog_path), str(dat_folder), session_index=session_id)
        data, times = raw.get_data(return_times=True)
        sfreq = float(raw.info["sfreq"])
        n_full = data.shape[1]
        
        if n_full > max_points:
            step = max(1, n_full // max_points)
            idx = np.arange(0, n_full, step)
            times = times[idx]
            data = data[:, idx]
            
        window_samples = max(1, int(window_sec * sfreq))
        ll = compute_line_length(data, window_samples)
        if z_window_sec == 0:
            z_array = compute_z_whole_duration(ll)
        else:
            z_array = compute_rolling_z(ll, times, float(z_window_sec))
            
        duration_sec = float(times[-1] - times[0]) if len(times) > 1 else 0.0

        def z_to_json_safe(arr):
            return [None if (x != x or np.isinf(x)) else float(x) for x in arr]

        payload = {
            "times": times.tolist(),
            "channels": [
                {"name": ch, "z": z_to_json_safe(z_array[i])}
                for i, ch in enumerate(raw.ch_names)
            ],
            "duration_sec": duration_sec,
            "sfreq": sfreq,
        }
        return JSONResponse(content=payload)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/patient/{patient_id}/session/{session_id}/plot/{plot_type}")
async def session_plot(
    patient_id: str,
    session_id: int,
    plot_type: str,
    thumbnail: int = Query(default=0),
    ecog_repo = Depends(get_ecog_repo),
):
    if plot_type not in ("raw", "psd"):
        raise HTTPException(status_code=404, detail="Plot type must be 'raw' or 'psd'")

    if plot_type == "raw" and thumbnail == 1:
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
    
    if plot_type == "raw":
        duration_sec = float(raw.times[-1] - raw.times[0]) if len(raw.times) > 1 else 5.0
        raise HTTPException(status_code=404)
        
    elif plot_type == "psd":
        png_bytes = plot_psd_to_png_bytes(raw, fmax=120.0)
        
    return StreamingResponse(
        BytesIO(png_bytes),
        media_type="image/png",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"}
    )
