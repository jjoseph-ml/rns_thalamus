"""Patient-wide IEA analysis: recording selection, workers, cache, and current bookmark counts.

Call trigger_types, run_detection, z_histogram, or run_global_detection with the
existing repositories. Results use the viewer's established dictionaries/lists.
No web application or repository singleton is needed, including in spawned workers.
"""
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from rns_ecog import list_available_sessions, load_ecog_as_mne_raw, compute_line_length
from rns_ecog.core import (
    compute_ll_baseline,
    compute_rolling_z,
    compute_z_whole_duration,
    normalize_catalog,
)
from web_v2.config import Config

IEA_Z_HISTOGRAM_BIN_EDGES = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 75.0, 100.0, 1e10]


class IEADataNotFound(LookupError):
    """The selected patient or its recording folders are missing."""


def _patient_paths(ecog_repo, patient_id, missing_detail="Patient folders not found"):
    if not patient_id or patient_id not in ecog_repo.list_patient_ids():
        raise IEADataNotFound("Patient not found")
    catalog_path, dat_folder = ecog_repo.get_catalog_and_dat_folder(patient_id)
    if catalog_path is None or dat_folder is None:
        raise IEADataNotFound(missing_detail)
    return catalog_path, dat_folder


def _selected_sessions(ecog_repo, patient_id, catalog_path, dat_folder, exclude_stim, trigger_type):
    sessions = list_available_sessions(str(catalog_path), str(dat_folder))
    if exclude_stim:
        stim_ids = {sid for (pid, sid) in ecog_repo.load_stim_session_ids() if pid == patient_id}
        sessions = [s for s in sessions if s["index"] not in stim_ids]
    if trigger_type == "—":
        sessions = [
            s for s in sessions
            if s.get("trigger") is None
            or (isinstance(s.get("trigger"), str) and str(s.get("trigger")).strip().lower() in ("", "nan"))
        ]
    elif trigger_type:
        sessions = [s for s in sessions if str(s.get("trigger")) == trigger_type]
    return sessions


def trigger_types(ecog_repo, patient_id):
    """List trigger choices, including catalog entries with no raw recording."""
    catalog_path, dat_folder = _patient_paths(ecog_repo, patient_id, "Patient data folders missing")
    if os.path.isfile(catalog_path):
        try:
            df = normalize_catalog(pd.read_csv(catalog_path))
            if "ECoG trigger" in df.columns:
                unique_values = set()
                for raw in df["ECoG trigger"]:
                    if pd.isna(raw):
                        unique_values.add("—")
                    elif isinstance(raw, str) and str(raw).strip().lower() in ("", "nan"):
                        unique_values.add("—")
                    else:
                        unique_values.add(str(raw))
                return sorted(unique_values)
        except Exception:
            pass
    sessions = list_available_sessions(str(catalog_path), str(dat_folder))
    trigger_values = set()
    for s in sessions:
        t = s.get("trigger")
        if t is None or (isinstance(t, str) and str(t).strip().lower() in ("", "nan")):
            trigger_values.add("—")
        else:
            trigger_values.add(str(t))
    return sorted(trigger_values)


def run_detection(ecog_repo, bookmark_repo, patient_id, *, window_sec=0.04, exclude_stim=False, trigger_type=""):
    """Per-recording analysis, reusing cached calculations but refreshing bookmark counts."""
    catalog_path, dat_folder = _patient_paths(ecog_repo, patient_id)
    window_sec = max(0.01, min(10.0, window_sec))
    cache_file_path = _iea_detect_cache_file_path(ecog_repo, patient_id, window_sec, trigger_type, exclude_stim)
    data_signature = _iea_detect_data_signature(catalog_path, dat_folder, exclude_stim)
    cached_payload = _read_iea_detect_cache(cache_file_path, data_signature)
    if cached_payload is not None:
        cached_results = cached_payload.get("results") or []
        cached_meta = cached_payload.get("meta") or {}
        try:
            cached_schema_version = int(cached_meta.get("schema_version", 0))
        except (TypeError, ValueError):
            cached_schema_version = 0
        if cached_schema_version < 3:
            for r in cached_results:
                r.pop("events_above_10_count", None)
        cache_backfilled = _attach_iea_events_above_10_counts(catalog_path, dat_folder, window_sec, cached_results)
        if cache_backfilled:
            _write_iea_detect_cache(cache_file_path, data_signature, _iea_detect_results_without_bookmarks(cached_results))
        _attach_iea_bookmark_event_counts(bookmark_repo, patient_id, cached_results)
        return cached_results

    sessions = _selected_sessions(ecog_repo, patient_id, catalog_path, dat_folder, exclude_stim, trigger_type)
    if not sessions:
        return []
    session_meta = {
        s["index"]: {"trigger": _trigger_display(s.get("trigger")), "duration_sec": s.get("duration_sec")}
        for s in sessions
    }
    max_workers = min(16, os.cpu_count() or 4, len(sessions))
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _iea_detection_one_session, catalog_path, dat_folder,
                sess["index"], sess.get("filename", ""), window_sec, 0, 0,
            ): sess
            for sess in sessions
        }
        for future in as_completed(futures):
            r = future.result()
            if r is not None:
                meta = session_meta.get(r["session_id"], {})
                r["trigger"] = meta.get("trigger", "—")
                r["duration_sec"] = meta.get("duration_sec")
                results.append(r)
    results.sort(key=lambda x: x["session_id"])
    _attach_iea_events_above_10_counts(catalog_path, dat_folder, window_sec, results)
    _write_iea_detect_cache(cache_file_path, data_signature, _iea_detect_results_without_bookmarks(results))
    _attach_iea_bookmark_event_counts(bookmark_repo, patient_id, results)
    return results


def z_histogram(ecog_repo, patient_id, *, window_sec=0.04, z_window_sec=0, exclude_stim=False, trigger_type=""):
    """Histogram of finite z samples; missing patient/folders retain the empty response."""
    try:
        catalog_path, dat_folder = _patient_paths(ecog_repo, patient_id)
    except IEADataNotFound:
        return {"bin_edges": IEA_Z_HISTOGRAM_BIN_EDGES, "counts": []}
    window_sec = max(0.01, min(10.0, window_sec))
    z_window_sec = z_window_sec if z_window_sec in (0, 5, 10, 15, 30) else 0
    sessions = _selected_sessions(ecog_repo, patient_id, catalog_path, dat_folder, exclude_stim, trigger_type)
    n_bins = len(IEA_Z_HISTOGRAM_BIN_EDGES) - 1
    total_counts = [0] * n_bins
    if sessions:
        max_workers = min(16, os.cpu_count() or 4, len(sessions))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _iea_z_histogram_one_session, catalog_path, dat_folder,
                    sess["index"], sess.get("filename", ""), window_sec,
                    z_window_sec, IEA_Z_HISTOGRAM_BIN_EDGES,
                ): sess
                for sess in sessions
            }
            for future in as_completed(futures):
                counts = future.result()
                for i in range(n_bins):
                    total_counts[i] += counts[i]
    return {"bin_edges": IEA_Z_HISTOGRAM_BIN_EDGES, "counts": total_counts}


def run_global_detection(ecog_repo, patient_id, *, window_sec=0.04, exclude_stim=False, trigger_type=""):
    """Calculate one patient-level baseline, then each recording's channel statistics."""
    catalog_path, dat_folder = _patient_paths(ecog_repo, patient_id)
    window_sec = max(0.01, min(10.0, window_sec))
    sessions = _selected_sessions(ecog_repo, patient_id, catalog_path, dat_folder, exclude_stim, trigger_type)
    if not sessions:
        return []
    session_meta = {
        s["index"]: {"trigger": _trigger_display(s.get("trigger")), "duration_sec": s.get("duration_sec")}
        for s in sessions
    }
    max_workers = min(16, os.cpu_count() or 4, len(sessions))
    ll_results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _iea_ll_arrays_one_session, catalog_path, dat_folder,
                sess["index"], sess.get("filename", ""), window_sec,
            ): sess
            for sess in sessions
        }
        for future in as_completed(futures):
            r = future.result()
            if r is not None:
                ll_results.append(r)
    if not ll_results:
        return []
    n_chan = min(max(r[1].shape[0] for r in ll_results), 4)
    concat_ll = [
        np.concatenate([r[1][i, :] for r in ll_results if r[1].shape[0] > i], axis=0)
        for i in range(n_chan)
    ]
    global_mean = np.zeros(4)
    global_std = np.ones(4) * 1e-10
    for i in range(n_chan):
        global_mean[i] = float(np.nanmean(concat_ll[i]))
        global_std[i] = max(float(np.nanstd(concat_ll[i])), 1e-10)
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _iea_one_session_global_baseline, catalog_path, dat_folder,
                sess["index"], sess.get("filename", ""), window_sec,
                global_mean, global_std, session_meta,
            ): sess
            for sess in sessions
        }
        for future in as_completed(futures):
            r = future.result()
            if r is not None:
                results.append(r)
    results.sort(key=lambda x: x["session_id"])
    return results


def _trigger_display(t):
    """Normalize a trigger value to a display string, returning '—' for null/empty."""
    if t is None:
        return "—"
    s = str(t).strip().lower()
    if s in ("", "nan"):
        return "—"
    return str(t).strip() or "—"


def _format_window_token(value):
    token = f"{float(value):g}"
    return token.replace(".", "p")


def _sanitize_filename_token(value, fallback="all"):
    text = str(value or "").strip().lower()
    if not text:
        return fallback
    text = text.replace(" ", "-")
    text = re.sub(r"[^a-z0-9._-]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-._")
    return text or fallback


def _iea_detect_cache_file_path(ecog_repo, patient_id, window_sec, trigger_type_filter, exclude_stim):
    patient_folder = ecog_repo.get_patient_folder(patient_id)
    if patient_folder is None:
        return None
    cache_dir = os.path.join(patient_folder, "cache", "iea_detect")
    window_token = _format_window_token(window_sec)
    trigger_token = _sanitize_filename_token(trigger_type_filter, fallback="all")
    exclude_token = "1" if exclude_stim else "0"
    filename = f"window-{window_token}_trigger-{trigger_token}_excludeStim-{exclude_token}.json"
    return os.path.join(cache_dir, filename)


def _safe_mtime(path):
    try:
        return str(int(os.path.getmtime(path)))
    except OSError:
        return "missing"


def _iea_detect_data_signature(catalog_path, dat_folder, exclude_stim):
    # ponytail: existing second-resolution metadata signature; stronger invalidation is a separate change.
    parts = [f"catalog:{_safe_mtime(catalog_path)}", f"rawdir:{_safe_mtime(dat_folder)}"]
    if exclude_stim:
        parts.append(f"stimcsv:{_safe_mtime(Config.get_stim_sessions_csv_path())}")
    return "|".join(parts)


def _read_iea_detect_cache(cache_file_path, data_signature):
    if not cache_file_path or not os.path.isfile(cache_file_path):
        return None
    try:
        with open(cache_file_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            return None
        meta = payload.get("meta", {})
        if not isinstance(meta, dict):
            return None
        if str(meta.get("data_signature", "")) != str(data_signature):
            return None
        results = payload.get("results")
        if isinstance(results, list):
            return {"results": results, "meta": meta}
    except (OSError, ValueError, TypeError):
        return None
    return None


def _write_iea_detect_cache(cache_file_path, data_signature, results):
    """Publish the existing schema atomically, retaining best-effort storage semantics."""
    if not cache_file_path:
        return
    try:
        os.makedirs(os.path.dirname(cache_file_path), exist_ok=True)
        payload = {
            "meta": {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "data_signature": data_signature,
                "schema_version": 3,
            },
            "results": results,
        }
        tmp_path = f"{cache_file_path}.tmp-{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp_path, cache_file_path)
    except OSError:
        return


def _iea_detect_results_without_bookmarks(results):
    if not results:
        return results
    return [{k: v for k, v in r.items() if k != "bookmark_event_count"} for r in results]


def _indices_of_cluster_peaks_above_threshold(z_arr, ll_arr, threshold):
    """Return peak indices for contiguous z>=threshold runs (one argmax index per run)."""
    if z_arr is None or ll_arr is None:
        return []
    n_times = min(len(z_arr), len(ll_arr))
    if n_times <= 0:
        return []
    peaks = []
    j = 0
    while j < n_times:
        z_val = z_arr[j]
        ll_val = ll_arr[j]
        if (
            (z_val is None)
            or (not np.isfinite(z_val))
            or (z_val < threshold)
            or (ll_val is None)
            or (not np.isfinite(ll_val))
        ):
            j += 1
            continue
        run_start = j
        while j < n_times:
            zv = z_arr[j]
            lv = ll_arr[j]
            if (
                (zv is None)
                or (not np.isfinite(zv))
                or (zv < threshold)
                or (lv is None)
                or (not np.isfinite(lv))
            ):
                break
            j += 1
        run_end = j - 1
        best_j = run_start
        best_z = z_arr[run_start]
        for k in range(run_start + 1, run_end + 1):
            if z_arr[k] > best_z:
                best_z = z_arr[k]
                best_j = k
        peaks.append(best_j)
    return peaks


def _merge_nearby_peak_indices(peak_indices, times, z_arr, ll_arr, merge_window_sec):
    """Merge nearby peaks by time; keep one representative by z, then LL, then earliest time."""
    if not peak_indices:
        return []
    if times is None:
        return peak_indices
    tol = float(merge_window_sec or 0.0)
    if tol <= 0:
        return peak_indices
    groups = []
    current = [peak_indices[0]]
    for idx in peak_indices[1:]:
        prev = current[-1]
        prev_t = times[prev]
        cur_t = times[idx]
        if np.isfinite(prev_t) and np.isfinite(cur_t) and abs(float(cur_t) - float(prev_t)) <= tol:
            current.append(idx)
        else:
            groups.append(current)
            current = [idx]
    groups.append(current)
    merged = []
    for group in groups:
        best = group[0]
        for idx in group[1:]:
            best_z = z_arr[best]
            idx_z = z_arr[idx]
            if not np.isfinite(best_z):
                best_z = -np.inf
            if not np.isfinite(idx_z):
                idx_z = -np.inf
            if idx_z > best_z:
                best = idx
                continue
            if idx_z < best_z:
                continue
            best_ll = ll_arr[best]
            idx_ll = ll_arr[idx]
            if not np.isfinite(best_ll):
                best_ll = -np.inf
            if not np.isfinite(idx_ll):
                idx_ll = -np.inf
            if idx_ll > best_ll:
                best = idx
                continue
            if idx_ll < best_ll:
                continue
            best_t = times[best]
            idx_t = times[idx]
            if np.isfinite(idx_t) and np.isfinite(best_t) and float(idx_t) < float(best_t):
                best = idx
        merged.append(best)
    return merged


def _count_cluster_peaks_above_threshold(z_arr, ll_arr, times, threshold, merge_window_sec=0.5):
    peak_indices = _indices_of_cluster_peaks_above_threshold(z_arr, ll_arr, threshold)
    merged_indices = _merge_nearby_peak_indices(peak_indices, times, z_arr, ll_arr, merge_window_sec)
    return int(len(merged_indices))


# Preserve the existing per-recording failure fallbacks. Changing them requires a separate behavior change.
def _iea_events_above_threshold_one_session(catalog_path, dat_folder, session_id, window_sec, threshold=10.0):
    try:
        raw = load_ecog_as_mne_raw(catalog_path, dat_folder, session_index=session_id)
        data, times = raw.get_data(return_times=True)
        sfreq = float(raw.info["sfreq"])
        window_samples = max(1, int(window_sec * sfreq))
        ll = compute_line_length(data, window_samples)
        z_array = compute_z_whole_duration(ll)
        if z_array is None or ll is None:
            return (session_id, 0)
        if len(z_array.shape) != 2 or len(ll.shape) != 2:
            return (session_id, 0)
        n_chan = min(z_array.shape[0], ll.shape[0])
        if n_chan <= 0:
            return (session_id, 0)
        total_event_count = 0
        for i in range(n_chan):
            total_event_count += _count_cluster_peaks_above_threshold(z_array[i, :], ll[i, :], times, float(threshold))
        return (session_id, int(total_event_count))
    except Exception:
        return (session_id, 0)


def _attach_iea_events_above_10_counts(catalog_path, dat_folder, window_sec, results):
    if not results:
        return False
    missing_session_ids = []
    seen_session_ids = set()
    for r in results:
        cur = r.get("events_above_10_count")
        if cur is None:
            sid = r.get("session_id")
            if sid is not None and sid not in seen_session_ids:
                missing_session_ids.append(sid)
                seen_session_ids.add(sid)
            continue
        try:
            r["events_above_10_count"] = max(0, int(cur))
        except (TypeError, ValueError):
            sid = r.get("session_id")
            if sid is not None and sid not in seen_session_ids:
                missing_session_ids.append(sid)
                seen_session_ids.add(sid)
    if not missing_session_ids:
        return False
    max_workers = min(16, os.cpu_count() or 4, len(missing_session_ids))
    event_count_map = {}
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_iea_events_above_threshold_one_session, catalog_path, dat_folder, session_id, window_sec, 10.0): session_id
            for session_id in missing_session_ids
        }
        for future in as_completed(futures):
            sid, event_count = future.result()
            event_count_map[sid] = max(0, int(event_count))
    for r in results:
        sid = r.get("session_id")
        if sid in event_count_map:
            r["events_above_10_count"] = event_count_map[sid]
    return True


def _count_event_bookmarks_for_session(patient_id, session_id, bookmarks):
    try:
        sid = int(session_id)
    except (TypeError, ValueError):
        return 0
    pid = str(patient_id).strip()
    n = 0
    for b in bookmarks:
        if str(b.get("patient_id", "")).strip() != pid:
            continue
        try:
            if int(b.get("session_id")) != sid:
                continue
        except (TypeError, ValueError):
            continue
        ch = (b.get("channel") or "").strip()
        try:
            tsec = round(float(b.get("time_sec")), 3) if b.get("time_sec") is not None else None
        except (TypeError, ValueError):
            tsec = None
        if not ch or tsec is None:
            continue
        raw_type = b.get("bookmark_type")
        if raw_type is None or (isinstance(raw_type, str) and raw_type.strip() == ""):
            n += 1
            continue
        if str(raw_type).strip().lower() == "event":
            n += 1
    return n


def _attach_iea_bookmark_event_counts(bookmark_repo, patient_id, results):
    if not results:
        return results
    bookmarks = bookmark_repo.load_bookmarks()
    pid = str(patient_id).strip()
    for r in results:
        r["bookmark_event_count"] = _count_event_bookmarks_for_session(pid, r.get("session_id"), bookmarks)
    return results


def _iea_detection_one_session(catalog_path, dat_folder, session_id, filename, window_sec, baseline_sec, z_window_sec=0):
    try:
        raw = load_ecog_as_mne_raw(catalog_path, dat_folder, session_index=session_id)
        data, times = raw.get_data(return_times=True)
        sfreq = float(raw.info["sfreq"])
        window_samples = max(1, int(window_sec * sfreq))
        ll = compute_line_length(data, window_samples)
        baseline_mean, baseline_std, _ = compute_ll_baseline(ll, times, baseline_sec)
        ch_names = raw.ch_names
        channels = []
        z_array = None
        if z_window_sec is not None and z_window_sec in (0, 5, 10, 15, 30):
            if z_window_sec == 0:
                z_array = compute_z_whole_duration(ll)
            else:
                z_array = compute_rolling_z(ll, times, float(z_window_sec))
        for i in range(len(ch_names)):
            ll_ch = ll[i, :]
            max_ll_val = float(np.nanmax(ll_ch)) if np.any(np.isfinite(ll_ch)) else None
            ch_dict = {"channel_name": ch_names[i], "base_ll": float(baseline_mean[i]),
                       "base_std": float(baseline_std[i]), "max_ll": max_ll_val}
            if z_array is not None:
                z_ch = z_array[i, :]
                valid = np.isfinite(z_ch)
                ch_dict["max_z"] = float(np.nanmax(z_ch)) if np.any(valid) else None
                ch_dict["max_z_time"] = float(times[np.nanargmax(z_ch)]) if np.any(valid) else None
                ch_dict["sec_above_1sigma"] = float(np.sum(valid & (z_ch >= 1)) / sfreq)
                ch_dict["sec_above_2sigma"] = float(np.sum(valid & (z_ch >= 2)) / sfreq)
                ch_dict["sec_above_3sigma"] = float(np.sum(valid & (z_ch >= 3)) / sfreq)
            channels.append(ch_dict)
        events_above_10_count = 0
        if z_array is not None and len(channels) > 0:
            for i in range(len(channels)):
                events_above_10_count += _count_cluster_peaks_above_threshold(z_array[i, :], ll[i, :], times, 10.0)
        return {"session_id": session_id, "filename": filename, "channels": channels,
                "events_above_10_count": int(events_above_10_count)}
    except Exception:
        return None


def _iea_z_histogram_one_session(catalog_path, dat_folder, session_id, filename, window_sec, z_window_sec, bin_edges):
    try:
        raw = load_ecog_as_mne_raw(catalog_path, dat_folder, session_index=session_id)
        data, times = raw.get_data(return_times=True)
        window_samples = max(1, int(window_sec * raw.info["sfreq"]))
        ll = compute_line_length(data, window_samples)
        if z_window_sec is not None and z_window_sec in (0, 5, 10, 15, 30):
            if z_window_sec == 0:
                z_array = compute_z_whole_duration(ll)
            else:
                z_array = compute_rolling_z(ll, times, float(z_window_sec))
        else:
            return [0] * (len(bin_edges) - 1)
        z_flat = z_array.flatten()
        z_valid = z_flat[np.isfinite(z_flat)]
        if z_valid.size == 0:
            return [0] * (len(bin_edges) - 1)
        counts, _ = np.histogram(z_valid, bins=bin_edges)
        return counts.tolist()
    except Exception:
        return [0] * (len(bin_edges) - 1)


def _iea_ll_arrays_one_session(catalog_path, dat_folder, session_id, filename, window_sec):
    try:
        raw = load_ecog_as_mne_raw(catalog_path, dat_folder, session_index=session_id)
        data, _ = raw.get_data(return_times=True)
        sfreq = float(raw.info["sfreq"])
        window_samples = max(1, int(window_sec * sfreq))
        ll = compute_line_length(data, window_samples)
        return (session_id, ll)
    except Exception:
        return None


def _iea_one_session_global_baseline(catalog_path, dat_folder, session_id, filename, window_sec, global_mean, global_std, session_meta):
    try:
        raw = load_ecog_as_mne_raw(catalog_path, dat_folder, session_index=session_id)
        data, times = raw.get_data(return_times=True)
        sfreq = float(raw.info["sfreq"])
        window_samples = max(1, int(window_sec * sfreq))
        ll = compute_line_length(data, window_samples)
        ch_names = raw.ch_names
        channels = []
        for i in range(len(ch_names)):
            ll_ch = ll[i, :]
            max_ll_val = float(np.nanmax(ll_ch)) if np.any(np.isfinite(ll_ch)) else None
            std_i = max(float(global_std[i]) if i < len(global_std) else 1e-10, 1e-10)
            mean_i = float(global_mean[i]) if i < len(global_mean) else 0.0
            z_ch = (ll_ch - mean_i) / std_i
            valid = np.isfinite(z_ch)
            channels.append({
                "channel_name": ch_names[i], "base_ll": mean_i, "base_std": float(std_i),
                "max_ll": max_ll_val,
                "max_z": float(np.nanmax(z_ch)) if np.any(valid) else None,
                "max_z_time": float(times[np.nanargmax(z_ch)]) if np.any(valid) else None,
                "sec_above_1sigma": float(np.sum(valid & (z_ch >= 1)) / sfreq),
                "sec_above_2sigma": float(np.sum(valid & (z_ch >= 2)) / sfreq),
                "sec_above_3sigma": float(np.sum(valid & (z_ch >= 3)) / sfreq),
            })
        return {"session_id": session_id, "filename": filename, "channels": channels,
                "events_above_10_count": 0}  # Not aggregated under global mode
    except Exception:
        return None
