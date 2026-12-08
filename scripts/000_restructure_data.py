"""
Restructure ECoG data into data_ecog/patients/<id>/raw, metadata, derived.

Source layout (left UNTOUCHED; files are copied, not moved):
  data/<long_name> EXTERNAL #PHI/   (e.g. Hospital Name, City_XXX_7000003 EXTERNAL #PHI)
    <long_name>_ECoG_Catalog.csv
    <long_name> Data EXTERNAL #PHI/*.dat
    <long_name> Histograms EXTERNAL #PHI/*.csv  (e.g. *_Histogram_Daily.csv, *_Histogram_Hourly.csv)

The numeric patient ID is extracted from the folder name (e.g. XXX_7000003) so the target
uses data_ecog/patients/<patient_id>/ with a numeric id.

Target layout (external; default is RNS_DATA_PATH/patients, i.e. RNS_Thalamus_data/data_ecog/patients):
  <RNS_DATA_PATH>/patients/<patient_id>/
    raw/*.dat
    metadata/catalog.csv
    derived/histograms_daily.csv, histograms_hourly.csv
    cache/session/<session_id>_0.json, <session_id>_5000.json  (when cache step enabled)


When the cache step is enabled (default), the script also creates cache/session/<session_id>_0.json
(full resolution) and cache/session/<session_id>_5000.json (downsampled) for each session.
Use --skip-cache to omit this step; use --workers N to control parallelism.

Run from project root. Source is always data/. Patient list is discovered by scanning
the immediate children of data/ and extracting patient ID from folder names (e.g.
XXX_7000003).
Use --dry-run first to see what would be done. Use --force to re-copy when target exists.
Read, copy, and cache failures stop the run with a nonzero exit status; files already
copied remain in place. After fixing the cause, use --force to rerun that patient.
"""

import sys
from pathlib import Path

# Add workspace root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import csv
import json
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Optional, Tuple, Union

import numpy as np

from rns_ecog import load_ecog_as_mne_raw, list_available_sessions
from rns_net_reorg.config import PATIENTS_DIR, SOURCE_DATA_DIR


def _ensure_long_path(path: Path) -> Path:
    """On Windows, use extended-length path (\\\\?\\...) so long paths list correctly (avoids MAX_PATH)."""
    if os.name != "nt":
        return path.resolve()
    s = str(path)
    if s.startswith("\\\\?\\"):
        return path  # already extended-length form, avoid resolve() stripping it
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):
        try:
            resolved = path.absolute()
        except (OSError, RuntimeError):
            return path
    s = str(resolved)
    if len(s) >= 200:  # use long path before hitting 260-char limit
        return Path("\\\\?\\" + s)
    return resolved


def _list_dir(path: Path) -> List[Path]:
    """List directory; on Windows use os.listdir with long path so long paths are fully listed."""
    path = _ensure_long_path(path)
    try:
        names = os.listdir(str(path))
    except OSError:
        # Directory enumeration backends differ on Windows; let failure of both propagate.
        return list(path.iterdir())
    return [path / n for n in names]


# Regex to extract numeric patient ID from folder names like "...XXX_7000003 EXTERNAL #PHI" or "..._7000003 EXTERNAL"
_PATIENT_ID_PATTERN = re.compile(r"_(\d+)\s*EXTERNAL", re.IGNORECASE)


def extract_patient_id_from_folder_name(folder_path_or_name: Union[Path, str]) -> Optional[str]:
    """Extract numeric patient ID from folder name (e.g. '...XXX_7000003 EXTERNAL #PHI' -> '7000003'). Returns None if no match."""
    name = folder_path_or_name.name if isinstance(folder_path_or_name, Path) else str(folder_path_or_name)
    m = _PATIENT_ID_PATTERN.search(name)
    if m:
        return m.group(1)
    return None


def get_patient_folders_scan(source_data: Path) -> List[Tuple[str, Path]]:
    """Return [(patient_id, path), ...] by scanning subdirs and extracting patient ID from folder name (fallback when no reference)."""
    out = []
    seen_ids = set()
    if not source_data.exists() or not source_data.is_dir():
        return out
    for entry in source_data.iterdir():
        if not entry.is_dir():
            continue
        name = entry.name
        if name in ("NP_Reference.csv", "Result", "raw", "metadata", "derived"):
            continue
        extracted = extract_patient_id_from_folder_name(entry)
        if extracted is None:
            continue
        if extracted in seen_ids:
            print(f"  Warning: duplicate folder for patient ID {extracted}, skipping {entry.name}")
            continue
        seen_ids.add(extracted)
        out.append((extracted, entry))
    return sorted(out, key=lambda x: x[0])


def find_catalog(patient_path: Path, patient_id: str) -> Optional[Path]:
    """Prefer patient-specific catalog when present; also look for *_ECoG_Catalog.csv and any *Catalog*.csv."""
    candidate = patient_path / f"{patient_id}_Catalog.csv"
    if candidate.exists() and candidate.is_file():
        return candidate
    for f in patient_path.iterdir():
        if not f.is_file() or f.suffix.lower() != ".csv":
            continue
        name_lower = f.name.lower()
        if "ecog_catalog" in name_lower or "catalog" in name_lower:
            return f
    return None


def find_dat_folder(patient_path: Path) -> Optional[Path]:
    for entry in patient_path.iterdir():
        if entry.is_dir() and "data" in entry.name.lower() and "external" in entry.name.lower():
            return entry
    return None


def find_histogram_folder(patient_path: Path) -> Optional[Path]:
    """Find folder by name (contains 'histogram') or by content (*Histogram*.csv or *Daily*/*Hourly*.csv)."""
    patient_path = _ensure_long_path(patient_path)
    entries = _list_dir(patient_path)
    # 1) Match by folder name (use _list_dir for reliable long-path listing on Windows)
    for entry in entries:
        if entry.is_dir() and "histogram" in entry.name.lower():
            return entry
    # 2) Fallback: folder that contains CSV with 'histogram' or daily/hourly in name
    for entry in entries:
        if not entry.is_dir():
            continue
        for f in _list_dir(entry):
            if not f.is_file() or f.suffix.lower() != ".csv":
                continue
            name_lower = f.name.lower()
            if (
                "histogram" in name_lower
                or ("daily" in name_lower and "hourly" not in name_lower)
                or "hourly" in name_lower
            ):
                return entry
    return None


def _build_ecog_payload(
    data: np.ndarray,
    times: np.ndarray,
    ch_names: List[str],
    duration_sec: float,
    sfreq: float,
    max_points: int,
) -> dict:
    """Build JSON-serializable ECoG payload; downsample to max_points if max_points > 0."""
    n = data.shape[1]
    if max_points > 0 and n > max_points:
        step = max(1, n // max_points)
        idx = np.arange(0, n, step)
        times = times[idx]
        data = data[:, idx]
    return {
        "times": times.tolist(),
        "channels": [{"name": ch, "data": data[i].tolist()} for i, ch in enumerate(ch_names)],
        "duration_sec": float(duration_sec),
        "sfreq": float(sfreq),
    }


def _build_session_cache(
    catalog_path: str,
    dat_folder: str,
    cache_dir: str,
    session_index: int,
) -> Tuple[int, Optional[str]]:
    """Load one session, build _0 and _5000 JSON payloads, write to cache. Returns (session_index, None) or (session_index, error_msg)."""
    try:
        raw = load_ecog_as_mne_raw(catalog_path, dat_folder, session_index=session_index)
        data, times = raw.get_data(return_times=True)
        duration_sec = float(times[-1] - times[0]) if len(times) > 1 else 0.0
        ch_names = raw.ch_names
        sfreq = float(raw.info["sfreq"])
        cache_path = Path(cache_dir)
        for max_pts in (0, 5000):
            payload = _build_ecog_payload(
                data, times, ch_names, duration_sec, sfreq, max_pts
            )
            out_file = cache_path / f"{session_index}_{max_pts}.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(payload, f)
        return (session_index, None)
    except Exception as e:
        return (session_index, str(e))


def restructure_patient(
    patient_id: str,
    source_path: Path,
    target_base: Path,
    dry_run: bool,
    workers: int = 4,
    skip_cache: bool = False,
) -> None:
    """Copy one patient's data into new layout; source untouched, failures propagate."""
    source_path = _ensure_long_path(source_path)
    target = target_base / patient_id
    raw_dir = target / "raw"
    meta_dir = target / "metadata"
    derived_dir = target / "derived"

    def log(msg: str):
        print("  " + msg)

    def _rel(p: Path) -> Path:
        """Path for display; avoid ValueError when target_base is relative."""
        try:
            return p.relative_to(target_base.parent.parent)
        except ValueError:
            return p

    # 1) Create dirs
    for d in (raw_dir, meta_dir, derived_dir):
        if dry_run:
            log(f"[dry-run] would create {_rel(d)}")
        else:
            d.mkdir(parents=True, exist_ok=True)
            log(f"created {_rel(d)}")

    # 2) Catalog -> metadata/catalog.csv (copy; source untouched)
    catalog_src = find_catalog(source_path, patient_id)
    if catalog_src and catalog_src.is_file():
        dest = meta_dir / "catalog.csv"
        if dry_run:
            log(f"[dry-run] would copy {catalog_src.name} -> metadata/catalog.csv")
        else:
            shutil.copy2(str(catalog_src), str(dest))
            log(f"copied catalog -> metadata/catalog.csv")
    else:
        log("(no catalog found)")

    # 2.5) Catalog validation (check for missing dat files)
    dat_folder = find_dat_folder(source_path)
    if catalog_src and catalog_src.is_file() and dat_folder and dat_folder.is_dir():
        # Gather all filenames present in the raw source directory
        existing_dat_names = {
            f.name.lower()
            for f in dat_folder.iterdir()
            if f.is_file() and f.suffix.lower() == ".dat"
        }

        expected_dat_count = 0
        missing_dat_files = []

        with open(catalog_src, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            # Match Filename column case-insensitively
            filename_column = next(
                (field for field in reader.fieldnames or [] if field.strip().lower() == "filename"),
                None,
            )
            if filename_column:
                for row in reader:
                    filename = row[filename_column].strip()
                    if not filename:
                        continue
                    expected_dat_count += 1
                    if filename.lower() not in existing_dat_names:
                        missing_dat_files.append(filename)

        if missing_dat_files:
            missing_count = len(missing_dat_files)
            # Colored output in red using ANSI escape sequences
            log(
                f"\033[91mWarning: Patient {patient_id} catalog lists {expected_dat_count} files, "
                f"but {missing_count} of them are missing from the raw data directory.\033[0m"
            )

            # Write to metadata/missing_dat_files.txt
            missing_txt_path = meta_dir / "missing_dat_files.txt"
            if dry_run:
                log(f"[dry-run] would save list of missing files to metadata/missing_dat_files.txt")
            else:
                with open(missing_txt_path, "w", encoding="utf-8") as out_f:
                    for fn in sorted(missing_dat_files):
                        out_f.write(fn + "\n")
                log(f"List of missing files saved to {_rel(missing_txt_path)}")

    # 3) Data EXTERNAL/*.dat -> raw/ (copy; source untouched)
    if dat_folder and dat_folder.is_dir():
        count = 0
        for f in dat_folder.iterdir():
            if f.is_file() and f.suffix.lower() == ".dat":
                if dry_run:
                    count += 1
                else:
                    shutil.copy2(str(f), str(raw_dir / f.name))
                    count += 1
        if dry_run and count:
            log(f"[dry-run] would copy {count} .dat files -> raw/")
        elif count:
            log(f"copied {count} .dat files -> raw/")
    else:
        log("(no Data EXTERNAL folder)")

    # 4) Histograms -> derived/ (copy, normalize names; source untouched)
    hist_folder = find_histogram_folder(source_path)
    if hist_folder and hist_folder.is_dir():
        hist_folder = _ensure_long_path(hist_folder)
        hist_files = _list_dir(hist_folder)
        if not hist_files:
            log("(histogram folder empty)")
        hist_count = 0
        for f in hist_files:
            if not f.is_file() or f.suffix.lower() != ".csv":
                continue
            name_lower = f.name.lower()
            if "daily" in name_lower:
                dest_name = "histograms_daily.csv"
            elif "hourly" in name_lower:
                dest_name = "histograms_hourly.csv"
            else:
                dest_name = f.name
            dest = derived_dir / dest_name
            if dry_run:
                log(f"[dry-run] would copy {f.name} -> derived/{dest_name}")
                hist_count += 1
            else:
                shutil.copy2(str(f), str(dest))
                log(f"copied {f.name} -> derived/{dest_name}")
                hist_count += 1
        if hist_count and not dry_run:
            log(f"copied {hist_count} histogram file(s) -> derived/")
    else:
        log("(no histogram folder found)")

    # 5) ECoG cache: pre-create session JSONs (downsampled _5000 and full _0) for modal and line-length page
    if not dry_run and not skip_cache:
        catalog_path = meta_dir / "catalog.csv"
        if catalog_path.is_file() and raw_dir.is_dir():
            cache_dir = target / "cache" / "session"
            cache_dir.mkdir(parents=True, exist_ok=True)
            sessions = list_available_sessions(str(catalog_path), str(raw_dir))
            if sessions:
                success_count = 0
                failed = []
                with ProcessPoolExecutor(max_workers=workers) as executor:
                    futures = [
                        executor.submit(
                            _build_session_cache,
                            str(catalog_path),
                            str(raw_dir),
                            str(cache_dir),
                            sess["index"],
                        )
                        for sess in sessions
                    ]
                    for future in as_completed(futures):
                        sid, err = future.result()
                        if err is None:
                            success_count += 1
                        else:
                            failed.append((sid, err))
                if failed:
                    for sid, err in failed:
                        log(f"(cache failed session {sid}: {err})")
                    raise RuntimeError(f"ECoG cache failed for {len(failed)} session(s) of patient {patient_id}")
                log(f"built ECoG cache for {success_count} sessions (cache/session/)")
            else:
                log("(no sessions for ECoG cache)")
        else:
            log("(skip ECoG cache: catalog or raw missing)")


def main():
    default_workers = min(16, os.cpu_count() or 2)
    parser = argparse.ArgumentParser(description="Copy ECoG data into data_ecog/patients/<id>/ (source and data/ left untouched).")
    parser.add_argument("--dry-run", action="store_true", help="Only print what would be done")
    parser.add_argument("--force", action="store_true", help="Re-copy even if patient folder already exists in target")
    parser.add_argument("--source", type=str, default=None, help="Source data dir (default: data)")
    parser.add_argument("--target", type=str, default=None, help="Target base (default: data_ecog/patients)")
    parser.add_argument("--workers", type=int, default=default_workers, help=f"Parallel workers for ECoG cache (default: {default_workers})")
    parser.add_argument("--skip-cache", action="store_true", help="Do not build ECoG cache/session JSONs")
    parser.add_argument("--patient", type=str, default=None, help="Only restructure this patient ID")
    args = parser.parse_args()

    cwd = Path.cwd().resolve()
    root_dir = Path(__file__).resolve().parent.parent
    source_data = Path(args.source).resolve() if args.source else SOURCE_DATA_DIR
    target_base = Path(args.target).resolve() if args.target else PATIENTS_DIR
    if target_base == root_dir.resolve() or root_dir.resolve() in target_base.parents:
        print(f"Target is inside the project: {target_base}. Choose a folder outside {root_dir}.")
        return 1
    if source_data == target_base or source_data in target_base.parents or target_base in source_data.parents:
        print(f"Source and target overlap ({source_data} / {target_base}); choose a separate target.")
        return 1

    print(f"CWD:          {cwd}")
    print(f"Root:         {root_dir}")
    print(f"Source:       {source_data}")
    print(f"Target:       {target_base}")
    if args.dry_run:
        print("Mode:         DRY RUN (no changes)")
    if args.force:
        print("Mode:         FORCE (re-copy even if target exists)")
    if args.skip_cache:
        print("Mode:         SKIP CACHE (no ECoG cache/session JSONs)")
    if args.patient:
        print(f"Patient:      {args.patient}")
    print()

    if not source_data.exists():
        print(f"Source folder does not exist: {source_data}")
        return 1
    if not source_data.is_dir():
        print(f"Source is not a directory: {source_data}")
        return 1

    if not args.dry_run:
        target_base.mkdir(parents=True, exist_ok=True)

    print("Scanning source for patient folders (by ID in folder name).")
    patients = get_patient_folders_scan(source_data)

    if args.patient:
        patients = [p for p in patients if p[0] == args.patient]
        if not patients:
            print(f"Patient {args.patient} not found in source directory.")
            return 1

    if not patients:
        print("No patient folders to process.")
        return 0

    print(f"Processing {len(patients)} patient(s): {[p[0] for p in patients]}\n")

    for patient_id, path in patients:
        target_dir = target_base / patient_id
        if target_dir.is_dir() and not args.force:
            print(f"Patient {patient_id}: already in target, skipping")
            print()
            continue
        print(f"Patient {patient_id}:")
        restructure_patient(
            patient_id,
            path,
            target_base,
            args.dry_run,
            workers=args.workers,
            skip_cache=args.skip_cache,
        )
        print()

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
