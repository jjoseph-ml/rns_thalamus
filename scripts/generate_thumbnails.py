"""
Pre-generate ECoG thumbnails for all patients in data_ecog.

Walks data_ecog/patients (or RNS_DATA_PATH), finds all sessions with .dat files, and writes
thumbnails to <patient_folder>/cache/thumbnails/<session_id>_<render_key>_<source_sig>.png via the shared
renderer (rns_ecog.thumbnails). Skips sessions whose cached thumbnail is fresh unless --force.
Storage failures exit non-zero. --prune deletes superseded versions: stop the web app first, since
pruning is not coordinated with live publication.

Run from project root:
  python scripts/generate_thumbnails.py
  python scripts/generate_thumbnails.py --force
  python scripts/generate_thumbnails.py --prune   # offline: stop the web app and other generator runs first
  python scripts/generate_thumbnails.py --patient <patient_id>
"""

import argparse
import os
import sys
from pathlib import Path

# Add project root to Python path so rns_ecog is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Headless matplotlib before any plotting imports
import matplotlib
matplotlib.use("Agg")

from rns_net_reorg.config import DATA_ROOT, ensure_data_root  # noqa: E402
from rns_ecog import list_available_sessions  # noqa: E402
from rns_ecog.thumbnails import fresh_session_ids, prune_superseded, session_thumbnail  # noqa: E402


def get_data_root() -> Path:
    """Return the data root: directory that contains patients/ (snapshot from rns_net_reorg.config)."""
    return DATA_ROOT


def list_patient_ids() -> list:
    """Return sorted list of patient IDs (folders under data_root/patients with catalog)."""
    root = get_data_root()
    patients_dir = root / "patients"
    if not patients_dir.is_dir():
        # Single patient: root might be the patient folder itself
        if (root / "metadata" / "catalog.csv").is_file():
            return [root.name]
        return []
    ids = []
    try:
        for name in sorted(os.listdir(patients_dir)):
            candidate = patients_dir / name
            if candidate.is_dir() and (candidate / "metadata" / "catalog.csv").is_file():
                ids.append(name)
    except OSError:
        pass
    return ids


def get_patient_folder(patient_id: str) -> Path | None:
    """Return absolute path to patient folder, or None if not found."""
    root = get_data_root()
    patients_dir = root / "patients"
    if patients_dir.is_dir():
        folder = patients_dir / patient_id
        if folder.is_dir() and (folder / "metadata" / "catalog.csv").is_file():
            return folder
        return None
    # Single patient layout: root is the only patient
    if patient_id == root.name and (root / "metadata" / "catalog.csv").is_file():
        return root
    return None


def get_catalog_and_dat_folder(patient_id: str) -> tuple[str | None, str | None]:
    """Return (catalog_path, dat_folder) for the given patient_id."""
    folder = get_patient_folder(patient_id)
    if folder is None:
        return None, None
    catalog_path = folder / "metadata" / "catalog.csv"
    dat_folder = folder / "raw"
    return str(catalog_path), str(dat_folder)


def main():
    parser = argparse.ArgumentParser(description="Generate thumbnail cache for all ECoG sessions.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate thumbnails even if cache file exists",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="Delete superseded thumbnail versions (offline: stop the web app and other generator runs first)",
    )
    parser.add_argument(
        "--patient",
        type=str,
        metavar="ID",
        help="Only process this patient ID",
    )
    args = parser.parse_args()
    ensure_data_root()

    patient_ids = list_patient_ids()
    if not patient_ids:
        print("No patients found in data root. Check RNS_DATA_PATH or data_ecog/patients.")
        return 1

    if args.patient:
        if args.patient not in patient_ids:
            print(f"Patient {args.patient} not found. Available: {', '.join(patient_ids)}")
            return 1
        patient_ids = [args.patient]

    generated = 0
    skipped = 0
    errors = 0
    pruned = 0

    for patient_id in patient_ids:
        catalog_path, dat_folder = get_catalog_and_dat_folder(patient_id)
        if catalog_path is None or dat_folder is None:
            print(f"[{patient_id}] Skipping: no catalog or raw folder")
            continue
        if not os.path.isdir(dat_folder):
            print(f"[{patient_id}] Skipping: raw folder missing")
            continue

        sessions = list_available_sessions(catalog_path, dat_folder)
        if not sessions:
            print(f"[{patient_id}] No sessions with .dat files")
            continue

        patient_folder = get_patient_folder(patient_id)
        if patient_folder is None:
            print(f"[{patient_id}] Skipping: patient folder not found")
            continue
        fresh = set() if args.force else fresh_session_ids(patient_folder, catalog_path, dat_folder)

        for s in sessions:
            session_id = s["index"]
            if session_id in fresh:
                skipped += 1
            else:
                try:
                    _, rendered = session_thumbnail(patient_folder, catalog_path, dat_folder, session_id,
                                                    force=args.force, strict=True)
                except Exception as e:
                    errors += 1
                    print(f"[{patient_id}] Session {session_id} ERROR: {e}", file=sys.stderr)
                    continue
                if rendered:
                    generated += 1
                    print(f"[{patient_id}] Session {session_id} rendered")
                else:
                    skipped += 1
            if args.prune:
                pruned += prune_superseded(patient_folder, catalog_path, dat_folder, session_id)

    print(f"Done: {generated} generated, {skipped} skipped (cached), {errors} errors, {pruned} superseded removed.")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
