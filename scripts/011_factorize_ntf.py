import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

from rns_net_reorg.batch import run_patients
from rns_net_reorg.config import PATIENTS_DIR
from rns_net_reorg.factorization.ntf import NTFRunResult, run_ntf_patient
from rns_net_reorg.io.npref import is_thalamic_patient


def process_patient(
    patient_id: str,
    overwrite: bool = False,
    allow_non_thalamic: bool = False,
    seed: Optional[int] = None,
    workers: Optional[int] = None,
) -> None:
    """Execute Step 6 NTF for one patient."""

    print("\n" + "=" * 60)
    print(f"Executing Step 6 for Patient ID: {patient_id}")
    print("=" * 60)

    is_thalamic = is_thalamic_patient(patient_id)
    if not is_thalamic and not allow_non_thalamic:
        print(f"Skipping Patient {patient_id} because localization is not Thalamic.\n")
        return
    if not is_thalamic:
        print(
            f"Patient {patient_id} is not Thalamic; "
            "proceeding due to --allow-non-thalamic.\n"
        )

    result = run_ntf_patient(patient_id, overwrite=overwrite, seed=seed, workers=workers)
    _print_result(result)


def _print_result(result: NTFRunResult) -> None:
    print(
        f"Step 6 patient={result.patient_id} retained={result.n_retained} "
        f"dropped={result.n_dropped} seed={result.seed} elapsed={result.elapsed_sec:.1f}s"
    )
    for phase, action in result.actions.items():
        path = result.outputs.get(phase)
        extra = f" path={path}" if path is not None else ""
        print(f"  {phase}: {action}{extra}")
    if result.skipped_reason:
        print(f"  XVAL skipped: {result.skipped_reason}")
    for warning in result.warnings:
        print(f"  warning: {warning}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Step 6 of Net Reorg pipeline (NTF of pre-trigger PLV)"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--patient", type=str, help="Process one patient ID")
    group.add_argument(
        "--all",
        action="store_true",
        help="Process all Thalamic patients with directories on disk",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing NTF artifacts",
    )
    parser.add_argument(
        "--allow-non-thalamic",
        action="store_true",
        help="Process patients even if localization is not Thalamic",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for XVAL folds and NTF initializations (default: derived from the patient ID; a given seed is used as is)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Optional worker count for parallel NTF fits (default: auto)",
    )
    args = parser.parse_args()

    if args.patient:
        process_patient(
            args.patient,
            overwrite=args.overwrite,
            allow_non_thalamic=args.allow_non_thalamic,
            seed=args.seed,
            workers=args.workers,
        )
        return

    if not PATIENTS_DIR.exists():
        parser.error(f"Patients directory not found at {PATIENTS_DIR}")
    patient_ids = sorted(
        directory.name
        for directory in PATIENTS_DIR.iterdir()
        if directory.is_dir() and directory.name.isdigit()
    )
    if not patient_ids:
        parser.error(f"No numeric patient directories found under {PATIENTS_DIR}")
    failed = run_patients(
        patient_ids,
        lambda patient_id: process_patient(
            patient_id,
            overwrite=args.overwrite,
            allow_non_thalamic=args.allow_non_thalamic,
            seed=args.seed,
            workers=args.workers,
        ),
    )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    from rns_net_reorg.run_log import tee_run_log

    with tee_run_log(__file__):
        main()
