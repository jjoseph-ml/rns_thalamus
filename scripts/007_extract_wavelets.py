import argparse
import logging
import sys
from pathlib import Path

# Add workspace root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

from rns_net_reorg.batch import run_patients
from rns_net_reorg.config import PATIENTS_DIR
from rns_net_reorg.io.npref import is_thalamic_patient
from rns_net_reorg.preproc.wavelet import run_wavelet_patient


def process_patient(
    patient_id: str,
    overwrite: bool = False,
    allow_non_thalamic: bool = False,
) -> None:
    """Execute Step 4 Morlet wavelet extraction for one patient."""

    print("\n" + "=" * 60)
    print(f"Executing Step 4 for Patient ID: {patient_id}")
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

    processed = run_wavelet_patient(patient_id, overwrite=overwrite)
    output_dir = PATIENTS_DIR / str(patient_id) / "rns_net_reorg" / "wavelets"
    total_outputs = len(list(output_dir.glob("Wavelet.*.npz")))
    print(f"Step 4 completed for patient {patient_id}.")
    print(f"Clips processed/generated in this run: {processed}")
    print(f"Total wavelet files on disk: {total_outputs}")
    print(f"Output directory: {output_dir}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Step 4 of Net Reorg pipeline (Morlet wavelets)"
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
        help="Overwrite existing per-clip wavelet files",
    )
    parser.add_argument(
        "--allow-non-thalamic",
        action="store_true",
        help="Process patients even if localization is not Thalamic",
    )
    args = parser.parse_args()

    if args.patient:
        process_patient(
            args.patient,
            overwrite=args.overwrite,
            allow_non_thalamic=args.allow_non_thalamic,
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
        ),
    )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    from rns_net_reorg.run_log import tee_run_log

    with tee_run_log(__file__):
        main()
