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
from rns_net_reorg.config import LL_DUR, PATIENTS_DIR
from rns_net_reorg.connectivity.aggregate import run_daily_features_patient
from rns_net_reorg.io.npref import is_thalamic_patient


def process_patient(
    patient_id: str,
    overwrite: bool = False,
    allow_non_thalamic: bool = False,
    ll_dur: float = LL_DUR,
) -> None:
    """Execute Step 5d daily LL/PLV feature resampling for one patient."""

    print("\n" + "=" * 60)
    print(f"Executing Step 5d for Patient ID: {patient_id}")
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

    result = run_daily_features_patient(
        patient_id, overwrite=overwrite, ll_dur=ll_dur
    )
    action = "wrote" if result.written else "reused"
    print(f"Step 5d {action} daily feature pickles for patient {patient_id}.")
    print(f"LL output: {result.ll_output}")
    print(f"PLV Pre_Trigger output: {result.plv_output}")
    print(f"PLVDespiked Pre_Trigger output: {result.plv_despiked_output}")
    print(f"PLV Full output: {result.plv_full_output}")
    print(f"PLVDespiked Full output: {result.plv_despiked_full_output}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run Step 5d of Net Reorg pipeline "
            "(daily LL features and exploratory daily PLV summaries)"
        )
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
        help="Overwrite existing daily feature pickles",
    )
    parser.add_argument(
        "--allow-non-thalamic",
        action="store_true",
        help="Process patients even if localization is not Thalamic",
    )
    parser.add_argument(
        "--ll-dur",
        type=float,
        choices=(0.04, 0.08, 0.16, 0.32),
        default=LL_DUR,
        help="Line-Length window used to locate LL_FEAT.Pre_Trigger inputs",
    )
    args = parser.parse_args()

    if args.patient:
        process_patient(
            args.patient,
            overwrite=args.overwrite,
            allow_non_thalamic=args.allow_non_thalamic,
            ll_dur=args.ll_dur,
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
            ll_dur=args.ll_dur,
        ),
    )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    from rns_net_reorg.run_log import tee_run_log

    with tee_run_log(__file__):
        main()
