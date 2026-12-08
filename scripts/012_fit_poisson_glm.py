import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

from rns_net_reorg.batch import run_patients
from rns_net_reorg.config import LL_DUR, PATIENTS_DIR
from rns_net_reorg.io.npref import is_thalamic_patient
from rns_net_reorg.modeling.glm_poisson import (
    GLMPoissonError,
    GLMPoissonResult,
    concat_cohort_results,
    run_poisson_glm_patient,
)


def process_patient(
    patient_id: str,
    overwrite: bool = False,
    allow_non_thalamic: bool = False,
    seed: Optional[int] = None,
    ll_dur: float = LL_DUR,
) -> GLMPoissonResult:
    """Execute Step 7 Poisson GLM for one patient."""

    print("\n" + "=" * 60)
    print(f"Executing Step 7 for Patient ID: {patient_id}")
    print("=" * 60)

    is_thalamic = is_thalamic_patient(patient_id)
    if not is_thalamic and not allow_non_thalamic:
        print(f"Skipping Patient {patient_id} because localization is not Thalamic.\n")
        return GLMPoissonResult(
            patient_id=str(patient_id),
            daily_output=Path(),
            glm_output=Path(),
            n_days=0,
            n_model_rows=0,
            skipped_reason="non_thalamic",
            written=False,
            seed=seed,
        )
    if not is_thalamic:
        print(
            f"Patient {patient_id} is not Thalamic; "
            "proceeding due to --allow-non-thalamic.\n"
        )

    result = run_poisson_glm_patient(
        patient_id,
        overwrite=overwrite,
        seed=seed,
        ll_dur=ll_dur,
    )
    action = "wrote" if result.written else "reused"
    print(
        f"Step 7 {action} patient={result.patient_id} days={result.n_days} "
        f"rows={result.n_model_rows} seed={result.seed}"
    )
    print(f"Daily output: {result.daily_output}")
    print(f"GLM output: {result.glm_output}")
    if result.skipped_reason:
        print(f"  skipped: {result.skipped_reason}")
    for warning in result.warnings:
        print(f"  warning: {warning}")
    print()
    return result


def _numeric_patient_ids() -> list:
    if not PATIENTS_DIR.exists():
        raise SystemExit(f"Patients directory not found at {PATIENTS_DIR}")
    patient_ids = sorted(
        directory.name
        for directory in PATIENTS_DIR.iterdir()
        if directory.is_dir() and directory.name.isdigit()
    )
    if not patient_ids:
        raise SystemExit(f"No numeric patient directories found under {PATIENTS_DIR}")
    return patient_ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run Step 7 of Net Reorg pipeline "
            "(Poisson GLM of weighted-cumulative therapy dose vs NTF + CoVR)"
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
        help="Overwrite existing Step 7 pickles",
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
        help="Master seed for the permutation shuffles, mixed with the patient ID (default: 0, so runs repeat)",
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
            seed=args.seed,
            ll_dur=args.ll_dur,
        )
        return

    processed = []

    def _run_one(patient_id):
        result = process_patient(
            patient_id,
            overwrite=args.overwrite,
            allow_non_thalamic=args.allow_non_thalamic,
            seed=args.seed,
            ll_dur=args.ll_dur,
        )
        if result.skipped_reason not in {"non_thalamic"}:
            processed.append(patient_id)

    failed = run_patients(_numeric_patient_ids(), _run_one)
    if failed:
        sys.exit(1)

    try:
        cohort_path = concat_cohort_results(processed, overwrite=True)
        print(f"Cohort GLM pickle: {cohort_path}")
    except GLMPoissonError as exc:
        print(f"[Error] Step 7 cohort concat failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    from rns_net_reorg.run_log import tee_run_log

    with tee_run_log(__file__):
        main()
