import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

from rns_net_reorg.config import LL_DUR
from rns_net_reorg.modeling.prediction_horizon import (
    MIN_N_PERMUTATIONS_RELEASE,
    N_PERMUTATIONS_DEFAULT,
    PredictionHorizonError,
    run_prediction_horizon_cohort,
)


def _parse_n_permutations(value: str) -> int:
    parsed = int(value)
    if parsed < MIN_N_PERMUTATIONS_RELEASE:
        raise argparse.ArgumentTypeError(
            f"--n-permutations must be >= {MIN_N_PERMUTATIONS_RELEASE} for a release run"
        )
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run Step 8 of Net Reorg pipeline "
            "(cohort prediction-horizon Binomial association; --all required)"
        )
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Fit the cohort using all Thalamic patients with directories on disk",
    )
    parser.add_argument(
        "--patient",
        type=str,
        default=None,
        help="Rejected: Step 8 is cohort-only",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild Step 8 artifacts even when content hashes match",
    )
    parser.add_argument(
        "--allow-non-thalamic",
        action="store_true",
        help="Include patients even if localization is not Thalamic",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Master seed for permutation child streams",
    )
    parser.add_argument(
        "--n-permutations",
        type=_parse_n_permutations,
        default=N_PERMUTATIONS_DEFAULT,
        help=f"Patient-level response permutations (minimum {MIN_N_PERMUTATIONS_RELEASE})",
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
        parser.error("Step 8 is cohort-only; use --all (direct --patient is rejected)")
    if not args.all:
        parser.error("--all is required for Step 8")

    try:
        result = run_prediction_horizon_cohort(
            overwrite=args.overwrite,
            allow_non_thalamic=args.allow_non_thalamic,
            seed=args.seed,
            n_permutations=args.n_permutations,
            ll_dur=args.ll_dur,
        )
    except PredictionHorizonError as exc:
        print(f"[Error] Step 8 failed: {exc}")
        sys.exit(1)

    action = "reused" if result.reused else "wrote"
    print(
        f"Step 8 {action} patients={result.n_patients} "
        f"primary_cells={result.n_eligible_primary_cells} "
        f"seed={args.seed} permutations={args.n_permutations}"
    )
    print(f"Run directory: {result.run_dir}")
    print(f"LATEST: {result.latest_path}")
    for warning in result.warnings:
        print(f"  warning: {warning}")


if __name__ == "__main__":
    from rns_net_reorg.run_log import tee_run_log

    with tee_run_log(__file__):
        main()
