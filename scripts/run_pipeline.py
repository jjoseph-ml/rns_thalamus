import os
import sys
import argparse
import subprocess
from pathlib import Path

# Workspace root
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from rns_net_reorg.config import LL_DUR
from rns_net_reorg.run_log import ACTIVE_ENV_VAR

def run_step(script_name: str, args: list):
    """Executes a pipeline step script as a subprocess with the current Python interpreter."""
    cmd = [sys.executable, "-u", str(WORKSPACE_ROOT / "scripts" / script_name)] + args
    print("\n" + "=" * 60)
    print(f">>> Running: {' '.join(cmd)}")
    print("=" * 60)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env[ACTIVE_ENV_VAR] = "1"

    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    ) as proc:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
            returncode = proc.wait()
        except BaseException:
            proc.kill()
            raise

    if returncode != 0:
        print(f"\n[Error] {script_name} failed with exit code {returncode}")
        sys.exit(returncode)

def main():
    parser = argparse.ArgumentParser(description="Master orchestrator to execute the rns_net_reorg pipeline steps sequentially.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--patient", type=str, help="Run pipeline for a single specified patient ID")
    group.add_argument("--all", action="store_true", help="Run pipeline for all Thalamic patients with directories on disk")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files for Steps 3a-8 (force recalculation). Step 2 always recalculates.")
    parser.add_argument("--allow-non-thalamic", action="store_true",
                        help="Process patients even if localization is not Thalamic")
    # LL_DUR_EXPLORE — forwarded to Steps 3a, 3c, 3d, 5a/5b, 5d, 7 and 8 (Step 8 only with --all).
    parser.add_argument(
        "--ll-dur",
        type=float,
        choices=(0.04, 0.08, 0.16, 0.32),
        default=LL_DUR,
        help="Line-Length window in seconds for Steps 3a, 3c, 3d, 5a/5b, 5d, 7 and 8 (Step 8 only with --all; default: configured LL_DUR)",
    )
    parser.add_argument(
        "--ntf-seed",
        type=int,
        default=None,
        help="Seed forwarded to Step 6 NTF as --seed (default: derived from the patient ID; a given seed is used as is)",
    )
    parser.add_argument(
        "--ntf-workers",
        type=int,
        default=None,
        help="Optional worker count forwarded to Step 6 NTF as --workers",
    )
    parser.add_argument(
        "--glm-seed",
        type=int,
        default=None,
        help="Master seed forwarded to Step 7 Poisson GLM as --seed (default: 0, mixed with the patient ID)",
    )
    parser.add_argument(
        "--horizon-seed",
        type=int,
        default=None,
        help="Optional seed forwarded to Step 8 prediction-horizon as --seed",
    )
    parser.add_argument(
        "--horizon-permutations",
        type=int,
        default=None,
        help="Optional permutation count forwarded to Step 8 as --n-permutations",
    )
    
    args = parser.parse_args()
    
    # Build core arguments (common to all steps)
    core_args = []
    if args.patient:
        core_args += ["--patient", args.patient]
    elif args.all:
        core_args += ["--all"]
    if args.allow_non_thalamic:
        core_args += ["--allow-non-thalamic"]
        
    # Run Step 1: Catalog Load & Validation
    run_step("001_load_raw_data.py", core_args)
    
    # Run Step 2: Stimulation Detection & Blanking
    run_step("002_stim_blanking.py", core_args)
    
    # Run Step 3a: Line-Length Extraction (supports --overwrite)
    ll_args = list(core_args)
    if args.overwrite:
        ll_args += ["--overwrite"]
    # LL_DUR_EXPLORE
    ll_args += ["--ll-dur", str(args.ll_dur)]
    run_step("003_extract_linelength.py", ll_args)
    
    # Run Step 3b: Desai NPSpikeDetect Extraction (supports --overwrite)
    spk_args = list(core_args)
    if args.overwrite:
        spk_args += ["--overwrite"]
    run_step("004_extract_npspkdetect.py", spk_args)
    
    # Run Step 3c: Line-Length Spike Detection (supports --overwrite)
    spk_ll_args = list(core_args)
    if args.overwrite:
        spk_ll_args += ["--overwrite"]
    # LL_DUR_EXPLORE
    spk_ll_args += ["--ll-dur", str(args.ll_dur)]
    run_step("005_extract_ll_spikes.py", spk_ll_args)

    # Run Step 3d: Patient-level pre-trigger feature aggregation
    aggregate_args = list(core_args)
    if args.overwrite:
        aggregate_args += ["--overwrite"]
    # LL_DUR_EXPLORE
    aggregate_args += ["--ll-dur", str(args.ll_dur)]
    run_step("006_aggregate_pretrigger_features.py", aggregate_args)

    # Run Step 4: Morlet wavelet extraction
    wavelet_args = list(core_args)
    if args.overwrite:
        wavelet_args += ["--overwrite"]
    run_step("007_extract_wavelets.py", wavelet_args)

    # Run Step 5a/5b: per-clip PLV (+ despiked) for Pre_Trigger and Full
    plv_args = list(core_args)
    if args.overwrite:
        plv_args += ["--overwrite"]
    plv_args += ["--ll-dur", str(args.ll_dur)]
    run_step("008_extract_plv.py", plv_args)

    # Run Step 5c: patient-level PLV aggregation
    plv_agg_args = list(core_args)
    if args.overwrite:
        plv_agg_args += ["--overwrite"]
    run_step("009_aggregate_plv.py", plv_agg_args)

    # Run Step 5d: daily LL features + exploratory daily PLV summaries
    daily_args = list(core_args)
    if args.overwrite:
        daily_args += ["--overwrite"]
    daily_args += ["--ll-dur", str(args.ll_dur)]
    run_step("010_resample_daily_features.py", daily_args)

    ntf_args = list(core_args)
    if args.overwrite:
        ntf_args += ["--overwrite"]
    if args.ntf_seed is not None:
        ntf_args += ["--seed", str(args.ntf_seed)]
    if args.ntf_workers is not None:
        ntf_args += ["--workers", str(args.ntf_workers)]
    run_step("011_factorize_ntf.py", ntf_args)

    glm_args = list(core_args)
    if args.overwrite:
        glm_args += ["--overwrite"]
    glm_args += ["--ll-dur", str(args.ll_dur)]
    if args.glm_seed is not None:
        glm_args += ["--seed", str(args.glm_seed)]
    run_step("012_fit_poisson_glm.py", glm_args)

    # Step 8 depends on Steps 2, 3d, 5c and labels, not Step 7. Cohort-only.
    # It runs last so its failure cannot stop 5d, 6 and 7.
    if args.all:
        horizon_args = ["--all"]
        if args.overwrite:
            horizon_args += ["--overwrite"]
        if args.allow_non_thalamic:
            horizon_args += ["--allow-non-thalamic"]
        horizon_args += ["--ll-dur", str(args.ll_dur)]
        if args.horizon_seed is not None:
            horizon_args += ["--seed", str(args.horizon_seed)]
        if args.horizon_permutations is not None:
            horizon_args += ["--n-permutations", str(args.horizon_permutations)]
        run_step("013_fit_prediction_horizon.py", horizon_args)
    else:
        print("\nSkipping Step 8 prediction-horizon association (requires --all).\n")

    print("\n" + "=" * 60)
    print("Master Pipeline execution completed successfully!")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    from rns_net_reorg.run_log import tee_run_log

    with tee_run_log(__file__):
        main()
