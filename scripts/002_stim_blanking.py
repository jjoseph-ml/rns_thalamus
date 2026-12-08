import os
import sys
import logging
import argparse
from pathlib import Path

# Add workspace root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Initialize standard logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("rns_net_reorg.run_step_2")

from rns_net_reorg.batch import run_patients
from rns_net_reorg.config import PATIENTS_DIR
from rns_net_reorg.io.npref import is_thalamic_patient
from rns_net_reorg.preproc.stim_blank import run_stim_detection_patient

def process_patient(patient_id: str, allow_non_thalamic: bool = False):
    """Executes Step 2 stimulation detection for a single patient."""
    print("\n" + "=" * 60)
    print(f"Executing Step 2 for Patient ID: {patient_id}")
    print("=" * 60)
    
    print(f"Checking if patient {patient_id} is a Thalamic patient...")
    is_thal = is_thalamic_patient(patient_id)
    print(f"Result: {is_thal}\n")
    
    if not is_thal:
        if allow_non_thalamic:
            print(f"Patient {patient_id} is not Thalamic; proceeding due to --allow-non-thalamic.\n")
        else:
            print(f"Skipping Patient {patient_id} because localization is not Thalamic.\n")
            return
        
    df_out = run_stim_detection_patient(patient_id)
    print(f"\nStep 2 completed successfully for patient {patient_id}.")
    print(f"Detected segments total: {len(df_out)}")
    if not df_out.empty:
        print("First 5 detected segments summary:")
        print(df_out.head(5)[["Filename", "StimOnset_ix", "StimOffset_ix"]])

    pkl_path = PATIENTS_DIR / str(patient_id) / "rns_net_reorg" / "stim_detect" / f"Summary.Stim_Detect.{patient_id}.pkl"
    print(f"Saved database path: {pkl_path}\n")

def main():
    parser = argparse.ArgumentParser(description="Run Step 2 of Net Reorg pipeline (Stimulation Detection & Blanking/Interpolation)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--patient", type=str, help="Run stimulation detection for a single specified patient ID")
    group.add_argument("--all", action="store_true", help="Run stimulation detection for all Thalamic patients with directories on disk")
    parser.add_argument("--allow-non-thalamic", action="store_true",
                        help="Process patients even if localization is not Thalamic")
    
    args = parser.parse_args()
    
    if args.patient:
        process_patient(args.patient, allow_non_thalamic=args.allow_non_thalamic)
    elif args.all:
        if not PATIENTS_DIR.exists():
            print(f"Error: Patients directory not found at {PATIENTS_DIR}")
            sys.exit(1)
            
        # Dynamically discover patient subdirectories (numeric names only)
        patient_ids = sorted([
            d.name for d in PATIENTS_DIR.iterdir()
            if d.is_dir() and d.name.isdigit()
        ])
        
        if not patient_ids:
            print(f"No numeric patient subdirectories found under {PATIENTS_DIR}")
            return
            
        print(f"Discovered patient directories: {', '.join(patient_ids)}")
        
        failed = run_patients(
            patient_ids,
            lambda patient_id: process_patient(
                patient_id, allow_non_thalamic=args.allow_non_thalamic
            ),
        )
        if failed:
            sys.exit(1)

if __name__ == "__main__":
    from rns_net_reorg.run_log import tee_run_log

    with tee_run_log(__file__):
        main()
