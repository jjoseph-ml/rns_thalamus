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
logger = logging.getLogger("rns_net_reorg.run_step_3b")

from rns_net_reorg.batch import run_patients
from rns_net_reorg.config import PATIENTS_DIR
from rns_net_reorg.io.npref import is_thalamic_patient
from rns_net_reorg.preproc.npspkdetect import run_npspkdetect_patient

def process_patient(patient_id: str, overwrite: bool = False, allow_non_thalamic: bool = False):
    """Executes Step 3b Desai NPSpikeDetect extraction for a single patient."""
    print("\n" + "=" * 60)
    print(f"Executing Step 3b for Patient ID: {patient_id}")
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
        
    processed = run_npspkdetect_patient(patient_id, overwrite=overwrite)
    print(f"\nStep 3b completed successfully for patient {patient_id}.")
    print(f"Clips processed/generated in this run: {processed}")

    out_dir = PATIENTS_DIR / str(patient_id) / "rns_net_reorg" / "npspkdetect"
    total_npz = len(list(out_dir.glob("NPSpkDetect.*.npz")))
    print(f"Total NPSpkDetect files on disk: {total_npz}")
    print(f"Output directory: {out_dir}\n")

def main():
    parser = argparse.ArgumentParser(description="Run Step 3b of Net Reorg pipeline (Desai NPSpikeDetect Extraction)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--patient", type=str, help="Run NPSpikeDetect extraction for a single specified patient ID")
    group.add_argument("--all", action="store_true", help="Run NPSpikeDetect extraction for all Thalamic patients with directories on disk")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output .npz files (forces re-calculation)")
    parser.add_argument("--allow-non-thalamic", action="store_true",
                        help="Process patients even if localization is not Thalamic")
    
    args = parser.parse_args()
    
    if args.patient:
        process_patient(args.patient, overwrite=args.overwrite, allow_non_thalamic=args.allow_non_thalamic)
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
