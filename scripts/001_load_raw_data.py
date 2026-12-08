import os
import sys
import argparse
from pathlib import Path

# Add workspace root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rns_net_reorg.batch import run_patients
from rns_net_reorg.config import PATIENTS_DIR
from rns_net_reorg.io.npref import is_thalamic_patient
from rns_net_reorg.io.catalog import load_catalog, build_data_dict

def run_for_patient(patient_id: str, allow_non_thalamic: bool = False):
    """Executes Step 1 validation for a single patient."""
    print("=" * 60)
    print(f"Processing Patient ID: {patient_id}")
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
        
    print(f"Loading catalog for patient {patient_id}...")
    df_cat = load_catalog(patient_id)
    print(f"Loaded catalog containing {len(df_cat)} rows.")
    print("Catalog Columns:")
    print(df_cat.columns.tolist())
    print("\nFirst 3 rows of catalog:")
    print(df_cat.head(3)[["Filename", "ECoG trigger", "Sampling rate", "Raw UTC Timestamp"]])

    # Find first row with a dat file actually on disk
    first_row = None
    for _, row in df_cat.iterrows():
        filename = row["Filename"]
        dat_path = PATIENTS_DIR / patient_id / "raw" / filename
        if dat_path.is_file():
            first_row = row
            break

    if first_row is None:
        print("No matching binary .dat files found on disk for this patient's catalog.\n")
        return

    print(f"\nFound available clip: {first_row['Filename']}. Loading...")
    data_dict = build_data_dict(patient_id, first_row)

    print("\nSuccessfully built data_dict:")
    print(f"  Signal shape:   {data_dict['signal'].shape}")
    print(f"  Signal range:   [{data_dict['signal'].min()}, {data_dict['signal'].max()}]")
    print(f"  Channel labels: {data_dict['channel']['label']}")
    print(f"  Axis order:     {data_dict['axis_ord']}")
    print(f"  Time range:     {data_dict['sample']['timestamp'][0]} to {data_dict['sample']['timestamp'][-1]} (UTC epoch seconds)\n")

def main():
    parser = argparse.ArgumentParser(description="Run Step 1 of Net Reorg pipeline (Load Catalog & Read Raw Data)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--patient", type=str, help="Run for a single specified patient ID")
    group.add_argument("--all", action="store_true", help="Run for all Thalamic patients with directories on disk")
    parser.add_argument("--allow-non-thalamic", action="store_true",
                        help="Process patients even if localization is not Thalamic")
    
    args = parser.parse_args()
    
    if args.patient:
        run_for_patient(args.patient, allow_non_thalamic=args.allow_non_thalamic)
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
            lambda patient_id: run_for_patient(
                patient_id, allow_non_thalamic=args.allow_non_thalamic
            ),
        )
        if failed:
            sys.exit(1)

if __name__ == "__main__":
    from rns_net_reorg.run_log import tee_run_log

    with tee_run_log(__file__):
        main()
