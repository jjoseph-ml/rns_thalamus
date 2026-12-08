import csv
import logging
from pathlib import Path
from typing import List, Tuple, Set, Optional, Dict
import pandas as pd
from datetime import datetime
from rns_net_reorg.config import HVLT_CSV
from web_v2.config import Config
from web_v2.repositories.base import ECoGRepository

logger = logging.getLogger("web_v2.repository.ecog")

class FSECoGRepository(ECoGRepository):
    def __init__(self):
        self._stim_session_ids_cache: Optional[Set[Tuple[str, int]]] = None

    def list_patient_ids(self) -> List[str]:
        """Return sorted list of patient IDs (folders under data_root/patients with catalog.csv)."""
        root = Config.get_data_root()
        patients_dir = root / "patients"
        
        if not patients_dir.is_dir():
            # Single patient layout: check if root contains metadata/catalog.csv
            if (root / "metadata" / "catalog.csv").is_file():
                return [root.name]
            return []
            
        ids = []
        for path in patients_dir.iterdir():
            if path.is_dir() and (path / "metadata" / "catalog.csv").is_file():
                ids.append(path.name)
        return sorted(ids)

    def get_patient_folder(self, patient_id: str) -> Optional[Path]:
        """Return Path to patient folder, or None if not found."""
        root = Config.get_data_root()
        patients_dir = root / "patients"
        
        if patients_dir.is_dir():
            folder = patients_dir / patient_id
            if folder.is_dir() and (folder / "metadata" / "catalog.csv").is_file():
                return folder
            return None
            
        # Single patient layout fallback
        if patient_id == root.name and (root / "metadata" / "catalog.csv").is_file():
            return root
        return None

    def get_catalog_and_dat_folder(self, patient_id: str) -> Tuple[Optional[Path], Optional[Path]]:
        """Return (catalog_csv_path, dat_raw_folder) for the given patient_id."""
        folder = self.get_patient_folder(patient_id)
        if folder is None:
            return None, None
        return folder / "metadata" / "catalog.csv", folder / "raw"

    def get_hvlt_dates(self, patient_id: str) -> List[str]:
        """Return list of HVLT visit dates (YYYY-MM-DD) for a patient from RNS_Joined.csv."""
        csv_path = HVLT_CSV
        if not csv_path.is_file():
            return []

        dates = []
        try:
            df = pd.read_csv(csv_path, low_memory=False)
            if "Patient_Id" not in df.columns:
                return []

            def match_pid(val):
                if pd.isna(val):
                    return False
                try:
                    # Numeric comparison
                    if float(val) == float(patient_id):
                        return True
                except (ValueError, TypeError):
                    pass
                return str(val).strip() == str(patient_id).strip()

            row = df[df["Patient_Id"].apply(match_pid)]
            if not row.empty:
                for col in ["Date of V1", "Date of V2"]:
                    if col in row.columns:
                        val = row.iloc[0][col]
                        if pd.notna(val) and str(val).strip():
                            # Convert format
                            v_str = str(val).strip()
                            for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
                                try:
                                    dt = datetime.strptime(v_str, fmt)
                                    dates.append(dt.strftime("%Y-%m-%d"))
                                    break
                                except ValueError:
                                    continue
        except Exception as e:
            logger.warning("Error reading HVLT dates for %s: %s", patient_id, e)

        return sorted(list(set(dates)))

    def get_session_info(self, patient_id: str, session_id: int) -> Optional[Dict]:
        """Return session dictionary or None for given patient and session ID."""
        catalog_path, dat_folder = self.get_catalog_and_dat_folder(patient_id)
        if catalog_path is None or not catalog_path.is_file():
            return None
        from rns_ecog import list_available_sessions
        sessions = list_available_sessions(str(catalog_path), str(dat_folder))
        return next((s for s in sessions if s["index"] == session_id), None)

    def load_stim_session_ids(self) -> Set[Tuple[str, int]]:
        """Return set of (patient_id_str, session_id_int) from sessions_with_stimulation_thread.csv."""
        if self._stim_session_ids_cache is not None:
            return self._stim_session_ids_cache
            
        path = Config.get_stim_sessions_csv_path()
        out = set()
        if not path.is_file():
            self._stim_session_ids_cache = out
            return out
            
        try:
            with open(path, newline="", encoding="utf-8") as f:
                r = csv.DictReader(f)
                for row in r:
                    try:
                        pid = str(row.get("patient_id", ""))
                        sid = int(row.get("session_id", -1))
                        if pid and sid >= 0:
                            out.add((pid, sid))
                    except (ValueError, TypeError):
                        continue
        except (OSError, csv.Error) as e:
            logger.warning("Could not read stim sessions CSV list: %s", e)
            
        self._stim_session_ids_cache = out
        return out
