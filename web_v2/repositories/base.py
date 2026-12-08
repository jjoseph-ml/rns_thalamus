from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Set

class PatientRepository(ABC):
    @abstractmethod
    def list_patients(self, ids_with_data: Set[str]) -> List[Dict]:
        """
        Return list of patient dictionaries from the patient metadata store.
        Each dict has: patient_id, first_name, middle_name, last_name, and localization.
        """
        pass

    @abstractmethod
    def get_patient_by_id(self, patient_id: str) -> Optional[Dict]:
        """Return a single patient dictionary by ID, or None if not found."""
        pass


class BookmarkRepository(ABC):
    @abstractmethod
    def load_bookmarks(self) -> List[Dict]:
        """Return all bookmark dictionaries (read-only scans)."""
        pass

    @abstractmethod
    def get_bookmark(self, bookmark_type: str, patient_id, session_id, channel=None, time_sec=None) -> Optional[Dict]:
        """Return one bookmark by identity, or None."""
        pass

    @abstractmethod
    def upsert_bookmark(self, entry: Dict) -> Dict:
        """Insert or replace one bookmark, keeping the existing created_at. Returns the stored dict."""
        pass

    @abstractmethod
    def delete_bookmark(self, bookmark_type: str, patient_id, session_id, channel=None, time_sec=None) -> None:
        """Delete one bookmark by identity. Missing rows are a no-op."""
        pass


class ECoGRepository(ABC):
    @abstractmethod
    def list_patient_ids(self) -> List[str]:
        """Return sorted list of patient IDs found in the filesystem data root."""
        pass

    @abstractmethod
    def get_patient_folder(self, patient_id: str) -> Optional[Path]:
        """Return Path to patient folder, or None if not found."""
        pass

    @abstractmethod
    def get_catalog_and_dat_folder(self, patient_id: str) -> Tuple[Optional[Path], Optional[Path]]:
        """Return (catalog_csv_path, dat_raw_folder) for the given patient_id."""
        pass

    @abstractmethod
    def get_hvlt_dates(self, patient_id: str) -> List[str]:
        """Return list of HVLT visit dates (YYYY-MM-DD) for a patient from RNS_Joined.csv."""
        pass

    @abstractmethod
    def get_session_info(self, patient_id: str, session_id: int) -> Optional[Dict]:
        """Return session dictionary or None for given patient and session ID."""
        pass

    @abstractmethod
    def load_stim_session_ids(self) -> Set[Tuple[str, int]]:
        """Return set of (patient_id_str, session_id_int) excluded for stimulation."""
        pass
