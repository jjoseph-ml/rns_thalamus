"""Web entry point for the shared thumbnail cache (rns_ecog.thumbnails)."""
import os

from rns_ecog.thumbnails import session_thumbnail


def patient_session_thumbnail(ecog_repo, patient_id, session_id) -> bytes:
    """PNG for a patient's session. Raises LookupError (patient, catalog, or session missing)."""
    patient_folder = ecog_repo.get_patient_folder(patient_id)
    catalog_path, dat_folder = ecog_repo.get_catalog_and_dat_folder(patient_id)
    if patient_folder is None or catalog_path is None or not os.path.isfile(catalog_path):
        raise LookupError("Patient not found")
    png, _ = session_thumbnail(patient_folder, catalog_path, dat_folder, session_id)
    return png
