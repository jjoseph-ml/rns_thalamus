from web_v2.config import Config
from web_v2.repositories import (
    MySQLPatientRepository,
    SQLiteBookmarkRepository,
    FSECoGRepository,
    PatientRepository,
    BookmarkRepository,
    ECoGRepository,
)
from web_v2.repositories.net_reorg_spike_bookmark import NetReorgSpikeBookmarkStore
from web_v2.repositories.state_db import StateDB

# Instantiate singletons for the app lifespan
_patient_repo = MySQLPatientRepository()
_bookmark_repo = SQLiteBookmarkRepository(StateDB(Config.get_state_db_path()))
_ecog_repo = FSECoGRepository()
_spike_bookmark_store = NetReorgSpikeBookmarkStore(StateDB(Config.get_state_db_path()))

def get_patient_repo() -> PatientRepository:
    """Dependency injector for patient database access."""
    return _patient_repo

def get_bookmark_repo() -> BookmarkRepository:
    """Dependency injector for bookmarks storage access."""
    return _bookmark_repo

def get_ecog_repo() -> ECoGRepository:
    """Dependency injector for ECoG raw file structures."""
    return _ecog_repo

def get_spike_bookmark_store() -> NetReorgSpikeBookmarkStore:
    """Dependency injector for Net Reorg spike identifications in state.sqlite3."""
    return _spike_bookmark_store
