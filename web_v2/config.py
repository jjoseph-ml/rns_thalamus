import os
import socket
import sys
from pathlib import Path
from typing import List
from dotenv import load_dotenv

# Path resolution: web_v2/ is the APP_ROOT, repo root holds data_ecog and shared packages
APP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = APP_ROOT.parent

# Load configuration from repo root .env file
ENV_FILE = REPO_ROOT / ".env"
if ENV_FILE.is_file():
    load_dotenv(ENV_FILE)

# Ensure REPO_ROOT is in python path so rns_ecog package is importable
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rns_net_reorg.config import DATA_ROOT as _DATA_ROOT, STATE_DB as _STATE_DB

class Config:
    # Path resolution: web_v2/ is the APP_ROOT, repo root holds data_ecog and shared packages
    APP_ROOT = Path(__file__).resolve().parent
    REPO_ROOT = APP_ROOT.parent

    # Host & Port configuration
    HOST = os.environ.get("RNS_HOST", "0.0.0.0")  # Bind to all interfaces for LAN/VPN access
    PORT = int(os.environ.get("RNS_PORT", "5050"))  # 5002 is used by the legacy project
    PORTAL_URL = os.environ.get("RNS_PORTAL_URL", "").strip()

    @staticmethod
    def lan_ipv4_addresses() -> List[str]:
        """IPv4 addresses other machines on the network can use to reach this host."""
        found: List[str] = []
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                ip = info[4][0]
                if not ip or ip.startswith("127.") or ip.startswith("169.254."):
                    continue
                if ip not in found:
                    found.append(ip)
        except OSError:
            pass
        return found

    @classmethod
    def get_data_root(cls) -> Path:
        """Active data root: the snapshot resolved at import in rns_net_reorg.config (RNS_DATA_PATH)."""
        return _DATA_ROOT

    @classmethod
    def get_patients_dir(cls) -> Path:
        """Returns the directory containing patients datasets."""
        root = cls.get_data_root()
        patients_dir = root / "patients"
        if patients_dir.is_dir():
            return patients_dir
        # Single patient fallback: if root itself has the catalog
        if (root / "metadata" / "catalog.csv").is_file():
            return root.parent
        return root

    @classmethod
    def get_state_db_path(cls) -> Path:
        """Returns the path to state.sqlite3 (annotations), beside data_ecog's parent."""
        return _STATE_DB

    @classmethod
    def get_stim_sessions_csv_path(cls) -> Path:
        """Returns the path to the sessions_with_stimulation_thread.csv file."""
        return cls.get_data_root() / "sessions_with_stimulation_thread.csv"

    # Database configuration (Strictly read-only usage)
    DB_HOST = os.environ.get("DB_HOST", "localhost")
    DB_PORT = int(os.environ.get("DB_PORT", "3306"))
    DB_NAME = os.environ.get("DB_NAME", "rns")
    DB_USER = os.environ.get("DB_USER", "postgres")
    DB_PASSWORD = os.environ.get("DB_PASSWORD", "")

    # Security
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-change-in-production")
