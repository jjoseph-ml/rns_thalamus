import os
from pathlib import Path

from dotenv import load_dotenv

# Package and project root directory
PACKAGE_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PACKAGE_ROOT.parent

# Project .env; variables already set in the process environment take precedence
load_dotenv(WORKSPACE_ROOT / ".env")


def resolve_data_root() -> Path:
    """Return the ECoG data root (the directory containing patients/).

    RNS_DATA_PATH may name the root, a patients/ folder, or one patient folder;
    the latter two normalize to the enclosing root. Pure path logic: no writes.
    """
    raw = os.environ.get("RNS_DATA_PATH", "").strip()
    if raw:
        base = Path(raw).expanduser()
        if not base.is_absolute():
            base = WORKSPACE_ROOT / base
    else:
        base = WORKSPACE_ROOT.parent / "RNS_Thalamus_data" / "data_ecog"
    base = base.resolve()

    project = WORKSPACE_ROOT.resolve()
    if base == project or project in base.parents:
        raise ValueError(
            f"Data root {base} is inside the project {project}. Set RNS_DATA_PATH in .env "
            "to a folder outside the project"
        )

    if base.name == "patients":
        return base.parent
    if base.parent.name == "patients":
        return base.parent.parent
    if (base / "metadata" / "catalog.csv").is_file():
        return base.parent
    return base


def ensure_data_root() -> Path:
    """Return the data root, or raise if it does not exist yet (use at startup/first use)."""
    root = DATA_ROOT
    if not root.is_dir():
        raise FileNotFoundError(
            f"Data root not found: {root}. Create it, or set RNS_DATA_PATH in .env "
            "to the folder containing patients/."
        )
    return root


# External storage root: data/, clinical/, data_hvlt/ live beside data_ecog/
DATA_ROOT = resolve_data_root()
EXTERNAL_ROOT = DATA_ROOT.parent
SOURCE_DATA_DIR = EXTERNAL_ROOT / "data"  # original NeuroPace exports; never modified
CLINICAL_DIR = EXTERNAL_ROOT / "clinical"
HVLT_CSV = EXTERNAL_ROOT / "data_hvlt" / "RNS_Joined.csv"
STATE_DB = EXTERNAL_ROOT / "state.sqlite3"  # annotations (bookmarks, spike identifications)

# Patient data directories
PATIENTS_DIR = DATA_ROOT / "patients"

# Stimulation detection and blanking parameters
STIM_HOLD_SAMPLE = 10
STIM_PAD_SAMPLE_SEC = 1.0  # padding duration (was 100ms in reference code)

# Line-length parameters
LL_DUR = 0.04  # 40ms sliding window duration
PRETRIGGER_EPOCH_SEC = 30.0  # first N seconds of each clip used as the Pre_Trigger epoch

# Desai NPSpikeDetect parameters
DESAI_WP = [10, 100]  # Passband WP (Hz)
DESAI_WS = [8, 102]  # Stopband WS (Hz)
DESAI_GPASS = 3  # Passband max loss (dB)
DESAI_GSTOP = 60  # Stopband min attenuation (dB)
DESAI_THRESHOLDS = [
    t / 2.0 for t in range(2, 41)
]  # equivalent to [1.0, 1.5, ..., 20.0]
