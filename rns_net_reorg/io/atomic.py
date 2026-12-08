"""Atomic ``.npz`` writes."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import numpy as np


def save_npz_atomic(path: Path | str, /, **arrays) -> None:
    """Write ``arrays`` to ``path`` by renaming a temp file in the same folder."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
