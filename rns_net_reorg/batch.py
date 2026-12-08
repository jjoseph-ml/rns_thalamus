"""Run one pipeline step across patients and collect the failures."""

from __future__ import annotations

import hashlib
import logging
from typing import Optional


logger = logging.getLogger("rns_net_reorg")


def derive_patient_seed(master_seed: Optional[int], patient_id: str) -> int:
    """Derive one deterministic RNG seed per patient from a master seed."""
    if master_seed is None:
        master_seed = 0
    digest = hashlib.sha256(f"{int(master_seed)}:{patient_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def run_patients(patient_ids, process_one) -> list[str]:
    """Run process_one for each ID. Return the IDs that raised.

    One patient's exception must not stop the others. The caller exits
    non-zero from the returned list, so the failure is not hidden.
    KeyboardInterrupt and SystemExit propagate.
    """

    failed: list[str] = []
    for patient_id in patient_ids:
        try:
            process_one(patient_id)
        except Exception:
            logger.exception("patient %s failed", patient_id)
            failed.append(str(patient_id))
    if failed:
        print("Failed patient IDs: " + ", ".join(failed))
    return failed
