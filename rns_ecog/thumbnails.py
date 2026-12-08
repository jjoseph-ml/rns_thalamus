"""Thumbnail cache for raw ECoG sessions (one renderer for web routes and the CLI).

Layout: <patient>/cache/thumbnails/<session_id>_<render_key>_<source_sig>.png
  render_key  -- renderer version and every image-affecting setting
  source_sig  -- fingerprint of the catalog and the raw .dat (mtime_ns and size of each)
A changed source or setting yields a different name, so a cached file is used only when its
exact name matches. Publishing never deletes. Superseded files are removed only by prune_superseded
(CLI --prune), an offline maintenance step that requires all writers stopped and sources stable.
Unversioned <session_id>.png files are never read.
"""
import hashlib
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Optional, Set, Tuple

import pandas as pd

from rns_ecog.core import load_ecog_as_mne_raw, normalize_catalog
from rns_ecog.plotting import plot_raw_shared_scale_fixed_to_png_bytes

logger = logging.getLogger("rns_ecog.thumbnails")

RENDERER_VERSION = 1  # bump when the rendered output changes
DPI = 60
Y_HALF = 300.0  # gain 1, matches the Plotly modal scale
FIG_WIDTH_IN = 10
FIG_HEIGHT_PER_CHANNEL_IN = 2.0
FIG_MAX_HEIGHT_IN = 3.0
CACHE_SUBDIR = Path("cache") / "thumbnails"


class SessionNotFound(LookupError):
    """No catalog row, or the raw .dat is missing, for this session id."""


def render_key() -> str:
    """Renderer version plus every image-affecting setting."""
    settings = {
        "renderer": RENDERER_VERSION, "dpi": DPI, "y_half": Y_HALF, "width": FIG_WIDTH_IN,
        "height_per_channel": FIG_HEIGHT_PER_CHANNEL_IN, "height_max": FIG_MAX_HEIGHT_IN,
    }
    return hashlib.sha256(repr(sorted(settings.items())).encode()).hexdigest()[:12]


def _source_sig(catalog_stat: os.stat_result, raw_stat: os.stat_result) -> str:
    text = f"{catalog_stat.st_mtime_ns}:{catalog_stat.st_size}:{raw_stat.st_mtime_ns}:{raw_stat.st_size}"
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _cache_name(session_id: int, sig: str) -> str:
    return f"{int(session_id)}_{render_key()}_{sig}.png"


def _catalog_filename(catalog_path, session_id: int) -> str:
    df = normalize_catalog(pd.read_csv(catalog_path))
    if not 0 <= session_id < len(df):
        raise SessionNotFound(f"Session {session_id} not in catalog")
    return str(df.iloc[session_id]["Filename"])


def _dat_index(dat_folder) -> dict:
    """basename -> path for every .dat under dat_folder (one walk)."""
    out = {}
    for root, _, files in os.walk(dat_folder):
        for name in files:
            if name.lower().endswith(".dat"):
                out.setdefault(name, Path(root) / name)
    return out


def _find_raw(dat_folder, filename: str, index: Optional[dict] = None) -> Optional[Path]:
    """Direct path first, else basename under the tree: the same rule as list_available_sessions."""
    direct = Path(dat_folder) / filename
    if direct.is_file():
        return direct
    if index is None:
        index = _dat_index(dat_folder)
    return index.get(os.path.basename(filename))


def _locate(catalog_path, dat_folder, session_id: int) -> Tuple[Path, str]:
    raw = _find_raw(dat_folder, _catalog_filename(catalog_path, session_id))
    if raw is None:
        raise SessionNotFound(f"Raw .dat for session {session_id} missing")
    return raw, _source_sig(os.stat(catalog_path), os.stat(raw))


def cache_file(patient_folder, catalog_path, dat_folder, session_id: int) -> Path:
    """Where this session's current thumbnail lives (whether or not it exists yet)."""
    _, sig = _locate(catalog_path, dat_folder, session_id)
    return Path(patient_folder) / CACHE_SUBDIR / _cache_name(session_id, sig)


def render_session_png(catalog_path, dat_folder, session_id: int) -> bytes:
    """The one thumbnail renderer: used by the web routes and scripts/generate_thumbnails.py."""
    raw = load_ecog_as_mne_raw(str(catalog_path), str(dat_folder), session_index=session_id)
    duration_sec = float(raw.times[-1] - raw.times[0]) if len(raw.times) > 1 else 5.0
    n_chan = len(raw.ch_names)
    return plot_raw_shared_scale_fixed_to_png_bytes(
        raw, sec=duration_sec, dpi=DPI, stim_segments=None,
        y_min=-Y_HALF, y_max=Y_HALF, y_axis_percent=True,
        figsize=(FIG_WIDTH_IN, min(FIG_HEIGHT_PER_CHANNEL_IN * n_chan, FIG_MAX_HEIGHT_IN)),
    )


def _replace_with_retry(src, dst, attempts: int = 10) -> None:
    """Windows refuses os.replace while another thread or process has dst open; retry briefly."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.02 * (attempt + 1))


def _store(path: Path, png: bytes) -> None:
    """Publish with a unique temp file in the destination folder, then atomic replace. Never deletes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(png)
        _replace_with_retry(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def session_thumbnail(patient_folder, catalog_path, dat_folder, session_id: int,
                      *, force: bool = False, strict: bool = False) -> Tuple[bytes, bool]:
    """Return (png, rendered). Cache hit: read the file for the current name. Miss or force: render, store.

    Cache read failures are logged and treated as a miss. Storage failure is logged and the PNG is
    still returned, unless strict (CLI), which raises. Render failures always propagate.
    Raises SessionNotFound for a bad session id or a missing .dat.
    """
    raw, sig = _locate(catalog_path, dat_folder, session_id)
    path = Path(patient_folder) / CACHE_SUBDIR / _cache_name(session_id, sig)
    if not force:
        try:
            return path.read_bytes(), False
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("Cached thumbnail unreadable, rendering: %s: %s", path, exc)
    png = render_session_png(catalog_path, dat_folder, session_id)
    try:
        _store(path, png)
    except OSError as exc:
        if strict:
            raise
        logger.warning("Thumbnail rendered but not cached at %s: %s", path, exc)
    return png, True


def prune_superseded(patient_folder, catalog_path, dat_folder, session_id: int) -> int:
    """Remove this session's thumbnails whose name is not current. Run by the CLI only; returns the count."""
    current = cache_file(patient_folder, catalog_path, dat_folder, session_id).name
    removed = 0
    for old in (Path(patient_folder) / CACHE_SUBDIR).glob(f"{int(session_id)}_*.png"):
        if old.name != current:
            try:
                old.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def session_availability(catalog_path, dat_folder) -> Tuple[Set[int], bool]:
    """Catalog row indices whose raw .dat resolves (flat or nested), and whether any .dat exists at all."""
    if catalog_path is None or dat_folder is None:
        return set(), False
    index = _dat_index(dat_folder)
    df = normalize_catalog(pd.read_csv(catalog_path))
    available = {i for i, fn in enumerate(df["Filename"]) if _find_raw(dat_folder, str(fn), index) is not None}
    return available, bool(index)


def fresh_session_ids(patient_folder, catalog_path, dat_folder) -> Set[int]:
    """Batched availability: session ids whose current-name thumbnail exists.

    Resolves recordings exactly as rendering does (direct, then nested). Cost: one listing of the
    cache folder, one walk of the raw tree, one catalog read, one stat per recording.
    """
    try:
        cached = set(os.listdir(Path(patient_folder) / CACHE_SUBDIR))
    except FileNotFoundError:
        return set()
    df = normalize_catalog(pd.read_csv(catalog_path))
    cat_stat = os.stat(catalog_path)
    index = _dat_index(dat_folder)
    out = set()
    for i, filename in enumerate(df["Filename"]):
        raw = _find_raw(dat_folder, str(filename), index)
        if raw is not None and _cache_name(i, _source_sig(cat_stat, os.stat(raw))) in cached:
            out.add(i)
    return out
