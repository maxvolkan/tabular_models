"""Cached access to the NASA OSDR public APIs.

Docs: https://www.nasa.gov/reference/osdr-public-api/

Files are downloaded once into ``data_dir() / "raw" / <OSD-ID>`` and reused on
later calls, so notebooks work offline after the first run and don't hammer OSDR.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import requests

DATA_API = "https://osdr.nasa.gov/geode-py/ws/studies/{osd_id}/download"
META_API = "https://osdr.nasa.gov/osdr/data/osd/meta/{osd_num}"


def data_dir() -> Path:
    """Root data directory.

    ``$TABULAR_MODELS_DATA_DIR`` if set; otherwise ``<repo>/data`` where the repo
    is the nearest parent of cwd containing ``pyproject.toml`` (so notebooks run
    from ``notebooks/`` share one cache); otherwise ``./data`` (e.g. Colab).
    """
    if env := os.environ.get("TABULAR_MODELS_DATA_DIR"):
        return Path(env)
    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if (parent / "pyproject.toml").is_file():
            return parent / "data"
    return cwd / "data"


def _osd_id(osd: str | int) -> str:
    return osd if isinstance(osd, str) and osd.startswith("OSD-") else f"OSD-{osd}"


def _download(url: str, dest: Path, params: dict | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, params=params, timeout=120)
    resp.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(resp.content)
    tmp.replace(dest)
    return dest


def fetch_study_file(osd: str | int, filename: str, *, refresh: bool = False) -> Path:
    """Download one file from an OSDR study's data manager (cached)."""
    osd_id = _osd_id(osd)
    dest = data_dir() / "raw" / osd_id / filename
    if dest.is_file() and not refresh:
        return dest
    return _download(
        DATA_API.format(osd_id=osd_id),
        dest,
        params={"source": "datamanager", "file": filename},
    )


def fetch_study_metadata(osd: str | int, *, refresh: bool = False) -> dict:
    """Study metadata JSON (ISA-Tab samples, characteristics, factors), cached."""
    osd_id = _osd_id(osd)
    dest = data_dir() / "raw" / osd_id / "metadata.json"
    if not dest.is_file() or refresh:
        _download(META_API.format(osd_num=osd_id.removeprefix("OSD-")), dest)
    return json.loads(dest.read_text())
