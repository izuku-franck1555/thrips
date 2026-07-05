"""Small IO helpers used across the Phase 4 pipeline."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pandas as pd

from scripts.phase4.config import THRIPS_CLEANED_PATH


def read_phase1_occurrences(path: Path = THRIPS_CLEANED_PATH) -> pd.DataFrame:
    """Load the frozen Phase 1 cleaned occurrence parquet."""
    return pd.read_parquet(path)


def write_json(path: Path, payload: dict) -> None:
    """Write a JSON file with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def read_json(path: Path) -> dict:
    """Read a JSON document from disk."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the MD5 checksum of a local file."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()
