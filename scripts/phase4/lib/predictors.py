"""WorldClim predictor catalog, downloads, and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import zipfile

import numpy as np
import rasterio
import requests

from scripts.phase4.config import (
    FUTURE_GCMS,
    PREDICTOR_DIR,
    PREDICTOR_DOWNLOAD_MANIFEST_PATH,
    SCENARIOS,
    WORLDCLIM_CURRENT_ARCHIVE_PATH,
    WORLDCLIM_CURRENT_EXTRACTED_DIR,
    WORLDCLIM_CURRENT_ARCHIVE_URL,
    WORLDCLIM_CURRENT_TIF_PATH,
    worldclim_cmip6_path,
    worldclim_cmip6_url,
)
from scripts.phase4.lib.io import file_md5, read_json, write_json


@dataclass(frozen=True)
class PredictorFileSpec:
    """One remote predictor artifact and its locked local destination."""

    key: str
    url: str
    local_path: Path
    archive: bool = False


def predictor_specs() -> list[PredictorFileSpec]:
    """Return the full locked predictor catalog for Phase 4."""
    specs = [
        PredictorFileSpec(
            key="current",
            url=WORLDCLIM_CURRENT_ARCHIVE_URL,
            local_path=WORLDCLIM_CURRENT_ARCHIVE_PATH,
            archive=True,
        )
    ]
    for scenario, meta in SCENARIOS.items():
        if scenario == "current":
            continue
        ssp = scenario.split("_")[0].replace("ssp", "")
        period = "2041-2060" if meta["period"] == "2041-2060" else "2061-2080"
        for gcm in FUTURE_GCMS:
            specs.append(
                PredictorFileSpec(
                    key=f"{scenario}_{gcm}",
                    url=worldclim_cmip6_url(gcm, ssp, period),
                    local_path=worldclim_cmip6_path(gcm, ssp, period),
                )
            )
    return specs


def _timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_download_manifest() -> dict:
    """Load the local predictor download manifest if present."""
    if not PREDICTOR_DOWNLOAD_MANIFEST_PATH.exists():
        return {}
    return read_json(PREDICTOR_DOWNLOAD_MANIFEST_PATH)


def save_download_manifest(payload: dict) -> None:
    """Persist the local predictor download manifest."""
    write_json(PREDICTOR_DOWNLOAD_MANIFEST_PATH, payload)


def probe_remote_file(spec: PredictorFileSpec, session: requests.Session | None = None) -> dict[str, object]:
    """Read the authoritative remote headers for one predictor file."""
    session = session or requests.Session()
    response = session.head(spec.url, allow_redirects=True, timeout=60)
    response.raise_for_status()
    return {
        "url": spec.url,
        "content_length": int(response.headers.get("Content-Length", 0)),
        "etag": response.headers.get("ETag"),
        "last_modified": response.headers.get("Last-Modified"),
        "accept_ranges": response.headers.get("Accept-Ranges"),
        "content_type": response.headers.get("Content-Type"),
    }


def download_file(
    spec: PredictorFileSpec,
    *,
    session: requests.Session | None = None,
    chunk_size: int = 8 * 1024 * 1024,
) -> dict[str, object]:
    """Download one predictor with resume support and local checksum recording."""
    session = session or requests.Session()
    spec.local_path.parent.mkdir(parents=True, exist_ok=True)
    remote: dict[str, object] | None = None
    remote_error: Exception | None = None
    try:
        remote = probe_remote_file(spec, session=session)
    except requests.RequestException as exc:
        remote_error = exc
        if not spec.local_path.exists():
            raise

    if spec.local_path.exists() and remote is None:
        return {
            "url": spec.url,
            "content_length": int(spec.local_path.stat().st_size),
            "etag": None,
            "last_modified": None,
            "accept_ranges": None,
            "content_type": None,
            "path": str(spec.local_path),
            "status": "existing_offline",
            "local_md5": file_md5(spec.local_path),
            "downloaded_at": _timestamp(),
            "probe_warning": str(remote_error),
        }

    if spec.local_path.exists() and remote["content_length"]:
        if spec.local_path.stat().st_size == remote["content_length"]:
            local_md5 = file_md5(spec.local_path)
            return {
                **remote,
                "path": str(spec.local_path),
                "status": "existing",
                "local_md5": local_md5,
                "downloaded_at": _timestamp(),
            }

    partial_path = spec.local_path.with_suffix(spec.local_path.suffix + ".part")
    resume_from = partial_path.stat().st_size if partial_path.exists() else 0
    headers = {}
    mode = "wb"
    if resume_from > 0 and remote["accept_ranges"] == "bytes":
        headers["Range"] = f"bytes={resume_from}-"
        mode = "ab"

    with session.get(spec.url, stream=True, headers=headers, timeout=(30, 600)) as response:
        response.raise_for_status()
        if response.status_code == 200 and resume_from > 0:
            partial_path.unlink(missing_ok=True)
            resume_from = 0
            mode = "wb"
        with partial_path.open(mode) as handle:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    handle.write(chunk)

    if remote["content_length"] and partial_path.stat().st_size != remote["content_length"]:
        raise RuntimeError(
            f"Downloaded size mismatch for {spec.key}: "
            f"{partial_path.stat().st_size} != {remote['content_length']}"
        )

    partial_path.replace(spec.local_path)
    local_md5 = file_md5(spec.local_path)
    return {
        **remote,
        "path": str(spec.local_path),
        "status": "downloaded",
        "local_md5": local_md5,
        "downloaded_at": _timestamp(),
    }


def unpack_historical_archive(archive_path: Path = WORLDCLIM_CURRENT_ARCHIVE_PATH) -> Path:
    """Extract the historical WorldClim bioclim TIFF set from the downloaded zip."""
    if WORLDCLIM_CURRENT_TIF_PATH.exists():
        return WORLDCLIM_CURRENT_EXTRACTED_DIR
    with zipfile.ZipFile(archive_path) as archive:
        tif_members = [name for name in archive.namelist() if name.endswith(".tif")]
        if len(tif_members) != 19:
            raise RuntimeError(f"Expected 19 TIFFs in {archive_path}, found {tif_members}")
        WORLDCLIM_CURRENT_EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
        for member in tif_members:
            destination = WORLDCLIM_CURRENT_EXTRACTED_DIR / Path(member).name
            if destination.exists():
                continue
            with archive.open(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
    return WORLDCLIM_CURRENT_EXTRACTED_DIR


def validate_raster(path: Path) -> dict[str, object]:
    """Open a raster with rasterio and report the key metadata."""
    with rasterio.open(path) as dataset:
        if dataset.count < 1:
            raise RuntimeError(f"{path} has {dataset.count} bands, expected at least 1.")
        first_band = dataset.read(1, masked=True)
        return {
            "path": str(path),
            "width": int(dataset.width),
            "height": int(dataset.height),
            "count": int(dataset.count),
            "crs": str(dataset.crs),
            "nodata": dataset.nodata,
            "valid_pixels_band1": int((~first_band.mask).sum()),
        }


def validate_historical_stack(
    extracted_dir: Path = WORLDCLIM_CURRENT_EXTRACTED_DIR,
) -> dict[str, object]:
    """Validate the extracted historical WorldClim stack of 19 single-band TIFFs."""
    tif_paths = sorted(extracted_dir.glob("wc2.1_2.5m_bio_*.tif"))
    if len(tif_paths) != 19:
        raise RuntimeError(f"Expected 19 extracted historical TIFFs, found {len(tif_paths)} in {extracted_dir}")
    first = validate_raster(tif_paths[0])
    for tif_path in tif_paths[1:]:
        current = validate_raster(tif_path)
        if current["width"] != first["width"] or current["height"] != first["height"] or current["crs"] != first["crs"]:
            raise RuntimeError(f"Historical raster mismatch: {tif_path}")
    return {
        "path": str(extracted_dir),
        "file_count": len(tif_paths),
        "width": first["width"],
        "height": first["height"],
        "crs": first["crs"],
    }


def historical_bio_paths(
    extracted_dir: Path = WORLDCLIM_CURRENT_EXTRACTED_DIR,
) -> list[Path]:
    """Return the 19 extracted historical BIO TIFFs in numeric BIO order."""
    tif_paths = list(extracted_dir.glob("wc2.1_2.5m_bio_*.tif"))
    if len(tif_paths) != 19:
        raise RuntimeError(f"Expected 19 extracted historical TIFFs, found {len(tif_paths)} in {extracted_dir}")

    def bio_number(path: Path) -> int:
        match = re.search(r"_bio_(\d+)\.tif$", path.name)
        if match is None:
            raise RuntimeError(f"Unexpected historical BIO filename: {path.name}")
        return int(match.group(1))

    return sorted(tif_paths, key=bio_number)


def sample_historical_bioclim(
    coordinates,
    *,
    extracted_dir: Path = WORLDCLIM_CURRENT_EXTRACTED_DIR,
) -> np.ndarray:
    """Sample the 19-band historical BIO stack at a list of lon/lat coordinates."""
    stacks = []
    for tif_path in historical_bio_paths(extracted_dir):
        with rasterio.open(tif_path) as dataset:
            band_values = np.asarray(list(dataset.sample(coordinates)), dtype=np.float32).reshape(-1)
            nodata = dataset.nodata
            if nodata is not None:
                if np.isnan(nodata):
                    band_values[np.isnan(band_values)] = np.nan
                else:
                    band_values[np.isclose(band_values, nodata)] = np.nan
        stacks.append(band_values)
    return np.column_stack(stacks)


def sample_historical_bioclim_indices(
    rows,
    cols,
    *,
    extracted_dir: Path = WORLDCLIM_CURRENT_EXTRACTED_DIR,
) -> np.ndarray:
    """Sample the 19-band historical BIO stack at global raster row/col indices."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if rows.size != cols.size:
        raise ValueError("rows and cols must have the same length.")
    if rows.size == 0:
        raise ValueError("At least one raster index is required.")

    row_min = int(rows.min())
    row_max = int(rows.max())
    col_min = int(cols.min())
    col_max = int(cols.max())
    window = rasterio.windows.Window(
        col_off=col_min,
        row_off=row_min,
        width=col_max - col_min + 1,
        height=row_max - row_min + 1,
    )
    local_rows = rows - row_min
    local_cols = cols - col_min

    stacks = []
    for tif_path in historical_bio_paths(extracted_dir):
        with rasterio.open(tif_path) as dataset:
            band = dataset.read(1, window=window, masked=False)
            band_values = band[local_rows, local_cols].astype(np.float32, copy=False)
            nodata = dataset.nodata
            if nodata is not None:
                if np.isnan(nodata):
                    band_values[np.isnan(band_values)] = np.nan
                else:
                    band_values[np.isclose(band_values, nodata)] = np.nan
        stacks.append(band_values)
    return np.column_stack(stacks)
