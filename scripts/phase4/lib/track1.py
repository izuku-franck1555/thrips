"""Helpers for Phase 4 Track 1 realized-range climate screening."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from rasterio.transform import xy

from scripts.phase4.config import (
    DEFAULT_RANDOM_STATE,
    TRACK1_ANALOG_THRESHOLD,
    TRACK1_MESS_BOOTSTRAP_REPLICATES,
    TRACK1_SCOPE_AUDIT_PATH,
    TRACK1_TRAINING_ENV_MAX_PIXELS,
    WORLDCLIM_CURRENT_TIF_PATH,
)
from scripts.phase4.lib.accessible_area import build_buffered_convex_hull
from scripts.phase4.lib.mess import mess_score, per_variable_mess
from scripts.phase4.lib.predictors import sample_historical_bioclim_indices
from scripts.phase4.lib.thinning import thin_occurrences


BIOCLIM_COLUMNS = [f"bio{i}" for i in range(1, 20)]


def extract_polygon_coordinates(
    *,
    raster_path: Path,
    geometry,
    max_points: int | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[tuple[float, float]]:
    """Return sampled lon/lat coordinates of valid raster pixels inside one polygon."""
    with rasterio.open(raster_path) as dataset:
        window = features.geometry_window(dataset, [geometry], pad_x=0, pad_y=0)
        transform = dataset.window_transform(window)
        mask = features.rasterize(
            [(geometry, 1)],
            out_shape=(window.height, window.width),
            transform=transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)
        band1 = dataset.read(1, window=window, masked=True)
        valid = mask & (~band1.mask)
        rows, cols = np.where(valid)
        if rows.size == 0:
            return []
        if max_points is not None and rows.size > max_points:
            rng = np.random.default_rng(random_state)
            selected = rng.choice(rows.size, size=max_points, replace=False)
            rows = rows[selected]
            cols = cols[selected]
        xs, ys = xy(transform, rows, cols, offset="center")
    return list(zip(xs, ys, strict=True))


def extract_polygon_pixel_sample(
    *,
    raster_path: Path,
    geometry,
    max_points: int | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, object]:
    """Return sampled raster rows, cols, and coordinates inside one polygon."""
    with rasterio.open(raster_path) as dataset:
        window = features.geometry_window(dataset, [geometry], pad_x=0, pad_y=0)
        transform = dataset.window_transform(window)
        mask = features.rasterize(
            [(geometry, 1)],
            out_shape=(window.height, window.width),
            transform=transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)
        band1 = dataset.read(1, window=window, masked=True)
        valid = mask & (~band1.mask)
        window_rows, window_cols = np.where(valid)
        if window_rows.size == 0:
            return {
                "rows": np.empty(0, dtype=np.int64),
                "cols": np.empty(0, dtype=np.int64),
                "coordinates": [],
            }
        if max_points is not None and window_rows.size > max_points:
            rng = np.random.default_rng(random_state)
            selected = rng.choice(window_rows.size, size=max_points, replace=False)
            window_rows = window_rows[selected]
            window_cols = window_cols[selected]
        xs, ys = xy(transform, window_rows, window_cols, offset="center")
        rows = window_rows + int(window.row_off)
        cols = window_cols + int(window.col_off)
    return {
        "rows": np.asarray(rows, dtype=np.int64),
        "cols": np.asarray(cols, dtype=np.int64),
        "coordinates": list(zip(xs, ys, strict=True)),
    }


def load_track1_candidates(path: Path = TRACK1_SCOPE_AUDIT_PATH) -> pd.DataFrame:
    """Load the frozen Track 1 watch-list candidate table."""
    return pd.read_csv(path)


def load_projection_frame(path: Path) -> pd.DataFrame:
    """Load one projection cache and keep only valid BIO rows."""
    frame = pd.read_parquet(path)
    missing = [column for column in ["longitude", "latitude", *BIOCLIM_COLUMNS] if column not in frame.columns]
    if missing:
        raise KeyError(f"Projection cache is missing required columns: {missing}")
    valid = frame.dropna(subset=BIOCLIM_COLUMNS).reset_index(drop=True)
    if valid.empty:
        raise RuntimeError(f"Projection cache {path} contains no finite BIO rows.")
    return valid


def build_training_environment(
    *,
    occurrences: pd.DataFrame,
    species_name: str,
    country_codes: tuple[str, ...] | None = None,
    raster_path: Path = WORLDCLIM_CURRENT_TIF_PATH,
    max_pixels: int = TRACK1_TRAINING_ENV_MAX_PIXELS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, object]:
    """Build one Track 1 training environment and sample its climate matrix."""
    species_occurrences = occurrences[occurrences["species"] == species_name].copy()
    if country_codes is not None:
        species_occurrences = species_occurrences[
            species_occurrences["countryCode"].fillna("").isin(country_codes)
        ].copy()
    species_occurrences = species_occurrences.dropna(
        subset=["decimalLongitude", "decimalLatitude"]
    )
    if species_occurrences.empty:
        raise RuntimeError(f"No occurrences available for Track 1 training environment: {species_name}")

    thinned = thin_occurrences(species_occurrences, seed=random_state)
    training_points = (
        thinned[["decimalLongitude", "decimalLatitude"]]
        .dropna()
        .drop_duplicates()
        .reset_index(drop=True)
    )
    if training_points.empty:
        raise RuntimeError(f"No thinned coordinates available for Track 1: {species_name}")

    polygon, area_km2 = build_buffered_convex_hull(training_points)
    pixel_sample = extract_polygon_pixel_sample(
        raster_path=raster_path,
        geometry=polygon.geometry.union_all(),
        max_points=max_pixels,
        random_state=random_state,
    )
    if len(pixel_sample["coordinates"]) == 0:
        raise RuntimeError(f"Track 1 training polygon has no valid WorldClim pixels for {species_name}")
    climate = sample_historical_bioclim_indices(
        pixel_sample["rows"],
        pixel_sample["cols"],
    )
    climate = climate[np.isfinite(climate).all(axis=1)]
    if climate.size == 0:
        raise RuntimeError(f"Track 1 climate extraction is empty for {species_name}")

    training_country_codes = (
        thinned["countryCode"]
        .dropna()
        .astype(str)
        .sort_values()
        .drop_duplicates()
        .tolist()
    )
    return {
        "training_climate": climate,
        "n_training_occurrences": int(len(training_points)),
        "n_training_rows": int(climate.shape[0]),
        "training_country_codes": training_country_codes,
        "buffer_area_km2": float(area_km2),
    }


def bootstrap_fraction_ci(
    mask: np.ndarray,
    *,
    replicates: int = TRACK1_MESS_BOOTSTRAP_REPLICATES,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[float, float]:
    """Return a 95% bootstrap CI for a boolean fraction."""
    observed = np.asarray(mask, dtype=bool)
    if observed.ndim != 1 or observed.size == 0:
        raise ValueError("Bootstrap fraction CI requires a non-empty 1D boolean mask.")
    n = observed.size
    p_hat = float(observed.mean())
    rng = np.random.default_rng(random_state)
    draws = rng.binomial(n=n, p=p_hat, size=replicates) / n
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def exdet_type1_mask(training: np.ndarray, projection: np.ndarray) -> np.ndarray:
    """Return the ExDet type-1 novelty mask (outside one or more univariate ranges)."""
    scores = per_variable_mess(training, projection)
    return (scores < 0.0).any(axis=1)


def normalized_mahalanobis_distance(training: np.ndarray, projection: np.ndarray) -> np.ndarray:
    """Return projection Mahalanobis distance normalized by the training maximum."""
    training = np.asarray(training, dtype=float)
    projection = np.asarray(projection, dtype=float)
    center = training.mean(axis=0)
    covariance = np.cov(training, rowvar=False)
    inv_covariance = np.linalg.pinv(covariance)

    def _distance(matrix: np.ndarray) -> np.ndarray:
        delta = matrix - center
        left = delta @ inv_covariance
        squared = np.einsum("ij,ij->i", left, delta)
        squared = np.clip(squared, a_min=0.0, a_max=None)
        return np.sqrt(squared)

    training_distance = _distance(training)
    max_training_distance = float(training_distance.max())
    if not np.isfinite(max_training_distance) or max_training_distance <= 0.0:
        return np.zeros(projection.shape[0], dtype=float)
    return _distance(projection) / max_training_distance


def exdet_type2_mask(training: np.ndarray, projection: np.ndarray) -> np.ndarray:
    """Return the ExDet type-2 novelty mask (novel combinations inside variable ranges)."""
    type1 = exdet_type1_mask(training, projection)
    normalized = normalized_mahalanobis_distance(training, projection)
    return (~type1) & (normalized > 1.0)


def summarize_track1_screen(
    *,
    training: np.ndarray,
    projection: np.ndarray,
    threshold: float = TRACK1_ANALOG_THRESHOLD,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, object]:
    """Return the primary Track 1 screening metrics for one species."""
    mess = mess_score(training, projection)
    analog = mess >= threshold
    ci_lower, ci_upper = bootstrap_fraction_ci(analog, random_state=random_state)
    type1 = exdet_type1_mask(training, projection)
    type2 = exdet_type2_mask(training, projection)
    return {
        "mess_fraction": float(analog.mean()),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "exdet_type1_fraction": float(type1.mean()),
        "exdet_type2_fraction": float(type2.mean()),
        "projection_rows": int(projection.shape[0]),
    }
