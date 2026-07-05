"""Spatial thinning helpers locked to the 2.5 arc-min WorldClim grid."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.phase4.config import THINNING_RANDOM_SEED, THINNING_RESOLUTION_DEGREES


def assign_grid_cells(
    df: pd.DataFrame,
    *,
    lat_col: str = "decimalLatitude",
    lon_col: str = "decimalLongitude",
    resolution_degrees: float = THINNING_RESOLUTION_DEGREES,
) -> pd.DataFrame:
    """Annotate occurrence records with predictor-aligned grid cell ids."""
    annotated = df.copy()
    annotated["_grid_lat"] = np.floor(annotated[lat_col] / resolution_degrees).astype("int64")
    annotated["_grid_lon"] = np.floor(annotated[lon_col] / resolution_degrees).astype("int64")
    return annotated


def thin_occurrences(
    df: pd.DataFrame,
    *,
    species_col: str = "species",
    lat_col: str = "decimalLatitude",
    lon_col: str = "decimalLongitude",
    resolution_degrees: float = THINNING_RESOLUTION_DEGREES,
    seed: int = THINNING_RANDOM_SEED,
) -> pd.DataFrame:
    """Keep one random record per species and predictor cell."""
    annotated = assign_grid_cells(
        df,
        lat_col=lat_col,
        lon_col=lon_col,
        resolution_degrees=resolution_degrees,
    )
    shuffled = annotated.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    thinned = shuffled.drop_duplicates(
        subset=[species_col, "_grid_lat", "_grid_lon"],
        keep="first",
    )
    return thinned.drop(columns=["_grid_lat", "_grid_lon"]).reset_index(drop=True)


def thinning_summary(
    before: pd.DataFrame,
    after: pd.DataFrame,
    *,
    species_col: str = "species",
) -> pd.DataFrame:
    """Summarize before and after counts for each species."""
    before_counts = before[species_col].value_counts().rename("before")
    after_counts = after[species_col].value_counts().rename("after")
    summary = pd.concat([before_counts, after_counts], axis=1).fillna(0).astype(int)
    summary["removed"] = summary["before"] - summary["after"]
    summary["pct_removed"] = (summary["removed"] / summary["before"] * 100).round(2)
    return summary.sort_index()

