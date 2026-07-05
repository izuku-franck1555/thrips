"""
Grid-based spatial thinning for SDM input data.

Usage:
    from scripts.spatial_thinner import thin_by_grid, report_thinning_stats

    df_thin = thin_by_grid(df, resolution=0.1)
    report_thinning_stats(df, df_thin)
"""

import logging

import numpy as np
import pandas as pd

from scripts.config import MIN_RECORDS_SDM, THIN_RESOLUTION

logger = logging.getLogger(__name__)


def thin_by_grid(
    df: pd.DataFrame,
    resolution: float = THIN_RESOLUTION,
    lat_col: str = "decimalLatitude",
    lon_col: str = "decimalLongitude",
    species_col: str = "accepted_species",
    seed: int = 42,
) -> pd.DataFrame:
    """Thin occurrences to one random record per grid cell per species.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned occurrence data.
    resolution : float
        Grid cell size in degrees (default 0.1 ≈ 11 km at equator).
    lat_col, lon_col : str
        Column names for coordinates.
    species_col : str
        Column used for per-species thinning.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Thinned dataframe (without grid helper columns).
    """
    tmp = df.copy()
    tmp["_grid_lat"] = (tmp[lat_col] / resolution).astype(int)
    tmp["_grid_lon"] = (tmp[lon_col] / resolution).astype(int)

    # Shuffle, then keep first per (species, grid cell) — simple and robust
    tmp = tmp.sample(frac=1, random_state=seed).reset_index(drop=True)
    tmp = tmp.drop_duplicates(
        subset=[species_col, "_grid_lat", "_grid_lon"], keep="first"
    )
    thinned = tmp.drop(columns=["_grid_lat", "_grid_lon"])

    logger.info(
        "Thinned %s → %s records (%.1f%% removed)",
        f"{len(df):,}",
        f"{len(thinned):,}",
        (1 - len(thinned) / len(df)) * 100 if len(df) > 0 else 0,
    )
    return thinned


def report_thinning_stats(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    species_col: str = "accepted_species",
    min_records: int = MIN_RECORDS_SDM,
) -> pd.DataFrame:
    """Print and return species-level thinning statistics.

    Parameters
    ----------
    df_before, df_after : pd.DataFrame
        DataFrames before and after thinning.
    species_col : str
        Species column name.
    min_records : int
        Threshold for SDM eligibility.

    Returns
    -------
    pd.DataFrame
        Per-species summary with before/after counts and SDM eligibility.
    """
    before = df_before[species_col].value_counts().rename("before")
    after = df_after[species_col].value_counts().rename("after")
    stats = pd.concat([before, after], axis=1).fillna(0).astype(int)
    stats["removed"] = stats["before"] - stats["after"]
    stats["pct_removed"] = (stats["removed"] / stats["before"] * 100).round(1)
    stats["sdm_eligible"] = stats["after"] >= min_records
    stats = stats.sort_values("after", ascending=False)

    n_eligible = stats["sdm_eligible"].sum()
    logger.info(
        "Thinning stats — %d species total, %d SDM-eligible (>= %d records)",
        len(stats),
        n_eligible,
        min_records,
    )

    # Print summary
    print(f"Species thinning summary:")
    print(f"  Total species:       {len(stats):,}")
    print(f"  SDM-eligible (>={min_records}): {n_eligible:,}")
    print(f"  Mean records after:  {stats['after'].mean():.1f}")
    print(f"  Median records after:{stats['after'].median():.1f}")

    return stats
