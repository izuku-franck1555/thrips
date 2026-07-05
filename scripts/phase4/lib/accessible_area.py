"""Accessible-area geometry helpers for Phase 4."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd


DEFAULT_SOURCE_CRS = "EPSG:4326"
DEFAULT_BUFFER_CRS = "EPSG:8857"
DEFAULT_BUFFER_METERS = 500_000


def occurrences_to_geodataframe(
    df: pd.DataFrame,
    *,
    lon_col: str = "decimalLongitude",
    lat_col: str = "decimalLatitude",
    crs: str = DEFAULT_SOURCE_CRS,
) -> gpd.GeoDataFrame:
    """Convert an occurrence table to a GeoDataFrame."""
    if df.empty:
        raise ValueError("Accessible area requires at least one occurrence record.")
    return gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs=crs,
    )


def build_buffered_convex_hull(
    occurrences: pd.DataFrame | gpd.GeoDataFrame,
    *,
    lon_col: str = "decimalLongitude",
    lat_col: str = "decimalLatitude",
    source_crs: str = DEFAULT_SOURCE_CRS,
    buffer_crs: str = DEFAULT_BUFFER_CRS,
    buffer_meters: float = DEFAULT_BUFFER_METERS,
) -> tuple[gpd.GeoDataFrame, float]:
    """Build a buffered convex hull and return it with its area in km²."""
    if isinstance(occurrences, gpd.GeoDataFrame):
        points = occurrences.copy()
        if points.crs is None:
            points = points.set_crs(source_crs)
    else:
        points = occurrences_to_geodataframe(
            occurrences,
            lon_col=lon_col,
            lat_col=lat_col,
            crs=source_crs,
        )

    projected = points.to_crs(buffer_crs)
    hull = projected.geometry.union_all().convex_hull
    buffered = gpd.GeoSeries([hull], crs=buffer_crs).buffer(buffer_meters)
    polygon = gpd.GeoDataFrame(geometry=buffered, crs=buffer_crs)

    if not bool(polygon.geometry.iloc[0].is_valid):
        polygon.geometry = polygon.buffer(0)

    area_km2 = float(polygon.to_crs(buffer_crs).geometry.area.iloc[0] / 1_000_000.0)
    return polygon.to_crs(source_crs), area_km2


def write_accessible_area(path: Path, polygon: gpd.GeoDataFrame, *, metadata: dict | None = None) -> Path:
    """Write one accessible-area polygon to GeoPackage."""
    frame = polygon.copy()
    for key, value in (metadata or {}).items():
        frame[key] = [value]
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_file(path, driver="GPKG")
    return path
