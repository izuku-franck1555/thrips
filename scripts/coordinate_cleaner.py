"""
Coordinate cleaning pipeline replicating the R CoordinateCleaner package.

Reference:
    Zizka et al. (2019). CoordinateCleaner. Methods in Ecology & Evolution, 10, 744–751.

Usage:
    from scripts.coordinate_cleaner import CoordinateCleaner

    cleaner = CoordinateCleaner(df, lat="decimalLatitude", lon="decimalLongitude")
    df_clean = cleaner.run_all(land_union=land_union, world_gdf=world)
    print(cleaner.prisma_log)
"""

import logging

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree
from sklearn.neighbors import BallTree
from shapely.prepared import prep as prepare_geometry

from scripts.config import (
    GBIF_HQ_LAT,
    GBIF_HQ_LON,
    MAX_COORD_UNCERTAINTY,
    MIN_RECORDS_OUTLIER,
    MIN_YEAR,
)

logger = logging.getLogger(__name__)


class CoordinateCleaner:
    """Sequential coordinate-quality tests for occurrence records.

    Parameters
    ----------
    df : pd.DataFrame
        Occurrence data.  Must contain at least *lat*, *lon*, and *species_col*.
    lat, lon : str
        Column names for latitude / longitude.
    species_col : str
        Column name for the (accepted) species name.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        lat: str = "decimalLatitude",
        lon: str = "decimalLongitude",
        species_col: str = "accepted_species",
    ):
        self.df = df.copy()
        self.lat = lat
        self.lon = lon
        self.species_col = species_col
        self.prisma_log: list[tuple[str, int]] = []

    # ── helpers ──────────────────────────────────────────────────────────

    def _count(self) -> int:
        return len(self.df)

    def _apply_mask(self, mask: pd.Series, step_name: str) -> pd.Series:
        """Remove flagged rows and log the step."""
        n_flagged = mask.sum()
        self.df = self.df[~mask].copy()
        self.prisma_log.append((step_name, self._count()))
        logger.info("[%s] removed %s records (%s remaining)",
                    step_name, f"{n_flagged:,}", f"{self._count():,}")
        return mask

    # ── individual tests (each returns a boolean mask of BAD records) ────

    def test_zeros(self) -> pd.Series:
        """Flag records where both lat and lon are exactly zero."""
        mask = (self.df[self.lat] == 0) & (self.df[self.lon] == 0)
        self._apply_mask(mask, "zeros")
        return mask

    def test_equal(self) -> pd.Series:
        """Flag records where lat equals lon."""
        mask = self.df[self.lat] == self.df[self.lon]
        self._apply_mask(mask, "equal_lat_lon")
        return mask

    def test_gbif_hq(self, tolerance: float = 0.1) -> pd.Series:
        """Flag records near GBIF headquarters in Copenhagen."""
        mask = (
            (self.df[self.lat] - GBIF_HQ_LAT).abs() < tolerance
        ) & (
            (self.df[self.lon] - GBIF_HQ_LON).abs() < tolerance
        )
        self._apply_mask(mask, "gbif_hq")
        return mask

    def test_centroids(
        self, world_gdf, tolerance: float = 0.05
    ) -> pd.Series:
        """Flag records near country centroids.

        Parameters
        ----------
        world_gdf : gpd.GeoDataFrame
            A world polygons GeoDataFrame (e.g. Natural Earth).
        tolerance : float
            Degrees within which a point is considered "at the centroid".
        """
        centroids = world_gdf.geometry.centroid
        centroid_coords = np.column_stack([centroids.y, centroids.x])

        pts = self.df[[self.lat, self.lon]].values
        tree = cKDTree(centroid_coords)
        dists, _ = tree.query(pts)
        mask = pd.Series(dists < tolerance, index=self.df.index)
        self._apply_mask(mask, "country_centroids")
        return mask

    def test_sea(self, land_union) -> pd.Series:
        """Flag records that fall in the ocean.

        Uses vectorized geopandas spatial operations for performance.

        Parameters
        ----------
        land_union : shapely.geometry.BaseGeometry
            The union of all land polygons (use 50m or 10m resolution).
        """
        gdf = gpd.GeoDataFrame(
            self.df,
            geometry=gpd.points_from_xy(
                self.df[self.lon], self.df[self.lat]
            ),
            crs="EPSG:4326",
        )
        on_land = gdf.geometry.within(land_union)
        mask = pd.Series(~on_land.values, index=self.df.index)
        self._apply_mask(mask, "sea")
        return mask

    def test_duplicates(self) -> pd.Series:
        """Flag exact duplicates on (species, lat, lon, year)."""
        subset = [self.species_col, self.lat, self.lon, "year"]
        dupes = self.df.duplicated(subset=subset, keep="first")
        self._apply_mask(dupes, "duplicates")
        return dupes

    def test_outliers(self, multiplier: float = 3.0) -> pd.Series:
        """Flag spatial outliers per species using IQR on nearest-neighbour distances.

        Uses BallTree with haversine metric for correct great-circle distances.
        Only applied to species with >= MIN_RECORDS_OUTLIER records.
        """
        flags = pd.Series(False, index=self.df.index)

        for species, grp in self.df.groupby(self.species_col):
            if len(grp) < MIN_RECORDS_OUTLIER:
                continue

            # BallTree expects (lat, lon) in radians for haversine
            coords = np.radians(grp[[self.lat, self.lon]].values)
            tree = BallTree(coords, metric="haversine")
            dists, _ = tree.query(coords, k=2)
            nn_km = dists[:, 1] * 6371  # haversine returns radians, * R = km

            q1, q3 = np.percentile(nn_km, [25, 75])
            iqr = q3 - q1
            upper = q3 + multiplier * iqr
            flags.loc[grp.index] = nn_km > upper

        self._apply_mask(flags, "spatial_outliers")
        return flags

    def test_uncertainty(
        self, max_meters: int = MAX_COORD_UNCERTAINTY
    ) -> pd.Series:
        """Flag records with coordinate uncertainty exceeding *max_meters*."""
        col = "coordinateUncertaintyInMeters"
        if col not in self.df.columns:
            logger.warning("Column '%s' not found — skipping uncertainty test", col)
            return pd.Series(False, index=self.df.index)
        mask = self.df[col].fillna(0) > max_meters
        self._apply_mask(mask, "high_uncertainty")
        return mask

    def test_year(self, min_year: int = MIN_YEAR) -> pd.Series:
        """Flag records older than *min_year*."""
        mask = self.df["year"].fillna(9999) < min_year
        self._apply_mask(mask, "pre_" + str(min_year))
        return mask

    def test_taxonomy(self) -> pd.Series:
        """Flag records without species-level identification.

        A valid species name must contain at least one space
        (i.e. *Genus epithet*).
        """
        col = self.species_col
        missing = self.df[col].isna() | (self.df[col].str.strip() == "")
        genus_only = ~self.df[col].str.contains(" ", na=True)
        mask = missing | genus_only
        self._apply_mask(mask, "low_taxonomy")
        return mask

    # ── run all tests ────────────────────────────────────────────────────

    def run_all(
        self,
        land_union=None,
        world_gdf=None,
    ) -> pd.DataFrame:
        """Run every cleaning test in sequence.

        Parameters
        ----------
        land_union : shapely geometry, optional
            Union of land polygons for the sea test.  Skipped if *None*.
        world_gdf : gpd.GeoDataFrame, optional
            World polygons for the centroid test.  Skipped if *None*.

        Returns
        -------
        pd.DataFrame
            The cleaned dataframe (also stored as ``self.df``).
        """
        self.prisma_log = [("raw_records", self._count())]
        logger.info("Starting coordinate cleaning — %s records", f"{self._count():,}")

        self.test_zeros()
        self.test_equal()
        self.test_gbif_hq()

        if world_gdf is not None:
            self.test_centroids(world_gdf)
        else:
            logger.warning("Skipping centroid test — no world_gdf provided")

        if land_union is not None:
            self.test_sea(land_union)
        else:
            logger.warning("Skipping sea test — no land_union provided")

        self.test_duplicates()
        self.test_outliers()
        self.test_uncertainty()
        self.test_year()
        self.test_taxonomy()

        logger.info(
            "Cleaning complete — %s records retained (%.1f%%)",
            f"{self._count():,}",
            self._count() / self.prisma_log[0][1] * 100
            if self.prisma_log[0][1] > 0
            else 0,
        )
        return self.df

    # ── reporting ────────────────────────────────────────────────────────

    def prisma_summary(self) -> pd.DataFrame:
        """Return the PRISMA log as a DataFrame with removal counts."""
        rows = []
        for i, (step, count) in enumerate(self.prisma_log):
            removed = self.prisma_log[i - 1][1] - count if i > 0 else 0
            rows.append({"step": step, "records": count, "removed": removed})
        return pd.DataFrame(rows)
