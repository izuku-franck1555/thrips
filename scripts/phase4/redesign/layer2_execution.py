"""Execute the bidirectional host-gated climate screens.

This runner is scoped to the two-direction screening workflow. It treats the
current host-association matrix as read-only and only evaluates species x crop cells
with tier >= 1. Outputs are written under the output directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import math
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from rasterio.transform import xy

from scripts.phase4.config import (
    ACCESSIBLE_AREA_CALIBRATION_RULES,
    DEFAULT_RANDOM_STATE,
    FUTURE_GCMS,
    TRACK1_ANALOG_THRESHOLD,
    TRACK1_MESS_BOOTSTRAP_REPLICATES,
    worldclim_cmip6_path,
)
from scripts.phase4.lib.accessible_area import build_buffered_convex_hull
from scripts.phase4.lib.mess import mess_score
from scripts.phase4.lib.predictors import sample_historical_bioclim
from scripts.phase4.lib.track1 import (
    bootstrap_fraction_ci,
    exdet_type2_mask,
)


PROJECT_DIR = Path(__file__).resolve().parents[3]

ANCHOR_CROPS_PATH = PROJECT_DIR / "data/processed/phase4/redesign/anchor_crops.csv"
HOST_MATRIX_PATH = PROJECT_DIR / "data/processed/phase4/redesign/thrips_host_matrix.csv"
SPECIES_REFERENCE_PATH = PROJECT_DIR / "data/processed/species_reference.csv"
THINNED_OCCURRENCES_PATH = PROJECT_DIR / "data/processed/thrips_thinned_sdm.parquet"
COUNTRIES_PATH = PROJECT_DIR / "data/ancillary/ne_50m_admin_0_countries.zip"

HARVESTED_AREA_ZIP = PROJECT_DIR / "spam2020V2r0_global_harvested_area.geotiff.zip"
PRODUCTION_ZIP = PROJECT_DIR / "spam2020V2r0_global_production.geotiff.zip"

DATA_OUT_DIR = PROJECT_DIR / "data/processed/phase4/redesign/layer2"
REPORT_OUT_DIR = PROJECT_DIR / "outputs/phase4/redesign/layer2"

HOST_GATED_MANIFEST_PATH = DATA_OUT_DIR / "host_gated_manifest.csv"
CROP_COUNTRY_PRODUCTION_PATH = DATA_OUT_DIR / "crop_country_production.parquet"
LAYER2A_PATH = DATA_OUT_DIR / "layer2a_incoming_crop_mess.csv"
LAYER2A_SPECIES_SUMMARY_PATH = DATA_OUT_DIR / "layer2a_species_summary.csv"
LAYER2A_NATIVE_SENSITIVITY_PATH = DATA_OUT_DIR / "layer2a_native_realized_sensitivity.csv"
# supplementary CI-robustness (species-level Sub-Saharan terrestrial, crop-agnostic)
LAYER2A_D042_SENSITIVITY_PATH = DATA_OUT_DIR / "layer2a_d042_sensitivity_subsaharan_2026-06-11.csv"
LAYER2B_PATH = DATA_OUT_DIR / "layer2b_outgoing_country_species_crop.csv"
REPORT_PATH = REPORT_OUT_DIR / "layer2_execution_report.md"
PROVENANCE_PATH = REPORT_OUT_DIR / "layer2_execution_provenance.json"

BIO_COLUMNS = [f"bio{i}" for i in range(1, 20)]

# ---------------------------------------------------------------------------
# incoming
# re-run on the locked 54-species matrix, Sub-Saharan denominator.
# EXECUTION HELD pending: lock + curation FINAL C1 roster + review
# go. Scope: outputs/phase4/redesign/layer2/mess_execution_plan_2026-06-11.md.
# ---------------------------------------------------------------------------

# incoming MESS candidate set (33) = W-30 (universe_54_2026-06-04.csv
# non-null w30_rank) + Echinothrips americanus + Haplothrips tritici +
# Heliothrips haemorrhoidalis. This is the full C2-cleared candidate set; the
# C1 grade-(i) exclusions are applied at gate time from the C1 roster
# (_apply_c1_roster), NOT by editing this list.
INCOMING_SPECIES = (
    # W-30 (w30_rank 1-30)
    "Thrips palmi", "Frankliniella intonsa", "Thrips hawaiiensis",
    "Selenothrips rubrocinctus", "Thrips parvispinus", "Thrips flavus",
    "Hercinothrips bicinctus", "Hercinothrips femoralis", "Thrips fuscipennis",
    "Thrips major", "Thrips nigropilosus", "Taeniothrips inconsequens",
    "Thrips obscuratus", "Frankliniella tritici", "Taeniothrips picipes",
    "Pezothrips kellyanus", "Caliothrips fasciatus", "Thrips imaginis",
    "Thrips validus", "Limothrips cerealium", "Microcephalothrips abdominalis",
    "Dendrothrips ornatus", "Limothrips denticornis", "Thrips angusticeps",
    "Parthenothrips dracaenae", "Odontothrips loti", "Megalurothrips usitatus",
    "Thrips atratus", "Chirothrips manicatus", "Thrips vulgatissimus",
    # + 3 reference-set extras
    "Echinothrips americanus", "Haplothrips tritici", "Heliothrips haemorrhoidalis",
)

# DELTA 1 — the incoming screen trains on the production 2.5-arc-min thinned envelopes
# (incoming_envelope_manifest_2026-06-11.csv: 30 redesign + 3 canonical),
# REPLACING the stale prelim-0.1deg thrips_thinned_sdm.parquet for incoming
# species. Non-incoming species (outgoing / counts) keep the master.
INCOMING_ENVELOPE_MANIFEST_PATH = (
    PROJECT_DIR
    / "data/processed/phase4/redesign/thinned_occurrences/incoming_envelope_manifest_2026-06-11.csv"
)

# DELTA 3 — Option B: restrict the MESS African denominator to SUB-SAHARAN
# Africa. PROVISIONAL exclusion list (review brief) — PENDING the
# authoritative territory list (FLAG FOR CROSS-CHECK). Sudan (SD) / South Sudan
# (SS) / Mauritania (MR) are KEPT (Sub-Saharan per UN M49) and flagged for.
RESTRICT_TO_SUB_SAHARAN = True
NORTH_AFRICA_EXCLUDE_ISO_A2 = frozenset({"MA", "DZ", "TN", "LY", "EG", "EH"})
NORTH_AFRICA_EXCLUDE_NAME_FALLBACK = frozenset({"W. Sahara", "Western Sahara"})

# DELTA 4 — C1 Africa-presence-grade roster.
# FINAL roster (curation c1_africa_presence_rulings_2026-06-11.md, marked
# FINAL): 12 EXCLUDE (grade i, already Sub-Saharan-established) / 21 INCLUDE.
# processing wired + MOD/LOW-confidence IN tier verified 2026-06-11 (EPPO +
# disk cleaned-record check; 0 IN->OUT flips). _apply_c1_roster() drops EXCLUDE
# rows from Layer2A_incoming. (Provisional seed retained for traceability:
# c1_roster_provisional_2026-06-11.csv.)
C1_ROSTER_PATH = DATA_OUT_DIR / "c1_roster_final_2026-06-11.csv"

OUTGOING_SPECIES = (
    "Scirtothrips aurantii",
    "Ceratothripoides brunneus",
    "Thrips tabaci",
)

NATIVE_SENSITIVITY_SPECIES = (
    "Frankliniella occidentalis",
    "Thrips palmi",
    "Scirtothrips dorsalis",
    "Thrips parvispinus",
)

LAYER2A_SCENARIOS = (
    {
        "scenario": "current",
        "ssp": None,
        "period": "current",
        "label": "current",
    },
    {
        "scenario": "ssp245",
        "ssp": "245",
        "period": "2041-2060",
        "label": "ssp245_2041-2060",
    },
    {
        "scenario": "ssp585",
        "ssp": "585",
        "period": "2061-2080",
        "label": "ssp585_2061-2080",
    },
)

MIN_LAYER2A_TRAINING_RECORDS = 30
MAX_AFRICA_CROP_PIXELS = 25_000
MAX_COUNTRY_CROP_PIXELS = 10_000
MAX_PROTOCOL_B_PIXELS = 20_000
PRIMARY_PRODUCTION_SHARE = 0.01
SENSITIVITY_PRODUCTION_TONNES = 10_000.0

GCM_NOTE = (
    "Disk configuration uses UKESM1-0-LL as the fifth GCM in place of "
    "CNRM-CM6-1, matching the local substitution and downloaded files."
)


@dataclass(frozen=True)
class CropProjection:
    crop_name: str
    crop_code: str
    scenario: str
    period: str
    projection: np.ndarray
    pixel_pool: int
    sample_size: int
    sample_seed: int


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _spam_uri(kind: str, crop_code: str) -> str:
    if kind == "harvested_area":
        return (
            f"zip://{HARVESTED_AREA_ZIP}!"
            f"spam2020V2r0_global_harvested_area/"
            f"spam2020_V2r0_global_H_{crop_code}_A.tif"
        )
    if kind == "production":
        return (
            f"zip://{PRODUCTION_ZIP}!"
            f"spam2020V2r0_global_production/"
            f"spam2020_V2r0_global_P_{crop_code}_A.tif"
        )
    raise ValueError(f"Unknown SPAM raster kind: {kind}")


def _as_float_raster(dataset: rasterio.io.DatasetReader) -> np.ndarray:
    arr = dataset.read(1, masked=True).filled(np.nan).astype("float32", copy=False)
    return np.where(np.isfinite(arr), arr, np.nan)


def _load_active_crops() -> pd.DataFrame:
    crops = pd.read_csv(ANCHOR_CROPS_PATH)
    active = crops[crops["inclusion_status"] == "confirmed"].copy()
    expected = [
        "cowpea",
        "common_bean",
        "tomato",
        "pepper_chilli",
        "eggplant",
        "onion",
        "mango",
        "citrus",
        "groundnut",
        "maize",
    ]
    active["crop_name"] = pd.Categorical(active["crop_name"], categories=expected, ordered=True)
    return active.sort_values("crop_name").reset_index(drop=True)


def _load_host_gate(active_crops: pd.DataFrame) -> pd.DataFrame:
    matrix = pd.read_csv(HOST_MATRIX_PATH)
    positives = matrix[matrix["tier_code"].astype(str).isin({"1", "2", "3"})].copy()
    positives = positives.merge(
        active_crops[["crop_name", "spam_crop_code"]],
        left_on="anchor_crop",
        right_on="crop_name",
        how="inner",
    ).drop(columns=["crop_name"])
    positives["direction"] = np.where(
        positives["species"].isin(OUTGOING_SPECIES),
        "Layer2B_outgoing",
        np.where(positives["species"].isin(INCOMING_SPECIES), "Layer2A_incoming", "not_in_session_scope"),
    )
    scoped = positives[positives["direction"] != "not_in_session_scope"].copy()
    scoped = _apply_c1_roster(scoped)
    return scoped.sort_values(["direction", "species", "anchor_crop"]).reset_index(drop=True)


def _load_c1_roster() -> dict[str, dict[str, str]]:
    """Load the C1 Africa-presence-grade roster (PROVISIONAL until the
    curation FINAL roster replaces C1_ROSTER_PATH). Empty dict if absent
    (then every species defaults to INCLUDE and a warning is printed)."""
    if not C1_ROSTER_PATH.exists():
        print(f"[incoming][C1] WARNING: roster not found at {C1_ROSTER_PATH}; all species default INCLUDE.", flush=True)
        return {}
    roster = pd.read_csv(C1_ROSTER_PATH)
    return {
        str(row["species"]): {
            "c1_decision": str(row["c1_decision"]).strip().upper(),
            "c1_grade": str(row.get("c1_grade", "")),
            "c1_sign_off_required": str(row.get("sign_off_required", "")),
        }
        for _, row in roster.iterrows()
    }


def _apply_c1_roster(scoped: pd.DataFrame) -> pd.DataFrame:
    """Annotate every host-gated row with its C1 decision/grade and DROP
    grade-(i) EXCLUDE rows from the Layer2A_incoming direction (C1 = NOT grade
    (i)). CONTESTED / BORDERLINE rows are KEPT and flagged (design sign-off
    required) — never silently dropped."""
    roster = _load_c1_roster()
    scoped = scoped.copy()
    scoped["c1_decision"] = scoped["species"].map(lambda s: roster.get(s, {}).get("c1_decision", "INCLUDE"))
    scoped["c1_grade"] = scoped["species"].map(lambda s: roster.get(s, {}).get("c1_grade", ""))
    scoped["c1_sign_off_required"] = scoped["species"].map(lambda s: roster.get(s, {}).get("c1_sign_off_required", ""))
    drop = (scoped["direction"] == "Layer2A_incoming") & (scoped["c1_decision"] == "EXCLUDE")
    dropped = sorted(scoped.loc[drop, "species"].unique())
    if dropped:
        print(f"[incoming][C1] grade-(i) EXCLUDE dropped from incoming: {', '.join(dropped)}", flush=True)
    contested = sorted(scoped.loc[scoped["c1_decision"].isin({"CONTESTED", "BORDERLINE"}), "species"].unique())
    if contested:
        print(f"[incoming][C1] KEPT pending sign-off (CONTESTED/BORDERLINE): {', '.join(contested)}", flush=True)
    return scoped[~drop].reset_index(drop=True)


def _species_occurrences(occurrences: pd.DataFrame, species: str, *, country_codes: tuple[str, ...] | None = None) -> pd.DataFrame:
    subset = occurrences[occurrences["species"] == species].copy()
    if country_codes is not None:
        subset = subset[subset["countryCode"].fillna("").isin(country_codes)].copy()
    subset = subset.dropna(subset=["decimalLongitude", "decimalLatitude"])
    return subset.drop_duplicates(subset=["decimalLongitude", "decimalLatitude"]).reset_index(drop=True)


def _sample_training_climate(occurrences: pd.DataFrame) -> np.ndarray:
    coords = list(zip(occurrences["decimalLongitude"], occurrences["decimalLatitude"], strict=True))
    if not coords:
        return np.empty((0, len(BIO_COLUMNS)), dtype="float32")
    climate = sample_historical_bioclim(coords)
    return climate[np.isfinite(climate).all(axis=1)]


def _sample_multiband(path: Path, coordinates: list[tuple[float, float]], *, chunk_size: int = 25_000) -> np.ndarray:
    if not coordinates:
        return np.empty((0, len(BIO_COLUMNS)), dtype="float32")
    chunks: list[np.ndarray] = []
    with rasterio.open(path) as dataset:
        for start in range(0, len(coordinates), chunk_size):
            chunk = coordinates[start : start + chunk_size]
            values = np.asarray(list(dataset.sample(chunk)), dtype="float32")
            nodata = dataset.nodata
            if nodata is not None:
                if math.isnan(float(nodata)):
                    values[np.isnan(values)] = np.nan
                else:
                    values[np.isclose(values, float(nodata))] = np.nan
            chunks.append(values)
    sampled = np.vstack(chunks)
    if sampled.shape[1] != len(BIO_COLUMNS):
        raise RuntimeError(f"Expected 19 BIO bands in {path}, found {sampled.shape[1]}")
    return sampled


def _sample_future_ensemble(
    coordinates: list[tuple[float, float]],
    *,
    ssp: str,
    period: str,
) -> np.ndarray:
    arrays = []
    for gcm in FUTURE_GCMS:
        path = worldclim_cmip6_path(gcm, ssp, period)
        if not path.exists():
            raise FileNotFoundError(path)
        arrays.append(_sample_multiband(path, coordinates))
    stacked = np.stack(arrays, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        ensemble = np.nanmean(stacked, axis=0)
    return ensemble[np.isfinite(ensemble).all(axis=1)]


def _sample_historical_projection(coordinates: list[tuple[float, float]]) -> np.ndarray:
    if not coordinates:
        return np.empty((0, len(BIO_COLUMNS)), dtype="float32")
    sampled = sample_historical_bioclim(coordinates)
    return sampled[np.isfinite(sampled).all(axis=1)]


def _analog_mask_by_range(training: np.ndarray, projection: np.ndarray) -> np.ndarray:
    if training.size == 0 or projection.size == 0:
        return np.zeros(projection.shape[0], dtype=bool)
    t_min = np.nanmin(training, axis=0)
    t_max = np.nanmax(training, axis=0)
    return ((projection >= t_min) & (projection <= t_max)).all(axis=1)


def _bootstrap_ci(mask: np.ndarray, *, replicates: int, seed: int) -> tuple[float | None, float | None]:
    if mask.size == 0:
        return None, None
    return bootstrap_fraction_ci(mask, replicates=replicates, random_state=seed)


def _occurrence_bootstrap_lower(
    training: np.ndarray,
    projection: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> float | None:
    """MAJOR 1 / Option 1 — one-sided CI lower bound via a TRUE occurrence-envelope
    bootstrap. For B replicates: resample the thinned-occurrence training rows
    (with replacement) -> rebuild the MESS min/max envelope from the resample ->
    recompute the within-envelope fraction over the SAME projection-cell sample.
    Return the 2.5th percentile of the B fractions. A min/max envelope bootstrap
    can only SHRINK the envelope (resampling drops climatic extremes), so the
    point (full-envelope) is the maximum achievable fraction and serves as the
    upper bound; the interval is one-sided [lower, point]. The locked min/max
    POINT estimate is UNCHANGED — only the CI uses the resample."""
    n = int(training.shape[0])
    if n == 0 or projection.shape[0] == 0:
        return None
    rng = np.random.default_rng(seed)
    fractions = np.empty(replicates, dtype="float64")
    for b in range(replicates):
        sample = training[rng.integers(0, n, n)]
        lo = sample.min(axis=0)
        hi = sample.max(axis=0)
        fractions[b] = ((projection >= lo) & (projection <= hi)).all(axis=1).mean()
    return float(np.percentile(fractions, 2.5))


def _projection_summary(
    *,
    training: np.ndarray,
    projection: np.ndarray,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    if training.size == 0 or projection.size == 0:
        return {
            "within_envelope_fraction": None,
            "ci_lower": None,
            "ci_upper": None,
            "min_mess": None,
            "median_mess": None,
            "max_mess": None,
            "climate_gate_pass": False,
        }
    mask = _analog_mask_by_range(training, projection)
    point = float(mask.mean())
    # MAJOR 1 / Option 1: one-sided occurrence-envelope bootstrap. The point
    # estimate (min/max MESS, Elith 2010) is UNCHANGED; CI = [2.5th percentile of
    # the occurrence-resampled fractions, point].
    ci_lower = _occurrence_bootstrap_lower(training, projection, replicates=bootstrap_replicates, seed=seed)
    ci_upper = point if ci_lower is not None else None
    scores = mess_score(training, projection)
    return {
        "within_envelope_fraction": point,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "min_mess": float(np.nanmin(scores)),
        "median_mess": float(np.nanmedian(scores)),
        "max_mess": float(np.nanmax(scores)),
        "climate_gate_pass": bool(mask.any()),
    }


def _country_code_remap(row: pd.Series) -> str:
    iso_a3 = row.get("ISO_A3")
    adm0_a3 = row.get("ADM0_A3")
    candidate = iso_a3 if iso_a3 and iso_a3 != "-99" else adm0_a3
    if candidate == "SDS":
        return "SSD"
    return str(candidate)


def _load_country_mask(reference_uri: str) -> tuple[np.ndarray, dict[int, dict[str, str]], np.ndarray]:
    countries = gpd.read_file(COUNTRIES_PATH).reset_index(drop=True)
    with rasterio.open(reference_uri) as dataset:
        transform = dataset.transform
        shape = (dataset.height, dataset.width)
    countries["_country_id"] = np.arange(1, len(countries) + 1, dtype=np.uint16)
    shapes = [(geom, int(country_id)) for geom, country_id in zip(countries.geometry, countries["_country_id"], strict=True)]
    country_mask = features.rasterize(shapes, out_shape=shape, transform=transform, fill=0, dtype="uint16")
    metadata: dict[int, dict[str, str]] = {}
    africa_ids: list[int] = []
    for _, row in countries.iterrows():
        country_id = int(row["_country_id"])
        continent = str(row.get("CONTINENT", ""))
        iso_a2 = str(row.get("ISO_A2", ""))
        name = str(row.get("NAME", ""))
        is_north_africa = (
            iso_a2 in NORTH_AFRICA_EXCLUDE_ISO_A2 or name in NORTH_AFRICA_EXCLUDE_NAME_FALLBACK
        )
        if continent == "Africa" and not (RESTRICT_TO_SUB_SAHARAN and is_north_africa):
            africa_ids.append(country_id)
        metadata[country_id] = {
            "iso_a2": str(row.get("ISO_A2", "")),
            "iso_a3": _country_code_remap(row),
            "country_name": str(row.get("NAME", "")),
            "continent": continent,
        }
    africa_mask = np.isin(country_mask, np.asarray(africa_ids, dtype=np.uint16))
    return country_mask, metadata, africa_mask


def _sample_rows_cols(
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    max_points: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    pool = int(rows.size)
    if rows.size > max_points:
        rng = np.random.default_rng(seed)
        selected = rng.choice(rows.size, size=max_points, replace=False)
        rows = rows[selected]
        cols = cols[selected]
    return rows, cols, pool


def _coords_from_rows_cols(uri: str, rows: np.ndarray, cols: np.ndarray) -> list[tuple[float, float]]:
    with rasterio.open(uri) as dataset:
        xs, ys = xy(dataset.transform, rows, cols, offset="center")
    return list(zip(xs, ys, strict=True))


def _build_africa_crop_projections(
    active_crops: pd.DataFrame,
    africa_mask: np.ndarray,
) -> dict[tuple[str, str], CropProjection]:
    projections: dict[tuple[str, str], CropProjection] = {}
    for crop_idx, crop in active_crops.reset_index(drop=True).iterrows():
        crop_name = str(crop["crop_name"])
        crop_code = str(crop["spam_crop_code"])
        uri = _spam_uri("harvested_area", crop_code)
        with rasterio.open(uri) as dataset:
            arr = _as_float_raster(dataset)
            valid = np.isfinite(arr) & (arr > 0) & africa_mask
            rows, cols = np.where(valid)
        seed = DEFAULT_RANDOM_STATE + int(crop_idx) * 101
        rows, cols, pool = _sample_rows_cols(
            rows,
            cols,
            max_points=MAX_AFRICA_CROP_PIXELS,
            seed=seed,
        )
        coords = _coords_from_rows_cols(uri, rows, cols)
        print(
            f"[incoming] {crop_name}: sampled {len(coords)} of {pool} African crop pixels",
            flush=True,
        )
        for scenario in LAYER2A_SCENARIOS:
            print(
                f"[incoming]   sampling climate for {crop_name} / {scenario['label']}",
                flush=True,
            )
            if scenario["ssp"] is None:
                projection = _sample_historical_projection(coords)
            else:
                projection = _sample_future_ensemble(
                    coords,
                    ssp=str(scenario["ssp"]),
                    period=str(scenario["period"]),
                )
            projections[(crop_name, str(scenario["label"]))] = CropProjection(
                crop_name=crop_name,
                crop_code=crop_code,
                scenario=str(scenario["scenario"]),
                period=str(scenario["period"]),
                projection=projection,
                pixel_pool=pool,
                sample_size=int(projection.shape[0]),
                sample_seed=seed,
            )
    return projections


def _production_status(primary: bool, sensitivity: bool) -> str:
    if primary and sensitivity:
        return "both"
    if primary:
        return "primary"
    if sensitivity:
        return "sensitivity_only"
    return "none"


def _build_crop_country_production(
    active_crops: pd.DataFrame,
    country_mask: np.ndarray,
    country_meta: dict[int, dict[str, str]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    country_ids = np.arange(1, len(country_meta) + 1, dtype=np.uint16)
    for _, crop in active_crops.iterrows():
        crop_name = str(crop["crop_name"])
        crop_code = str(crop["spam_crop_code"])
        uri = _spam_uri("production", crop_code)
        with rasterio.open(uri) as dataset:
            production = _as_float_raster(dataset)
        production = np.where(np.isfinite(production) & (production > 0), production, 0.0)
        global_total = float(production.sum())
        totals = np.bincount(
            country_mask.ravel(),
            weights=production.ravel(),
            minlength=len(country_meta) + 1,
        )
        for country_id in country_ids:
            total = float(totals[int(country_id)])
            if total <= 0.0:
                continue
            share = total / global_total if global_total > 0 else 0.0
            primary = share >= PRIMARY_PRODUCTION_SHARE
            sensitivity = total >= SENSITIVITY_PRODUCTION_TONNES
            meta = country_meta[int(country_id)]
            rows.append(
                {
                    "anchor_crop": crop_name,
                    "spam_crop_code": crop_code,
                    "country_id": int(country_id),
                    "iso_a2": meta["iso_a2"],
                    "iso_a3": meta["iso_a3"],
                    "country_name": meta["country_name"],
                    "continent": meta["continent"],
                    "country_production_t": total,
                    "global_production_t": global_total,
                    "country_share_global": share,
                    "primary_threshold_met": bool(primary),
                    "sensitivity_threshold_met": bool(sensitivity),
                    "production_threshold_status": _production_status(primary, sensitivity),
                }
            )
    return pd.DataFrame(rows)


def _host_gate_with_counts(host_gate: pd.DataFrame, occurrences: pd.DataFrame) -> pd.DataFrame:
    cleaned_africa_counts = _cleaned_africa_counts()
    global_counts = occurrences.groupby("species").size().to_dict()
    africa_counts = occurrences[occurrences["countryCode"].isin(_africa_iso2_codes())].groupby("species").size().to_dict()
    manifest = host_gate.copy()
    manifest["n_thinned_global"] = manifest["species"].map(global_counts).fillna(0).astype(int)
    manifest["n_thinned_africa"] = manifest["species"].map(africa_counts).fillna(0).astype(int)
    manifest["n_cleaned_africa"] = manifest["species"].map(cleaned_africa_counts).fillna(0).astype(int)
    manifest["africa_presence_grade"] = manifest["n_cleaned_africa"].map(_africa_presence_grade)
    return manifest


def _africa_iso2_codes() -> set[str]:
    countries = gpd.read_file(COUNTRIES_PATH)
    codes = set(countries.loc[countries["CONTINENT"] == "Africa", "ISO_A2"].dropna().astype(str))
    codes.update({"RE", "YT", "SH"})  # Sub-Saharan island territories
    if RESTRICT_TO_SUB_SAHARAN:
        codes -= set(NORTH_AFRICA_EXCLUDE_ISO_A2)
    return codes


def _cleaned_africa_counts() -> dict[str, int]:
    cleaned = pd.read_parquet(PROJECT_DIR / "data/processed/thrips_cleaned.parquet", columns=["species", "countryCode"])
    africa = cleaned[cleaned["countryCode"].isin(_africa_iso2_codes())]
    return africa.groupby("species").size().to_dict()


def _africa_presence_grade(n_cleaned_africa: int) -> str:
    if n_cleaned_africa >= 3:
        return "caveat"
    if n_cleaned_africa >= 1:
        return "flag"
    return "none"


# DELTA 5 — bootstrap-sensitivity subsample. ARCHITECT-RESOLVED 2026-06-11
# (supersedes the earlier rank-tertile fallback): draw from the C1-IN
# reported-fraction set (21), NOT the host-gated 14 — every C1-IN species gets a
# within-envelope fraction (host-empty ones computed-but-moot), so all are
# eligible for the CI-estimator sensitivity test. On the 21 the fixed bands hold
# (low <=35 / mid 100-300 / high >=500). H. haemorrhoidalis is C1-OUT -> swapped
# for T. fuscipennis (211) in mid-n. High-n is 2 of 3 because L. denticornis
# (566) is C1-OUT; the shortfall is LOGGED and ACCEPTED for this supplementary
# CI-robustness check (bands NOT relaxed, NOT reverted to tertiles).
# NB EXECUTION-DESIGN GAP (flagged to review): the engine currently computes
# the within-envelope fraction + B=5000 CI only inside the host-gated
# species x crop loop, so the 2 host-empty subsample members (H. tritici,
# T. angusticeps) need a species-level African-terrestrial projection path
# before their supplementary CI rows can be populated.
D042_BANDS = (("low", 0, 35), ("mid", 100, 300), ("high", 500, 10**9))
D042_SENSITIVITY_SUBSAMPLE = (
    # low-n (<=35)
    "Haplothrips tritici", "Thrips angusticeps", "Echinothrips americanus",
    # mid-n (100-300)  [T. fuscipennis swapped in for C1-OUT H. haemorrhoidalis]
    "Thrips atratus", "Frankliniella tritici", "Thrips fuscipennis",
    # high-n (>=500)  [2 of 3: L. denticornis 566 is C1-OUT -> shortfall logged]
    "Frankliniella intonsa", "Thrips major",
)


def _selected_sensitivity_species(manifest: pd.DataFrame) -> set[str]:
    """Return the design-resolved subsample (drawn from the C1-IN 21).
    Guards: warn if any member is not C1-IN per the roster; log the high-n
    shortfall. `manifest` is accepted for call-site stability but not used for
    selection (the subsample is the resolved decision, not a host-gated draw)."""
    roster = _load_c1_roster()
    c1_in = {s for s, v in roster.items() if v["c1_decision"] == "INCLUDE"}
    subsample = list(D042_SENSITIVITY_SUBSAMPLE)
    not_in = [s for s in subsample if c1_in and s not in c1_in]
    if not_in:
        print(f"[incoming] WARNING: subsample members NOT C1-IN per roster: {not_in}", flush=True)
    bands = {
        "low(<=35)": subsample[0:3],
        "mid(100-300)": subsample[3:6],
        "high(>=500)": subsample[6:8],
    }
    print(f"[incoming] sensitivity subsample (design-resolved, C1-IN set): {bands}", flush=True)
    print("[incoming] high-n shortfall: 2 of 3 (L. denticornis 566 is C1-OUT) — accepted; bands not relaxed.", flush=True)
    return set(subsample)


def _run_layer2a(
    manifest: pd.DataFrame,
    occurrences: pd.DataFrame,
    projections: dict[tuple[str, str], CropProjection],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    native_rows: list[dict[str, object]] = []
    incoming = manifest[manifest["direction"] == "Layer2A_incoming"].copy()
    sensitivity_species = _selected_sensitivity_species(manifest)

    training_cache: dict[str, np.ndarray] = {}
    native_cache: dict[str, tuple[str, np.ndarray, str]] = {}
    for species in sorted(incoming["species"].unique()):
        print(f"[incoming] training climate: {species}", flush=True)
        occ = _species_occurrences(occurrences, species)
        training_cache[species] = _sample_training_climate(occ)
        if species in NATIVE_SENSITIVITY_SPECIES:
            rule = ACCESSIBLE_AREA_CALIBRATION_RULES.get(species)
            if rule is None:
                native_cache[species] = ("missing_native_country_rule", np.empty((0, len(BIO_COLUMNS))), "")
            else:
                country_codes = tuple(rule["country_codes"])
                native_occ = _species_occurrences(occurrences, species, country_codes=country_codes)
                native_cache[species] = (
                    "computed" if len(native_occ) else "empty_native_occurrence_subset",
                    _sample_training_climate(native_occ),
                    ",".join(country_codes),
                )

    for _, gate in incoming.iterrows():
        species = str(gate["species"])
        crop = str(gate["anchor_crop"])
        n_thinned = int(gate["n_thinned_global"])
        training = training_cache[species]
        print(f"[incoming] evaluating {species} x {crop}", flush=True)
        for scenario in LAYER2A_SCENARIOS:
            label = str(scenario["label"])
            projection = projections[(crop, label)]
            base = {
                "species": species,
                "anchor_crop": crop,
                "spam_crop_code": str(gate["spam_crop_code"]),
                "tier_code": str(gate["tier_code"]),
                "scenario": projection.scenario,
                "period": projection.period,
                "scenario_label": label,
                "n_thinned_global": n_thinned,
                "n_thinned_africa": int(gate["n_thinned_africa"]),
                "n_cleaned_africa": int(gate["n_cleaned_africa"]),
                "africa_presence_grade": str(gate["africa_presence_grade"]),
                "projection_pixel_pool": projection.pixel_pool,
                "projection_sample_size": projection.sample_size,
                "projection_sample_seed": projection.sample_seed,
                "gcm_ensemble": ",".join(FUTURE_GCMS) if scenario["ssp"] is not None else "current_observed",
                "gcm_note": GCM_NOTE if scenario["ssp"] is not None else "",
                "ci_method": "occurrence_envelope_bootstrap_minmax_onesided",
                "bootstrap_replicates": TRACK1_MESS_BOOTSTRAP_REPLICATES,
                "sensitivity_bootstrap_replicates": 5000 if species in sensitivity_species else None,
            }
            if n_thinned < MIN_LAYER2A_TRAINING_RECORDS or training.shape[0] < MIN_LAYER2A_TRAINING_RECORDS:
                rows.append(
                    {
                        **base,
                        "climate_gate_status": "insufficient_thinned_occurrences",
                        "within_envelope_fraction": None,
                        "ci_lower": None,
                        "ci_upper": None,
                        "sensitivity_ci_lower_5000": None,
                        "sensitivity_ci_upper_5000": None,
                        "sensitivity_ci_half_width_delta": None,
                        "min_mess": None,
                        "median_mess": None,
                        "max_mess": None,
                        "climate_gate_pass": False,
                    }
                )
                continue
            summary = _projection_summary(
                training=training,
                projection=projection.projection,
                bootstrap_replicates=TRACK1_MESS_BOOTSTRAP_REPLICATES,
                seed=DEFAULT_RANDOM_STATE,
            )
            sensitivity_lower = sensitivity_upper = sensitivity_delta = None
            if species in sensitivity_species and projection.projection.size:
                # B=5000 one-sided occurrence bootstrap; compare the downward
                # width (point - lower) at B=5000 vs B=1000 (escalation if Δ>0.02).
                sensitivity_lower = _occurrence_bootstrap_lower(
                    training, projection.projection, replicates=5000, seed=DEFAULT_RANDOM_STATE + 5000
                )
                sensitivity_upper = summary["within_envelope_fraction"]  # one-sided upper = point
                if summary["ci_lower"] is not None and sensitivity_lower is not None:
                    point_f = float(summary["within_envelope_fraction"])
                    width_1000 = point_f - float(summary["ci_lower"])
                    width_5000 = point_f - float(sensitivity_lower)
                    sensitivity_delta = width_5000 - width_1000
            rows.append(
                {
                    **base,
                    "climate_gate_status": "computed",
                    **summary,
                    "sensitivity_ci_lower_5000": sensitivity_lower,
                    "sensitivity_ci_upper_5000": sensitivity_upper,
                    "sensitivity_ci_half_width_delta": sensitivity_delta,
                }
            )

            if species in native_cache:
                native_status, native_training, native_country_codes = native_cache[species]
                if native_status == "computed" and native_training.shape[0] > 0:
                    native_summary = _projection_summary(
                        training=native_training,
                        projection=projection.projection,
                        bootstrap_replicates=TRACK1_MESS_BOOTSTRAP_REPLICATES,
                        seed=DEFAULT_RANDOM_STATE + 17,
                    )
                    native_fraction = native_summary["within_envelope_fraction"]
                    realized_fraction = summary["within_envelope_fraction"]
                    delta = (
                        float(realized_fraction) - float(native_fraction)
                        if realized_fraction is not None and native_fraction is not None
                        else None
                    )
                else:
                    native_summary = {
                        "within_envelope_fraction": None,
                        "ci_lower": None,
                        "ci_upper": None,
                        "climate_gate_pass": False,
                    }
                    native_fraction = None
                    delta = None
                native_rows.append(
                    {
                        "species": species,
                        "anchor_crop": crop,
                        "scenario": projection.scenario,
                        "period": projection.period,
                        "scenario_label": label,
                        "status": native_status,
                        "native_country_codes": native_country_codes,
                        "realized_within_envelope_fraction": summary["within_envelope_fraction"],
                        "native_within_envelope_fraction": native_fraction,
                        "delta_realized_minus_native": delta,
                        "native_ci_lower": native_summary["ci_lower"],
                        "native_ci_upper": native_summary["ci_upper"],
                    }
                )

    result = pd.DataFrame(rows)
    native = pd.DataFrame(native_rows)
    computed = result[result["climate_gate_status"] == "computed"].copy()
    if computed.empty:
        species_summary = pd.DataFrame()
    else:
        species_summary = (
            computed.groupby(["species", "scenario", "period"], as_index=False)
            .agg(
                host_gated_cells=("anchor_crop", "nunique"),
                climate_gate_passing_cells=("climate_gate_pass", "sum"),
                max_within_envelope_fraction=("within_envelope_fraction", "max"),
                mean_within_envelope_fraction=("within_envelope_fraction", "mean"),
                n_thinned_global=("n_thinned_global", "max"),
                n_cleaned_africa=("n_cleaned_africa", "max"),
                africa_presence_grade=("africa_presence_grade", "first"),
            )
            .sort_values(["scenario", "max_within_envelope_fraction", "species"], ascending=[True, False, True])
            .reset_index(drop=True)
        )
    return result, species_summary, native


def _protocol_b_training(species_occ: pd.DataFrame) -> tuple[np.ndarray, int, str]:
    if species_occ.empty:
        return np.empty((0, len(BIO_COLUMNS)), dtype="float32"), 0, "empty"
    polygon, area_km2 = build_buffered_convex_hull(species_occ)
    reference_uri = _spam_uri("harvested_area", "COWP")
    with rasterio.open(reference_uri) as dataset:
        mask = features.rasterize(
            [(polygon.geometry.union_all(), 1)],
            out_shape=(dataset.height, dataset.width),
            transform=dataset.transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)
        rows, cols = np.where(mask)
    rows, cols, pool = _sample_rows_cols(
        rows,
        cols,
        max_points=MAX_PROTOCOL_B_PIXELS,
        seed=DEFAULT_RANDOM_STATE + 303,
    )
    coords = _coords_from_rows_cols(reference_uri, rows, cols)
    climate = _sample_historical_projection(coords)
    if climate.size == 0:
        return climate, pool, f"buffer_area_km2={area_km2:.1f}"
    occ_climate = _sample_training_climate(species_occ)
    combined = np.vstack([occ_climate, climate]) if occ_climate.size else climate
    combined = combined[np.isfinite(combined).all(axis=1)]
    return combined, pool, f"buffer_area_km2={area_km2:.1f}"


def _country_crop_projection(
    *,
    crop_code: str,
    country_id: int,
    country_mask: np.ndarray,
    scenario: dict[str, object],
    seed: int,
) -> tuple[np.ndarray, int, int]:
    uri = _spam_uri("harvested_area", crop_code)
    with rasterio.open(uri) as dataset:
        harvested = _as_float_raster(dataset)
        valid = np.isfinite(harvested) & (harvested > 0) & (country_mask == country_id)
        rows, cols = np.where(valid)
    rows, cols, pool = _sample_rows_cols(
        rows,
        cols,
        max_points=MAX_COUNTRY_CROP_PIXELS,
        seed=seed,
    )
    coords = _coords_from_rows_cols(uri, rows, cols)
    if scenario["ssp"] is None:
        projection = _sample_historical_projection(coords)
    else:
        projection = _sample_future_ensemble(coords, ssp=str(scenario["ssp"]), period=str(scenario["period"]))
    return projection, pool, int(projection.shape[0])


def _run_layer2b(
    manifest: pd.DataFrame,
    occurrences: pd.DataFrame,
    crop_country: pd.DataFrame,
    country_mask: np.ndarray,
) -> pd.DataFrame:
    outgoing = manifest[manifest["direction"] == "Layer2B_outgoing"].copy()
    country_candidates = crop_country[
        (crop_country["continent"] != "Africa")
        & (crop_country["production_threshold_status"] != "none")
    ].copy()
    rows: list[dict[str, object]] = []
    training_cache: dict[tuple[str, str], tuple[np.ndarray, str, int, str]] = {}
    africa_codes = tuple(sorted(_africa_iso2_codes()))

    for species in sorted(outgoing["species"].unique()):
        africa_occ = _species_occurrences(occurrences, species, country_codes=africa_codes)
        protocol_a = _sample_training_climate(africa_occ)
        training_cache[(species, "A")] = (
            protocol_a,
            "africa_only_thinned_occurrence_envelope",
            len(africa_occ),
            "occurrence_points_only",
        )
        protocol_b, pool, note = _protocol_b_training(africa_occ)
        training_cache[(species, "B")] = (
            protocol_b,
            "africa_only_thinned_plus_500km_accessible_area",
            len(africa_occ),
            f"{note}; accessible_area_pixel_pool={pool}",
        )

    projection_cache: dict[tuple[str, int, str], tuple[np.ndarray, int, int]] = {}
    for _, gate in outgoing.iterrows():
        species = str(gate["species"])
        crop = str(gate["anchor_crop"])
        crop_code = str(gate["spam_crop_code"])
        candidates = country_candidates[country_candidates["anchor_crop"] == crop]
        for _, country in candidates.iterrows():
            country_id = int(country["country_id"])
            for scenario in LAYER2A_SCENARIOS:
                scenario_label = str(scenario["label"])
                cache_key = (crop, country_id, scenario_label)
                if cache_key not in projection_cache:
                    seed = DEFAULT_RANDOM_STATE + country_id + len(projection_cache)
                    projection_cache[cache_key] = _country_crop_projection(
                        crop_code=crop_code,
                        country_id=country_id,
                        country_mask=country_mask,
                        scenario=scenario,
                        seed=seed,
                    )
                projection, pixel_pool, sample_size = projection_cache[cache_key]
                for protocol in ("A", "B"):
                    training, definition, n_occ, training_note = training_cache[(species, protocol)]
                    summary = _projection_summary(
                        training=training,
                        projection=projection,
                        bootstrap_replicates=TRACK1_MESS_BOOTSTRAP_REPLICATES,
                        seed=DEFAULT_RANDOM_STATE + 29,
                    )
                    exdet_fraction = None
                    within_with_type2 = None
                    exdet_status = "not_computed"
                    if training.size and projection.size and training.shape[0] >= 2:
                        try:
                            analog = _analog_mask_by_range(training, projection)
                            type2 = exdet_type2_mask(training, projection)
                            exdet_fraction = float(type2.mean())
                            within_with_type2 = float((analog & type2).mean())
                            exdet_status = "computed_pseudo_inverse_flag_only"
                        except Exception as exc:  # noqa: BLE001 - diagnostic is written to output.
                            exdet_status = f"failed:{type(exc).__name__}"
                    rows.append(
                        {
                            "species": species,
                            "anchor_crop": crop,
                            "spam_crop_code": crop_code,
                            "tier_code": str(gate["tier_code"]),
                            "protocol": protocol,
                            "training_definition": definition,
                            "training_note": training_note,
                            "n_africa_thinned_occurrences": n_occ,
                            "n_training_rows": int(training.shape[0]),
                            "iso_a2": str(country["iso_a2"]),
                            "iso_a3": str(country["iso_a3"]),
                            "country_name": str(country["country_name"]),
                            "continent": str(country["continent"]),
                            "scenario": str(scenario["scenario"]),
                            "period": str(scenario["period"]),
                            "scenario_label": scenario_label,
                            "country_production_t": float(country["country_production_t"]),
                            "global_production_t": float(country["global_production_t"]),
                            "country_share_global": float(country["country_share_global"]),
                            "primary_threshold_met": bool(country["primary_threshold_met"]),
                            "sensitivity_threshold_met": bool(country["sensitivity_threshold_met"]),
                            "production_threshold_status": str(country["production_threshold_status"]),
                            "projection_pixel_pool": pixel_pool,
                            "projection_sample_size": sample_size,
                            "ci_method": "binomial_bootstrap_over_projection_mask",
                            "bootstrap_replicates": TRACK1_MESS_BOOTSTRAP_REPLICATES,
                            "gcm_ensemble": ",".join(FUTURE_GCMS) if scenario["ssp"] is not None else "current_observed",
                            "gcm_note": GCM_NOTE if scenario["ssp"] is not None else "",
                            "climate_gate_status": "computed" if training.size and projection.size else "empty_training_or_projection",
                            **summary,
                            "exdet2_fraction": exdet_fraction,
                            "within_envelope_with_exdet2_fraction": within_with_type2,
                            "exdet2_status": exdet_status,
                        }
                    )
    return pd.DataFrame(rows)


def _write_report(
    *,
    manifest: pd.DataFrame,
    layer2a: pd.DataFrame,
    layer2a_species: pd.DataFrame,
    native: pd.DataFrame,
    crop_country: pd.DataFrame,
    layer2b: pd.DataFrame,
) -> None:
    REPORT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    computed_2a = (
        layer2a[layer2a["climate_gate_status"] == "computed"]
        if "climate_gate_status" in layer2a.columns
        else pd.DataFrame()
    )
    insufficient = (
        layer2a[layer2a["climate_gate_status"] == "insufficient_thinned_occurrences"]["species"]
        .drop_duplicates()
        .sort_values()
        .tolist()
        if "climate_gate_status" in layer2a.columns
        else []
    )
    current_2a = (
        computed_2a[computed_2a["scenario"] == "ssp245"].copy()
        if "scenario" in computed_2a.columns
        else pd.DataFrame()
    )
    top_incoming = (
        current_2a.sort_values(["within_envelope_fraction", "tier_code", "species"], ascending=[False, False, True])
        .head(10)
        if not current_2a.empty
        else pd.DataFrame()
    )
    primary_2b = (
        layer2b[
            (layer2b["scenario"] == "current")
            & (layer2b["protocol"] == "A")
            & (layer2b["climate_gate_pass"])
        ].copy()
        if {"scenario", "protocol", "climate_gate_pass"}.issubset(layer2b.columns)
        else pd.DataFrame()
    )
    layer2b_ran = not layer2b.empty  # MAJOR 3 guard: emit 2B sections only when the outgoing screen actually ran
    lines = [
        "# Climate-Screen Execution Report",
        "",
        f"Generated: `{_now()}`",
        "",
        "## Scope",
        "",
        f"- Host-gated matrix cells evaluated: `{len(manifest)}`",
        f"- the incoming screen host-gated cells: `{len(manifest[manifest['direction'] == 'Layer2A_incoming'])}`",
        f"- the outgoing screen host-gated cells: `{len(manifest[manifest['direction'] == 'Layer2B_outgoing'])}`{'' if layer2b_ran else ' (present in matrix only; **the outgoing screen NOT run this cycle** — separate pending workstream)'}",
        f"- the incoming screen species below the n >= {MIN_LAYER2A_TRAINING_RECORDS} climate floor: `{', '.join(insufficient) if insufficient else 'none'}`",
        "",
        "## Climate And Crop Inputs",
        "",
        f"- Current and future climate scenarios: `{', '.join(s['label'] for s in LAYER2A_SCENARIOS)}`",
        f"- GCM ensemble from disk: `{', '.join(FUTURE_GCMS)}`",
        f"- GCM note: {GCM_NOTE}",
        f"- Africa crop-pixel sample cap per crop: `{MAX_AFRICA_CROP_PIXELS}`",
        f"- Country crop-pixel sample cap: `{MAX_COUNTRY_CROP_PIXELS}`",
        f"- the outgoing screen production thresholds: primary `>= {PRIMARY_PRODUCTION_SHARE:.0%}` global production; sensitivity `>= {SENSITIVITY_PRODUCTION_TONNES:,.0f} t yr-1`",
        "",
        "## Output Files",
        "",
        f"- `{HOST_GATED_MANIFEST_PATH}`",
        f"- `{CROP_COUNTRY_PRODUCTION_PATH}`",
        f"- `{LAYER2A_PATH}`",
        f"- `{LAYER2A_SPECIES_SUMMARY_PATH}`",
        f"- `{LAYER2A_NATIVE_SENSITIVITY_PATH}`",
        *([f"- `{LAYER2B_PATH}`"] if layer2b_ran else []),
        "",
        "## Top Incoming Rows Under SSP2-4.5 2041-2060",
        "",
    ]
    if top_incoming.empty:
        lines.append("No computed incoming rows.")
    else:
        for _, row in top_incoming.iterrows():
            lines.append(
                "- "
                f"{row['species']} x {row['anchor_crop']}: "
                f"{float(row['within_envelope_fraction']):.3f} "
                f"[{float(row['ci_lower']):.3f}, {float(row['ci_upper']):.3f}], "
                f"Tier {row['tier_code']}"
            )
    lines.extend(
        [
            "",
            *(
                [
                    "## the outgoing screen Current Protocol A Passing Rows",
                    "",
                    f"- Rows passing both host and current-climate gates: `{len(primary_2b)}`",
                    f"- Countries represented: `{primary_2b['iso_a3'].nunique() if not primary_2b.empty else 0}`",
                ]
                if layer2b_ran
                else [
                    "## the outgoing screen — NOT run this cycle",
                    "",
                    "- the outgoing screen was **not executed** in this run (`--layer 2a`); any `0 passing` it would print is an empty DataFrame, not a computed result. the outgoing screen is a **separate pending workstream**; prior 2B outputs/figures (2026-04-28) are stale and were archived.",
                ]
            ),
            "",
            "## Caveats",
            "",
            "- The host-association matrix was treated as the binding host gate and was not re-curated.",
            f"- Incoming candidate set = 33 species; training on production 2.5-arc-min envelopes ({INCOMING_ENVELOPE_MANIFEST_PATH.name}).",
            f"- C1 (Africa-presence grade): grade-(i) species are DROPPED from incoming per the FINAL roster ({C1_ROSTER_PATH.name}); 12 EXCLUDE / 21 INCLUDE (curation, MOD/LOW IN tier processing-verified).",
            f"- MESS African denominator = SUB-SAHARAN Africa (Option B, committed); North-African territories {sorted(NORTH_AFRICA_EXCLUDE_ISO_A2)} excluded; Sudan + South Sudan retained.",
            "- ExDet-2 is reported as flag-only. For small Africa-only training samples, the implementation uses the repository's pseudo-inverse diagnostic path and writes that status explicitly.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n")

    payload = {
        "generated_at": _now(),
        "host_matrix": str(HOST_MATRIX_PATH),
        "anchor_crops": str(ANCHOR_CROPS_PATH),
        "thinned_occurrences": str(THINNED_OCCURRENCES_PATH),
        "incoming_species": list(INCOMING_SPECIES),
        "outgoing_species": list(OUTGOING_SPECIES),
        "future_gcms": list(FUTURE_GCMS),
        "gcm_note": GCM_NOTE,
        "layer2a_ci_method": "occurrence_envelope_bootstrap_minmax_onesided",
        "layer2b_ran": bool(layer2b_ran),
        "thresholds": {
            "layer2a_min_thinned_records": MIN_LAYER2A_TRAINING_RECORDS,
            "layer2b_primary_production_share": PRIMARY_PRODUCTION_SHARE,
            "layer2b_sensitivity_production_tonnes": SENSITIVITY_PRODUCTION_TONNES,
            "mess_threshold": TRACK1_ANALOG_THRESHOLD,
        },
        "outputs": {
            "host_gated_manifest": str(HOST_GATED_MANIFEST_PATH),
            "crop_country_production": str(CROP_COUNTRY_PRODUCTION_PATH),
            "layer2a": str(LAYER2A_PATH),
            "layer2a_species_summary": str(LAYER2A_SPECIES_SUMMARY_PATH),
            "layer2a_native_sensitivity": str(LAYER2A_NATIVE_SENSITIVITY_PATH),
            "layer2b": (str(LAYER2B_PATH) if layer2b_ran else "NOT_RUN_THIS_CYCLE"),
            "report": str(REPORT_PATH),
        },
    }
    PROVENANCE_PATH.write_text(json.dumps(payload, indent=2) + "\n")


def _load_incoming_envelope_occurrences() -> pd.DataFrame:
    """DELTA 1 — load the production 2.5-arc-min thinned envelopes for the
    incoming set via incoming_envelope_manifest_2026-06-11.csv (30 redesign +
    3 canonical), resolved relative to PROJECT_DIR."""
    manifest = pd.read_csv(INCOMING_ENVELOPE_MANIFEST_PATH)
    cols = ["species", "decimalLongitude", "decimalLatitude", "countryCode"]
    frames = [pd.read_parquet(PROJECT_DIR / str(row["envelope_path"]), columns=cols) for _, row in manifest.iterrows()]
    return pd.concat(frames, ignore_index=True)


def _build_occurrence_frame() -> pd.DataFrame:
    """DELTA 1 — the incoming screen trains incoming species on the production envelopes;
    all other species (the outgoing screen / outgoing, counts) keep the prelim master.
    Incoming and outgoing species are disjoint, so the concatenation yields one
    occurrences frame with production coords for incoming, master for the rest."""
    cols = ["species", "decimalLongitude", "decimalLatitude", "countryCode"]
    master = pd.read_parquet(THINNED_OCCURRENCES_PATH, columns=cols)
    incoming = _load_incoming_envelope_occurrences()
    return pd.concat(
        [
            master[~master["species"].isin(INCOMING_SPECIES)],
            incoming[incoming["species"].isin(INCOMING_SPECIES)],
        ],
        ignore_index=True,
    )


def _build_subsaharan_terrestrial_projection(
    africa_mask: np.ndarray,
    reference_uri: str,
) -> tuple[dict[str, np.ndarray], int]:
    """Species-level Sub-Saharan TERRESTRIAL projection (crop-agnostic),
    the 'African terrestrial cells' denominator. Samples bioclim at Sub-Saharan
    African land cells (africa_mask already excludes the 6 N-African territories per
   ) for current + 2 future scenarios. Feeds ONLY the CI-robustness table;
    does NOT touch the crop-gated shortlist."""
    rows, cols = np.where(africa_mask)
    rows, cols, pool = _sample_rows_cols(rows, cols, max_points=MAX_AFRICA_CROP_PIXELS, seed=DEFAULT_RANDOM_STATE)
    coords = _coords_from_rows_cols(reference_uri, rows, cols)
    projections: dict[str, np.ndarray] = {}
    for scenario in LAYER2A_SCENARIOS:
        if scenario["ssp"] is None:
            projections[str(scenario["label"])] = _sample_historical_projection(coords)
        else:
            projections[str(scenario["label"])] = _sample_future_ensemble(
                coords, ssp=str(scenario["ssp"]), period=str(scenario["period"])
            )
    return projections, pool


def _run_d042_sensitivity(
    occurrences: pd.DataFrame,
    terrestrial_projections: dict[str, np.ndarray],
    pool: int,
    host_gated_species: set[str],
) -> pd.DataFrame:
    """Supplementary CI-robustness: species-level Sub-Saharan terrestrial
    within-envelope fraction (one-sided MESS>=0, Elith 2010) + B=1000 vs B=5000 CI
    for the 8 subsample species (incl. the 2 host-empty). Crop-agnostic, labeled
    distinctly; does NOT feed the shortlist (host-empty species emit no shortlist row)."""
    rows: list[dict[str, object]] = []
    for sp in sorted(D042_SENSITIVITY_SUBSAMPLE):
        occ = _species_occurrences(occurrences, sp)
        training = _sample_training_climate(occ)
        n_thinned = int(len(occ))
        host_status = "host_gated" if sp in host_gated_species else "host_empty"
        for label, projection in terrestrial_projections.items():
            base = {
                "species": sp,
                "n_thinned": n_thinned,
                "host_status": host_status,
                "scenario_label": label,
                "denominator": "subsaharan_terrestrial_crop_agnostic",
                "mess_threshold": TRACK1_ANALOG_THRESHOLD,
                "projection_cell_pool": pool,
                "projection_sample_size": int(projection.shape[0]),
            }
            if training.size == 0 or projection.size == 0:
                rows.append({
                    **base, "within_envelope_fraction_terrestrial": None,
                    "ci_lower_1000": None, "ci_upper_1000": None,
                    "ci_lower_5000": None, "ci_upper_5000": None,
                    "downward_width_1000": None, "downward_width_5000": None,
                    "width_delta_5000_minus_1000": None, "escalate_to_5000": None,
                    "status": "insufficient_training_or_projection",
                })
                continue
            # MAJOR 1 / Option 1: one-sided occurrence-envelope bootstrap. Point
            # (min/max) unchanged; CI = [2.5th-pct lower, point]; the check compares the
            # DOWNWARD width (point - lower) at B=1000 vs B=5000 (now occurrence-n
            # dependent → a real convergence test); escalate if |Δ| > 0.02.
            mask = _analog_mask_by_range(training, projection)
            point = float(mask.mean())
            lo1 = _occurrence_bootstrap_lower(training, projection, replicates=TRACK1_MESS_BOOTSTRAP_REPLICATES, seed=DEFAULT_RANDOM_STATE)
            lo5 = _occurrence_bootstrap_lower(training, projection, replicates=5000, seed=DEFAULT_RANDOM_STATE + 5000)
            w1 = (point - lo1) if lo1 is not None else None
            w5 = (point - lo5) if lo5 is not None else None
            delta = (w5 - w1) if (w1 is not None and w5 is not None) else None
            rows.append({
                **base,
                "within_envelope_fraction_terrestrial": point,
                "ci_lower_1000": lo1, "ci_upper_1000": (point if lo1 is not None else None),
                "ci_lower_5000": lo5, "ci_upper_5000": (point if lo5 is not None else None),
                "downward_width_1000": w1, "downward_width_5000": w5,
                "width_delta_5000_minus_1000": delta,
                "escalate_to_5000": (delta is not None and abs(delta) > 0.02),
                "status": "computed",
            })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layer",
        choices=("2a", "2b", "both"),
        default="both",
        help="Run only the incoming screen, only the outgoing screen, or both.",
    )
    args = parser.parse_args()

    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_OUT_DIR.mkdir(parents=True, exist_ok=True)

    active_crops = _load_active_crops()
    host_gate = _load_host_gate(active_crops)
    occurrences = _build_occurrence_frame()
    manifest = _host_gate_with_counts(host_gate, occurrences)
    manifest.to_csv(HOST_GATED_MANIFEST_PATH, index=False)

    reference_crop_uri = _spam_uri("harvested_area", str(active_crops.iloc[0]["spam_crop_code"]))
    country_mask, country_meta, africa_mask = _load_country_mask(reference_crop_uri)
    crop_country = _build_crop_country_production(active_crops, country_mask, country_meta)
    crop_country.to_parquet(CROP_COUNTRY_PRODUCTION_PATH, index=False)

    layer2a = pd.DataFrame()
    layer2a_species = pd.DataFrame()
    native = pd.DataFrame()
    if args.layer in {"2a", "both"}:
        projections = _build_africa_crop_projections(active_crops, africa_mask)
        layer2a, layer2a_species, native = _run_layer2a(manifest, occurrences, projections)
        layer2a.to_csv(LAYER2A_PATH, index=False)
        layer2a_species.to_csv(LAYER2A_SPECIES_SUMMARY_PATH, index=False)
        native.to_csv(LAYER2A_NATIVE_SENSITIVITY_PATH, index=False)
        # supplementary CI-robustness: species-level Sub-Saharan terrestrial
        # fraction for the 8 subsample species (incl. the 2 host-empty). Crop-agnostic.
        host_gated_species = set(manifest.loc[manifest["direction"] == "Layer2A_incoming", "species"])
        terr_proj, terr_pool = _build_subsaharan_terrestrial_projection(africa_mask, reference_crop_uri)
        d042 = _run_d042_sensitivity(occurrences, terr_proj, terr_pool, host_gated_species)
        d042.to_csv(LAYER2A_D042_SENSITIVITY_PATH, index=False)
        print(f"Wrote {LAYER2A_D042_SENSITIVITY_PATH}")

    layer2b = pd.DataFrame()
    if args.layer in {"2b", "both"}:
        layer2b = _run_layer2b(manifest, occurrences, crop_country, country_mask)
        layer2b.to_csv(LAYER2B_PATH, index=False)

    _write_report(
        manifest=manifest,
        layer2a=layer2a,
        layer2a_species=layer2a_species,
        native=native,
        crop_country=crop_country,
        layer2b=layer2b,
    )
    if not layer2a.empty:
        print(f"Wrote {LAYER2A_PATH}")
    if not layer2b.empty:
        print(f"Wrote {LAYER2B_PATH}")
    print(f"Wrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
