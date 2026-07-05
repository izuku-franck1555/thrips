"""Locked configuration for the Phase 4 pipeline."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
ANCILLARY_DIR = DATA_DIR / "ancillary"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

PHASE4_PROCESSED_DIR = PROCESSED_DIR / "phase4"
PHASE4_OUTPUT_DIR = OUTPUTS_DIR / "phase4"
PHASE4_RUNTIME_DIR = PHASE4_PROCESSED_DIR / "runtime"
PHASE4_MPLCONFIG_DIR = PHASE4_RUNTIME_DIR / "mplconfig"
R_LOCAL_LIBRARY_DIR = PHASE4_RUNTIME_DIR / "Rlib"
ESM_VALIDATION_RUNTIME_DIR = PHASE4_RUNTIME_DIR / "esm_validation"

THRIPS_CLEANED_PATH = PROCESSED_DIR / "thrips_cleaned.parquet"
SPECIES_REFERENCE_PATH = PROCESSED_DIR / "species_reference.csv"
COUNTRIES_PATH = ANCILLARY_DIR / "ne_50m_admin_0_countries.zip"
GLOBAL_MANIFEST_PATH = PHASE4_PROCESSED_DIR / "ensemble_manifest.json"
PREDICTOR_DOWNLOAD_MANIFEST_PATH = PHASE4_PROCESSED_DIR / "predictor_download_manifest.json"

PREDICTOR_DIR = PHASE4_PROCESSED_DIR / "predictors"
THINNED_DIR = PHASE4_PROCESSED_DIR / "thinned_occurrences"
ACCESSIBLE_AREA_DIR = PHASE4_PROCESSED_DIR / "accessible_area"
VARIABLES_DIR = PHASE4_PROCESSED_DIR / "variables"
BACKGROUND_DIR = PHASE4_PROCESSED_DIR / "background"
MODELS_DIR = PHASE4_PROCESSED_DIR / "models"
RASTERS_DIR = PHASE4_PROCESSED_DIR / "rasters"
MESS_DIR = PHASE4_PROCESSED_DIR / "mess"
SCREENING_DIR = PHASE4_PROCESSED_DIR / "screening"
VALIDATION_DIR = PHASE4_PROCESSED_DIR / "validation"
CACHE_DIR = PHASE4_PROCESSED_DIR / ".cache"
REFERENCE_CASE_DIR = VALIDATION_DIR / "schoeners_d_reference_cases"
AFRICA_TERRESTRIAL_BIOCLIM_PATH = SCREENING_DIR / "africa_terrestrial_bioclim.parquet"
AFRICA_CROPLAND_BIOCLIM_PATH = SCREENING_DIR / "africa_cropland_bioclim.parquet"
TRACK1_SCOPE_AUDIT_PATH = SCREENING_DIR / "track1_candidate_scope_audit.csv"
TRACK1_WATCHLIST_PATH = SCREENING_DIR / "mess_screening_track1_watchlist.csv"
TRACK1_WATCHLIST_CROPLAND_PATH = SCREENING_DIR / "mess_screening_track1_watchlist_cropland.csv"
TRACK1_EXDET_TYPE1_PATH = SCREENING_DIR / "exdet_type1_track1_watchlist.csv"
TRACK1_EXDET_TYPE2_PATH = SCREENING_DIR / "exdet_type2_track1_watchlist.csv"
TRACK1_NATIVE_REALIZED_SENSITIVITY_PATH = SCREENING_DIR / "mess_screening_track1_native_vs_realized.csv"
FOCC_TRACK1_MESS_INTEGRATION_PATH = VALIDATION_DIR / "f_occidentalis_track1_mess_integration.json"

FIGURES_DIR = PHASE4_OUTPUT_DIR / "figures"
TABLES_DIR = PHASE4_OUTPUT_DIR / "tables"
REPORTS_DIR = PHASE4_OUTPUT_DIR / "reports"
PER_SPECIES_REPORTS_DIR = REPORTS_DIR / "per_species_summary"
LOGS_DIR = PHASE4_OUTPUT_DIR / "logs"

PHASE4_DIRS = (
    PHASE4_PROCESSED_DIR,
    PHASE4_RUNTIME_DIR,
    PHASE4_MPLCONFIG_DIR,
    R_LOCAL_LIBRARY_DIR,
    ESM_VALIDATION_RUNTIME_DIR,
    PREDICTOR_DIR,
    THINNED_DIR,
    ACCESSIBLE_AREA_DIR,
    VARIABLES_DIR,
    BACKGROUND_DIR,
    MODELS_DIR,
    RASTERS_DIR,
    MESS_DIR,
    SCREENING_DIR,
    VALIDATION_DIR,
    CACHE_DIR,
    PHASE4_OUTPUT_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    REPORTS_DIR,
    PER_SPECIES_REPORTS_DIR,
    LOGS_DIR,
)

for env_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(env_name, "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(PHASE4_MPLCONFIG_DIR))

THINNING_RESOLUTION_DEGREES = 2.5 / 60.0
THINNING_RANDOM_SEED = 42
THINNED_OCCURRENCES_FILENAME = "occurrences.parquet"
THINNING_SUMMARY_PATH = THINNED_DIR / "thinning_summary.csv"
THINNING_DISCREPANCY_REPORT_PATH = THINNED_DIR / "thinning_discrepancy_report.json"
ACCESSIBLE_AREA_FILENAME = "accessible_area.gpkg"
ACCESSIBLE_AREA_CALIBRATION_FILENAME = "calibration_occurrences.parquet"
ACCESSIBLE_AREA_SUMMARY_PATH = ACCESSIBLE_AREA_DIR / "accessible_area_summary.csv"
ACCESSIBLE_AREA_DECISION_PATH = REPORTS_DIR / "accessible_area_calibration_decisions.md"
ACCESSIBLE_AREA_BUFFER_KM = 500
STANDARD_SDM_MIN_RECORDS = 30
ESM_MIN_RECORDS = 10
BACKGROUND_POINTS = 10_000
BACKGROUND_FILENAME = "target_group_background.parquet"
BACKGROUND_SUMMARY_PATH = BACKGROUND_DIR / "background_summary.csv"
BACKGROUND_DECISION_PATH = REPORTS_DIR / "background_sampling_decisions.md"
BACKGROUND_TARGET_FAMILY = "Thripidae"
BACKGROUND_EXCLUDE_TARGET_SPECIES = True
BACKGROUND_EXCLUDE_TARGET_PRESENCE_COORDINATES = True
MODEL_METRICS_FILENAME = "metrics.json"
MODEL_TUNING_LOG_FILENAME = "tuning_log.json"
MODEL_HOLDOUT_PREDICTIONS_FILENAME = "holdout_predictions.parquet"
ESM_MODEL_FILENAME = "esm_models.pkl"
ESM_PREDICTIONS_FILENAME = "esm_predictions.parquet"
ENSEMBLE_FILENAME = "ensemble.json"
STANDARD_SDM_PILOT_REPORT_PATH = REPORTS_DIR / "stage06_pilot_report.md"
STANDARD_SDM_BLOCKER_REPORT_PATH = REPORTS_DIR / "stage06_blocker.md"
ESM_VALIDATION_REPORT_PATH = REPORTS_DIR / "stage07_esm_validation.md"
ESM_VALIDATION_JSON_PATH = REPORTS_DIR / "stage07_esm_validation.json"
ESM_BLOCKER_REPORT_PATH = REPORTS_DIR / "stage07_blocker.md"
STAGE08_ESM_REPORT_PATH = REPORTS_DIR / "stage08_esm_evaluation.md"
STAGE09_ESM_REPORT_PATH = REPORTS_DIR / "stage09_esm_ensemble.md"
STAGE10_ESM_REPORT_PATH = REPORTS_DIR / "stage10_esm_current_projection.md"
STAGE11_ESM_REPORT_PATH = REPORTS_DIR / "stage11_esm_future_projection.md"
STAGE05_TRACK1_REPORT_PATH = REPORTS_DIR / "stage05_track1_screening.md"
ESM_VALIDATION_PRESENCE_CSV_PATH = ESM_VALIDATION_RUNTIME_DIR / "focc_presence.csv"
ESM_VALIDATION_BACKGROUND_CSV_PATH = ESM_VALIDATION_RUNTIME_DIR / "focc_background.csv"
ESM_VALIDATION_ECOSPAT_JSON_PATH = VALIDATION_DIR / "stage07_ecospat_reference.json"
ESM_VALIDATION_ECOSPAT_TIF_PATH = VALIDATION_DIR / "stage07_ecospat_reference.tif"
ESM_VALIDATION_PYTHON_TIF_PATH = VALIDATION_DIR / "stage07_python_reference.tif"
CURRENT_RASTER_FILENAME = "current.tif"
CURRENT_BINARY_RASTER_FILENAME = "current_binary.tif"
BINARY_CURRENT_RASTER_FILENAME = "binary_current.tif"
SCREENING_BACKGROUND_PIXELS = 50_000
STANDARD_CV_SPLITS = 5
DEFAULT_RANDOM_STATE = 42
STANDARD_HOLDOUT_FRACTION = 0.2
MAXENT_BETA_GRID = (0.5, 1.0, 2.0, 5.0)
XGBOOST_EARLY_STOPPING_ROUNDS = 50
STANDARD_SDM_PILOT_SPECIES = ("Scirtothrips aurantii", "Thrips parvispinus")
ESM_VALIDATION_SUBSAMPLE_SIZE = 15
ESM_WEIGHTING_SCORE = "SomersD"
ESM_GAM_N_SPLINES = 5
ESM_GAM_LAM = 0.6
ESM_MIN_LOOCV_AUC = 0.7
ESM_ECOSPAT_AUC_TOLERANCE = 0.02
ESM_ECOSPAT_RASTER_CORRELATION_MIN = 0.95
BIOCLIM_LOWER_QUANTILE = 0.05
BIOCLIM_UPPER_QUANTILE = 0.95
# Archived Schoener reference helpers remain for the standalone library tests.
SCHOENERS_D_REFERENCE_TOLERANCE = 0.05
SCHOENERS_D_GRID_SIZE = 100
SCHOENERS_D_NULL_RANDOMIZATIONS = 100
TRACK1_MESS_BOOTSTRAP_REPLICATES = 1_000
TRACK1_ANALOG_THRESHOLD = 0.0
TRACK1_TRAINING_ENV_MAX_PIXELS = 100_000
TRACK1_SMOKE_TEST_MAX_PIXELS = 25_000
TRACK1_FROZEN_WATCHLIST_COUNT = 62
TRACK1_NATIVE_SENSITIVITY_SPECIES = (
    "Frankliniella intonsa",
    "Thrips imaginis",
    "Thrips hawaiiensis",
    "Thrips palmi",
    "Thrips parvispinus",
    "Thrips nigropilosus",
)
FOCC_TRACK1_EPPO_AFRICA_COUNTRIES = (
    "DZ",
    "BF",
    "EG",
    "SZ",
    "KE",
    "MA",
    "RE",
    "ZA",
    "TN",
    "UG",
    "ZW",
)

WORLDCLIM_BASE_URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base"
WORLDCLIM_CMIP6_BASE_URL = "https://geodata.ucdavis.edu/cmip6/2.5m"
WORLDCLIM_CURRENT_ARCHIVE_URL = (
    f"{WORLDCLIM_BASE_URL}/wc2.1_2.5m_bio.zip"
)
WORLDCLIM_CURRENT_ARCHIVE_PATH = PREDICTOR_DIR / "wc2.1_2.5m_bio.zip"
WORLDCLIM_CURRENT_EXTRACTED_DIR = PREDICTOR_DIR / "current_bio"
WORLDCLIM_CURRENT_TIF_PATH = WORLDCLIM_CURRENT_EXTRACTED_DIR / "wc2.1_2.5m_bio_1.tif"

SCHOENERS_D_REFERENCE_CASES = {
    "broennimann_2012_centaurea_stoebe": {
        "paper": "Broennimann et al. 2012",
        "location": "Global Ecology and Biogeography case study",
        "species": "Centaurea stoebe",
        "published_d": 0.25,
        "verification_date": "2026-04-14",
        "input_path": str(REFERENCE_CASE_DIR / "broennimann_2012_centaurea_stoebe.npz"),
    },
    "petitpierre_2012_alliaria_petiolata": {
        "paper": "Petitpierre et al. 2012",
        "location": "SOM Table S5",
        "species": "Alliaria petiolata",
        "published_d": 0.404,
        "verification_date": "2026-04-14",
        "input_path": str(REFERENCE_CASE_DIR / "petitpierre_2012_alliaria_petiolata.npz"),
    },
}

PHASE3_PRELIM_THINNED_COUNTS = {
    "Thrips palmi": 81,
    "Frankliniella intonsa": 470,
    "Thrips parvispinus": 59,
    "Scirtothrips aurantii": 32,
    "Ceratothripoides brunneus": 10,
    "Megalurothrips sjostedti": 15,
    "Frankliniella occidentalis": 445,
}

ACCESSIBLE_AREA_CALIBRATION_RULES = {
    "Thrips palmi": {
        "country_codes": ("BD", "IN", "JP", "MY", "PK", "TW"),
        "citation": (
            "species_reference.csv native_range plus expert review on 2026-04-14: "
            "EPPO-established Asian equilibrium range includes Japan and Taiwan."
        ),
        "rationale": (
            "Calibrate on Asian native or long-established equilibrium populations. "
            "Exclude Australia, Canada, Dominican Republic, and United States as geographically "
            "disconnected invasions."
        ),
    },
    "Frankliniella intonsa": {
        "country_codes": ("AT", "BE", "CN", "CZ", "DE", "DK", "EE", "FI", "JP", "KR", "NO", "PL", "SE", "TW"),
        "citation": (
            "species_reference.csv native_range 'Eurasia (Palearctic)' plus external expert review "
            "on 2026-04-14 approving Palearctic country filter."
        ),
        "rationale": (
            "Use the Palearctic occurrence subset for calibration. Exclude Canada, New Zealand, "
            "Reunion, and United States as extra-Palearctic occurrences."
        ),
    },
    "Thrips parvispinus": {
        "country_codes": ("IN",),
        "citation": (
            "species_reference.csv lists native range as Southeast Asia (Thailand), but Thailand "
            "GBIF audit on 2026-04-14 found 14 records and 0 coordinate-bearing records. India is "
            "therefore the best-available georeferenced Asian proxy in the frozen Phase 1 dataset."
        ),
        "rationale": (
            "Use India as the calibration proxy because the documented Thailand native range is not "
            "represented by georeferenced records in the frozen dataset. This proxy choice must be "
            "documented in Methods, ODMAP, and Discussion limitations."
        ),
        "audit_report": "outputs/phase4/reports/t_parvispinus_thailand_gbif_audit.md",
    },
    "Scirtothrips aurantii": {
        "country_codes": ("NA", "RE", "SZ", "ZA"),
        "citation": (
            "species_reference.csv native_range 'Sub-Saharan Africa' plus expert review on 2026-04-14 "
            "confirming Reunion as part of the native Afrotropical calibration set for this species."
        ),
        "rationale": (
            "Use Afrotropical native occurrences only. Exclude Australia as the known invaded range."
        ),
    },
    "Ceratothripoides brunneus": {
        "country_codes": ("KE", "TZ"),
        "citation": (
            "species_reference.csv native_range 'Sub-Saharan Africa' and frozen occurrence set."
        ),
        "rationale": "Use the full available African native occurrence set.",
    },
    "Megalurothrips sjostedti": {
        "country_codes": ("BJ", "KE"),
        "citation": (
            "species_reference.csv native_range 'Sub-Saharan Africa' and frozen occurrence set."
        ),
        "rationale": "Use the full available African native occurrence set.",
    },
    "Frankliniella occidentalis": {
        "country_codes": ("MX", "US"),
        "citation": (
            "species_reference.csv native_range 'Western North America' plus expert review on 2026-04-14 "
            "excluding Canada as a predominantly invasive or greenhouse occurrence set."
        ),
        "rationale": (
            "Use Mexico and United States as the best available country-level proxy for the western "
            "North American native range. Exclude Canada to avoid pulling M into greenhouse-dominated "
            "or invasive environments."
        ),
    },
    "Scirtothrips dorsalis": {
        "country_codes": ("BD", "BT", "IN", "LK", "MV", "NP", "PK"),
        "citation": (
            "Native range SOURCED 2026-06-11 (processing, a supplementary figure): "
            "CABI Compendium Hoddle 2022 (doi:10.1079/cabicompendium.49065) 'native to South and "
            "East Asia ... more specifically ... the Indian subcontinent'; EPPO GD datasheet SCITDO "
            "(2023, gd.eppo.int/taxon/SCITDO/datasheet) 'presumed to originate in Asia ... South Asia "
            "to the Indian subcontinent'; Dickey et al. 2015 PLOS ONE (doi:10.1371/journal.pone.0123747) "
            "invasive lineage = 'South Asia 1' cryptic species, 'East Asia 1' a SEPARATE cryptic species."
        ),
        "rationale": (
            "S. dorsalis sensu lato is a cryptic species complex with a GENUINELY CONTESTED origin "
            "(EPPO: 'exact area of origin is unclear'). Best-supported native core = South Asia / "
            "Indian subcontinent (modal across CABI + EPPO; the invasive 'South Asia 1' lineage per "
            "Dickey 2015). Country set = the Indian-subcontinent states. CONTESTED/FLAGGED FOR "
            "ADJUDICATION: a broad 'South + East Asia' reading would add East Asia (esp. Taiwan, the "
            "single largest record source) and Australasia; this delineation EXCLUDES them because "
            "CABI specifies 'more specifically the Indian subcontinent' and Dickey 2015 treats East "
            "Asia 1 as a distinct cryptic species from the invasive South Asia 1 core. With records: "
            "IN, PK, BD (LK/NP/BT/MV in-set but 0 cleaned records)."
        ),
    },
}

TRACK1_NATIVE_COUNTRY_RULES = {
    "Frankliniella intonsa": ACCESSIBLE_AREA_CALIBRATION_RULES["Frankliniella intonsa"][
        "country_codes"
    ],
    "Thrips imaginis": ("AU",),
    "Thrips palmi": ACCESSIBLE_AREA_CALIBRATION_RULES["Thrips palmi"]["country_codes"],
    "Thrips parvispinus": ACCESSIBLE_AREA_CALIBRATION_RULES["Thrips parvispinus"][
        "country_codes"
    ],
}

VARIABLE_SELECTION_SAMPLE_SIZE = 10_000
VARIABLE_SELECTION_CORR_THRESHOLD = 0.7
VARIABLE_SELECTION_VIF_THRESHOLD = 10.0
VARIABLE_SELECTION_SUMMARY_PATH = VARIABLES_DIR / "variable_selection_summary.csv"
VARIABLE_SELECTION_BACKGROUND_FILENAME = "background_bioclim.parquet"
VARIABLE_SELECTION_BLOCKER_REPORT_PATH = REPORTS_DIR / "variable_selection_blocker.md"
VARIABLE_SELECTION_LOCKED_RETAINED_VARIABLES = {
    "Thrips palmi": ("bio3", "bio15", "bio18", "bio19"),
    "Frankliniella intonsa": ("bio8", "bio9", "bio15", "bio18", "bio19"),
    "Thrips parvispinus": ("bio3", "bio13", "bio14", "bio18", "bio19"),
    "Scirtothrips aurantii": ("bio3", "bio13", "bio19"),
    "Ceratothripoides brunneus": ("bio4", "bio13", "bio19"),
    "Megalurothrips sjostedti": ("bio2", "bio14", "bio19"),
    "Frankliniella occidentalis": ("bio7", "bio8", "bio15", "bio16"),
}

WORLDCLIM_BIO_VARIABLES = tuple(f"bio{i}" for i in range(1, 20))
FUTURE_GCMS = (
    "ACCESS-CM2",
    "IPSL-CM6A-LR",
    "MIROC6",
    "MRI-ESM2-0",
    "UKESM1-0-LL",
)
SCENARIOS = {
    "current": {"period": "current", "gcms": ("current",)},
    "ssp245_2050": {"period": "2041-2060", "gcms": FUTURE_GCMS},
    "ssp245_2070": {"period": "2061-2080", "gcms": FUTURE_GCMS},
    "ssp585_2050": {"period": "2041-2060", "gcms": FUTURE_GCMS},
    "ssp585_2070": {"period": "2061-2080", "gcms": FUTURE_GCMS},
}

SPECIES_METADATA = {
    "Thrips palmi": {
        "slug": "thrips_palmi",
        "direction": "to_africa",
        "sdm_tier": "standard",
        "role": "focal",
        "outside_africa_reporting_tier": "not_applicable",
    },
    "Frankliniella intonsa": {
        "slug": "frankliniella_intonsa",
        "direction": "to_africa",
        "sdm_tier": "standard",
        "role": "focal",
        "outside_africa_reporting_tier": "not_applicable",
    },
    "Thrips parvispinus": {
        "slug": "thrips_parvispinus",
        "direction": "to_africa",
        "sdm_tier": "standard",
        "role": "focal",
        "outside_africa_reporting_tier": "not_applicable",
    },
    "Scirtothrips aurantii": {
        "slug": "scirtothrips_aurantii",
        "direction": "from_africa",
        "sdm_tier": "standard",
        "role": "focal",
        "outside_africa_reporting_tier": "validated",
    },
    "Ceratothripoides brunneus": {
        "slug": "ceratothripoides_brunneus",
        "direction": "from_africa",
        "sdm_tier": "esm",
        "role": "focal",
        "outside_africa_reporting_tier": "exploratory_expert_mediated",
    },
    "Megalurothrips sjostedti": {
        "slug": "megalurothrips_sjostedti",
        "direction": "from_africa",
        "sdm_tier": "esm",
        "role": "focal",
        "outside_africa_reporting_tier": "exploratory_no_ranking",
    },
    "Frankliniella occidentalis": {
        "slug": "frankliniella_occidentalis",
        "direction": "validation",
        "sdm_tier": "standard",
        "role": "validation",
        "outside_africa_reporting_tier": "validated",
    },
}

FOCAL_SPECIES = tuple(
    species for species, meta in SPECIES_METADATA.items() if meta["role"] == "focal"
)
VALIDATION_SPECIES = tuple(
    species for species, meta in SPECIES_METADATA.items() if meta["role"] == "validation"
)
STANDARD_SDM_SPECIES = tuple(
    species for species, meta in SPECIES_METADATA.items() if meta["sdm_tier"] == "standard"
)
ESM_SPECIES = tuple(
    species for species, meta in SPECIES_METADATA.items() if meta["sdm_tier"] == "esm"
)

CLIM_SUITABILITY_SCHEMA = {
    "species": "string",
    "iso_a2": "string",
    "scenario": "string",
    "period": "string",
    "gcm": "string",
    "mean_suitability": "float64",
    "sd_across_algorithms": "float64",
    "n_pixels": "int64",
    "mess_fraction_outside_training": "float64",
    "outside_africa_reporting_tier": "string",
}


def worldclim_cmip6_url(gcm: str, ssp: str, period: str) -> str:
    """Return the official WorldClim CMIP6 bioclim URL for one scenario."""
    return (
        f"{WORLDCLIM_CMIP6_BASE_URL}/{gcm}/ssp{ssp}/"
        f"wc2.1_2.5m_bioc_{gcm}_ssp{ssp}_{period}.tif"
    )


def worldclim_cmip6_path(gcm: str, ssp: str, period: str) -> Path:
    """Return the locked local path for one CMIP6 bioclim stack."""
    return PREDICTOR_DIR / "future" / gcm / f"ssp{ssp}" / f"wc2.1_2.5m_bioc_{gcm}_ssp{ssp}_{period}.tif"


def ensure_phase4_directories() -> None:
    """Create the Phase 4 directory tree if it is missing."""
    for directory in PHASE4_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def species_slug(species_name: str) -> str:
    """Return the locked filesystem slug for a species."""
    return SPECIES_METADATA[species_name]["slug"]
