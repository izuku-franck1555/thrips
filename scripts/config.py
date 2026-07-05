"""
Project-wide configuration: paths, credentials, and constants.

Usage:
    from scripts.config import PROJECT_DIR, RAW_DIR, GBIF_USER
"""

import os
import logging

logger = logging.getLogger(__name__)

# ── Project directory layout ────────────────────────────────────────────────
PROJECT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir)
)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
ANCILLARY_DIR = os.path.join(DATA_DIR, "ancillary")
FIGURES_DIR = os.path.join(PROJECT_DIR, "outputs", "figures")
TABLES_DIR = os.path.join(PROJECT_DIR, "outputs", "tables")

# Create directories if they don't exist
for d in [RAW_DIR, PROCESSED_DIR, ANCILLARY_DIR, FIGURES_DIR, TABLES_DIR]:
    os.makedirs(d, exist_ok=True)

# ── GBIF credentials (from environment variables) ──────────────────────────
GBIF_USER = os.environ.get("GBIF_USER")
GBIF_PWD = os.environ.get("GBIF_PWD")
GBIF_EMAIL = os.environ.get("GBIF_EMAIL")

# ── Scientific constants ────────────────────────────────────────────────────
THYSANOPTERA_TAXON_KEY = 1228  # NOT 789 (which is Odonata)
THIN_RESOLUTION = 0.1        # degrees (~11.1 km at equator)
MIN_YEAR = 1950
MAX_COORD_UNCERTAINTY = 10_000  # metres
MIN_RECORDS_SDM = 30          # minimum thinned records for SDM eligibility
MIN_RECORDS_OUTLIER = 10      # minimum records to run outlier test on a species

# ── GBIF HQ coordinates (Copenhagen) ───────────────────────────────────────
GBIF_HQ_LAT = 55.676
GBIF_HQ_LON = 12.571

# ── Suborder mapping ───────────────────────────────────────────────────────
TUBULIFERA_FAMILIES = {"Phlaeothripidae"}

# ── Columns to keep from the GBIF Simple CSV download ──────────────────────
GBIF_COLUMNS = [
    "gbifID", "datasetKey", "occurrenceID",
    "kingdom", "phylum", "class", "order", "family", "genus", "species",
    "infraspecificEpithet", "taxonRank", "scientificName",
    "verbatimScientificName", "verbatimScientificNameAuthorship",
    "countryCode", "locality", "stateProvince",
    "decimalLatitude", "decimalLongitude",
    "coordinateUncertaintyInMeters", "coordinatePrecision",
    "day", "month", "year", "eventDate",
    "basisOfRecord", "institutionCode", "collectionCode",
    "catalogNumber", "recordedBy", "identifiedBy",
    "taxonKey", "speciesKey", "genusKey", "familyKey",
    "issue", "hasCoordinate", "hasGeospatialIssues",
    "establishmentMeans", "occurrenceStatus",
]
