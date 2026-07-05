"""
Taxonomic harmonization against the GBIF backbone taxonomy.

Usage:
    from scripts.taxonomy_harmonizer import resolve_species_names, build_taxonomy_lookup

    lookup = build_taxonomy_lookup(df)
"""

import logging
import time

import pandas as pd
from pygbif import species as sp

from scripts.config import TUBULIFERA_FAMILIES

logger = logging.getLogger(__name__)


def resolve_species_names(
    names,
    batch_size: int = 50,
    pause: float = 0.5,
) -> pd.DataFrame:
    """Resolve species names against the GBIF backbone taxonomy.

    Parameters
    ----------
    names : iterable of str
        Unique species name strings.
    batch_size : int
        Names processed between rate-limit pauses.
    pause : float
        Seconds to sleep between batches.

    Returns
    -------
    pd.DataFrame
        One row per input name with accepted taxonomy and match metadata.
    """
    names = list(names)
    results: list[dict] = []

    for i, name in enumerate(names):
        if pd.isna(name) or str(name).strip() == "":
            continue

        try:
            match = sp.name_backbone(
                name=name, rank="species", kingdom="Animalia"
            )
            results.append(
                {
                    "gbif_species": name,
                    "accepted_species": match.get("species", name),
                    "accepted_genus": match.get("genus", ""),
                    "accepted_family": match.get("family", ""),
                    "accepted_order": match.get("order", ""),
                    "taxonomic_status": match.get("status", "UNKNOWN"),
                    "match_type": match.get("matchType", "NONE"),
                    "confidence": match.get("confidence", 0),
                    "usageKey": match.get("usageKey", None),
                }
            )
        except Exception:
            logger.warning("Resolution failed for '%s'", name)
            results.append(
                {
                    "gbif_species": name,
                    "accepted_species": name,
                    "taxonomic_status": "RESOLUTION_FAILED",
                    "match_type": "NONE",
                }
            )

        # Rate limiting: pause after every batch_size names
        if (i + 1) % batch_size == 0:
            logger.info(
                "Resolved %d / %d names…", min(i + 1, len(names)), len(names)
            )
            time.sleep(pause)

    logger.info("Taxonomy resolution complete — %d names processed", len(results))
    return pd.DataFrame(results)


def assign_suborder(family: str) -> str:
    """Return the suborder for a thrips family.

    Phlaeothripidae → Tubulifera; everything else → Terebrantia.
    """
    if pd.isna(family):
        return "Unknown"
    return "Tubulifera" if family in TUBULIFERA_FAMILIES else "Terebrantia"


def build_taxonomy_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Build a harmonized taxonomy lookup table from raw occurrence data.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``species`` column with raw GBIF species names.

    Returns
    -------
    pd.DataFrame
        Lookup table with accepted names, suborder, and match metadata.
    """
    unique_names = df["species"].dropna().unique()
    logger.info("Resolving %d unique species names", len(unique_names))

    lookup = resolve_species_names(unique_names)
    lookup["suborder"] = lookup["accepted_family"].apply(assign_suborder)

    logger.info(
        "Taxonomy lookup ready — %d accepted, %d synonyms, %d failed",
        (lookup["taxonomic_status"] == "ACCEPTED").sum(),
        (lookup["taxonomic_status"] == "SYNONYM").sum(),
        (lookup["taxonomic_status"] == "RESOLUTION_FAILED").sum(),
    )
    return lookup
