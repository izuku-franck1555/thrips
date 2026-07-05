"""Re-derive the n_thinned >= 30 climate-gate floor for the 54-species locked universe
from the CANONICAL production 2.5-arc-minute thinning (stage01 method), not the stale
prelim 0.1-degree counts in data/processed/thinning_stats.csv.

Provenance
----------
- Canonical thinning method: scripts/phase4/lib/thinning.thin_occurrences
  (resolution = THINNING_RESOLUTION_DEGREES = 0.0416667 deg = 2.5 arc-min; seed = 42),
  the exact function stage01.py uses to write per-species production envelopes.
- Input occurrences: data/processed/thrips_cleaned.parquet (frozen Phase 1 cleaned set;
  config.THRIPS_CLEANED_PATH), filtered on the `species` column (stage01 convention).
- Universe: 54 unique `species` in data/processed/phase4/redesign/thrips_host_matrix.csv
 .
- Validation: reproduces the 7 on-disk stage01 production counts EXACTLY
  (C. brunneus 14, F. intonsa 531, F. occidentalis 481, M. sjostedti 15,
   S. aurantii 34, T. palmi 85, T. parvispinus 64) -> method is canonical.

Floor = n_thinned >= STANDARD_SDM_MIN_RECORDS (30).

Run:  .venv/bin/python3 scripts/phase4/redesign/floor_rederivation_2026-06-10.py
Out:  outputs/phase4/redesign/layer2/floor_rederivation_2026-06-10.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make repo root importable when invoked directly (script dir != repo root).
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd

from scripts.phase4 import config as c
from scripts.phase4.lib.thinning import thin_occurrences

FLOOR = c.STANDARD_SDM_MIN_RECORDS  # 30
OUT_CSV = "outputs/phase4/redesign/layer2/floor_rederivation_2026-06-10.csv"

# On-disk stage01 production counts (the 7 SDM-modeled species) for method validation.
KNOWN_PRODUCTION = {
    "Ceratothripoides brunneus": 14,
    "Frankliniella intonsa": 531,
    "Frankliniella occidentalis": 481,
    "Megalurothrips sjostedti": 15,
    "Scirtothrips aurantii": 34,
    "Thrips palmi": 85,
    "Thrips parvispinus": 64,
}


def lead_tier(code: str) -> int:
    s = str(code)
    return int(s[0]) if s and s[0].isdigit() else -1


def main() -> int:
    cleaned = pd.read_parquet(c.THRIPS_CLEANED_PATH)
    matrix = pd.read_csv("data/processed/phase4/redesign/thrips_host_matrix.csv")
    universe = sorted(matrix["species"].unique())
    assert len(universe) == 54, f"expected 54 universe species, got {len(universe)}"

    prelim = pd.read_csv("data/processed/thinning_stats.csv").set_index("accepted_species")["after"]
    ref = pd.read_csv("data/processed/species_reference.csv")
    rcol = next(x for x in ref.columns if "spec" in x.lower())
    tdcol = next(x for x in ref.columns if "direction" in x.lower() or "threat" in x.lower())
    td = ref.set_index(rcol)[tdcol]
    Rset = set(ref[rcol].unique())

    matrix["tnum"] = matrix["tier_code"].apply(lead_tier)
    hi_tier = matrix.groupby("species")["tnum"].max()

    # 1) Validate the canonical method against the 7 on-disk production counts.
    for sp, exp in KNOWN_PRODUCTION.items():
        n = len(thin_occurrences(cleaned[cleaned["species"] == sp], seed=c.THINNING_RANDOM_SEED))
        assert n == exp, f"VALIDATION FAIL {sp}: re-derived {n} != on-disk {exp}"
    print("VALIDATION OK: 7/7 stage01 production counts reproduced exactly.")

    # 2) Re-derive production n_thinned for all 54.
    rows = []
    for sp in universe:
        sub = cleaned[cleaned["species"] == sp]
        prod = len(thin_occurrences(sub, seed=c.THINNING_RANDOM_SEED)) if len(sub) else None
        pre = int(prelim[sp]) if sp in prelim.index else None
        status = "absent" if prod is None else ("ready" if prod >= FLOOR else "below")
        pre_status = "absent" if pre is None else ("ready" if pre >= FLOOR else "below")
        on_disk = sp in {
            "Ceratothripoides brunneus", "Frankliniella intonsa", "Frankliniella occidentalis",
            "Megalurothrips sjostedti", "Scirtothrips aurantii", "Thrips palmi", "Thrips parvispinus",
        }
        rows.append(dict(
            species=sp,
            prelim_n_0_1deg=pre,
            production_n_2_5arcmin=prod,
            floor_status_production=status,
            floor_status_prelim=pre_status,
            flips=(pre_status == "below" and status == "ready"),
            highest_tier=int(hi_tier.get(sp, -1)),
            threat_direction=td.get(sp, ""),
            in_reference_set=sp in Rset,
            production_envelope_on_disk=on_disk,
        ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    vc_p = df["floor_status_production"].value_counts().to_dict()
    vc_pre = df["floor_status_prelim"].value_counts().to_dict()
    print(f"PRODUCTION floor split: {vc_p}")
    print(f"PRELIM     floor split: {vc_pre}")
    print("FLIPS below->ready:")
    print(df[df.flips][["species", "prelim_n_0_1deg", "production_n_2_5arcmin"]].to_string(index=False))
    print(f"\nWrote {OUT_CSV} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
