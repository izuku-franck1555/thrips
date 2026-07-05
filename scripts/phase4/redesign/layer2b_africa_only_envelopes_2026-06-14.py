"""Outgoing-direction Africa-only 2.5-arc-min thinned-occurrence envelope
materialisation — the BLOCKING prerequisite. Analogue of the
envelope generation; method = stage01 thinning (seed 42, 0.0416667 deg; proven 7/7).

Outgoing set: PRIMARY {S. aurantii, C. brunneus, M. sjostedti} + SENSITIVITY {F. schultzei}.

Steps (STOP at counts — NO MESS, NO crop-geography here; red line: record the exact
Africa-only thinned count per species BEFORE any within-envelope fraction):
  1. Global production 2.5' thinned envelope per species (canonical on disk for the 3 SDM
     species; GENERATE for F. schultzei via thin_occurrences).
  2. Africa-only subset = the global thinned envelope filtered to African cells
     (continent=='Africa' countryCode; the outgoing reference geometry). Thin-then-filter
     == filter-then-thin for the count/cells, since thinning keeps 1 record per 2.5' cell.
  3. Materialise the Africa-only envelope + report n_global, n_africa_only, n_ssa_only, floor n>=30.

NO FABRICATION; counts are computed/disk-verified. Not committed.
Run: .venv/bin/python3 -m scripts.phase4.redesign.layer2b_africa_only_envelopes_2026-06-14
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import geopandas as gpd
import pandas as pd

from scripts.phase4 import config as c
from scripts.phase4.lib.thinning import thin_occurrences

PRIMARY = ["Scirtothrips aurantii", "Ceratothripoides brunneus", "Megalurothrips sjostedti"]
SENSITIVITY = ["Frankliniella schultzei"]
OUTGOING = PRIMARY + SENSITIVITY
FLOOR = c.STANDARD_SDM_MIN_RECORDS  # 30 (n>=30, required)
GLOBAL_REDESIGN = c.PHASE4_PROCESSED_DIR / "redesign" / "thinned_occurrences"
AFRICA_ONLY = c.PHASE4_PROCESSED_DIR / "redesign" / "thinned_occurrences_africa_only"
COUNTS_CSV = c.PHASE4_PROCESSED_DIR / "redesign" / "layer2" / "layer2b_africa_only_counts_2026-06-14.csv"
N_AFRICA_ISO2 = frozenset({"DZ", "EG", "LY", "MA", "TN", "EH"})


def slugify(sp: str) -> str:
    return sp.lower().replace(" ", "_")


def african_iso2() -> tuple[set[str], set[str]]:
    countries = gpd.read_file(c.COUNTRIES_PATH)
    all_africa = set(countries.loc[countries["CONTINENT"] == "Africa", "ISO_A2"].dropna().astype(str))
    all_africa.update({"RE", "YT", "SH"})  # Sub-Saharan island territories (as in the 2A engine)
    ssa = all_africa - set(N_AFRICA_ISO2)
    return all_africa, ssa


def global_envelope(sp: str) -> tuple[pd.DataFrame, str]:
    slug = slugify(sp)
    canon = c.THINNED_DIR / slug / c.THINNED_OCCURRENCES_FILENAME
    if canon.exists():
        return pd.read_parquet(canon), "canonical(existing)"
    redes = GLOBAL_REDESIGN / slug / c.THINNED_OCCURRENCES_FILENAME
    if redes.exists():
        return pd.read_parquet(redes), "redesign(existing)"
    cleaned = pd.read_parquet(c.THRIPS_CLEANED_PATH)
    sub = cleaned[cleaned["species"] == sp].copy()
    thinned = (
        thin_occurrences(sub, seed=c.THINNING_RANDOM_SEED)
        .sort_values(by=["decimalLongitude", "decimalLatitude", "year"], na_position="last")
        .reset_index(drop=True)
    )
    redes.parent.mkdir(parents=True, exist_ok=True)
    thinned.to_parquet(redes, index=False)
    print(f"  GENERATED global production envelope: {sp} n_thinned={len(thinned)} -> {redes.relative_to(_REPO)}")
    return thinned, "GENERATED(2026-06-14)"


def main() -> int:
    all_africa, ssa = african_iso2()
    print(f"African ISO2: all-Africa={len(all_africa)}, Sub-Saharan={len(ssa)}\n")
    rows = []
    for sp in OUTGOING:
        slug = slugify(sp)
        env, src = global_envelope(sp)
        cc = env["countryCode"].fillna("").astype(str)
        n_global = int(len(env))
        n_na_cc = int((cc == "").sum())
        afr = env[cc.isin(all_africa)].reset_index(drop=True)
        ssa_env = env[cc.isin(ssa)]
        n_afr, n_ssa = int(len(afr)), int(len(ssa_env))
        non_afr = sorted(set(cc[(~cc.isin(all_africa)) & (cc != "")]))
        out = AFRICA_ONLY / slug / c.THINNED_OCCURRENCES_FILENAME
        out.parent.mkdir(parents=True, exist_ok=True)
        afr.to_parquet(out, index=False)
        tier = "PRIMARY" if sp in PRIMARY else "SENSITIVITY"
        rows.append(dict(
            species=sp, slug=slug, set=tier, global_source=src,
            n_global=n_global, n_africa_only=n_afr, n_ssa_only=n_ssa,
            n_global_na_countrycode=n_na_cc,
            clears_floor_n30=(n_afr >= FLOOR),
            non_african_countries=",".join(non_afr),
            africa_only_path=str(out.relative_to(_REPO)),
        ))
        print(f"  {sp:26s} [{tier:11s}] global={n_global:3d} ({src}) | Africa-only={n_afr:3d} | SSA-only={n_ssa:3d} | n>=30? {n_afr>=FLOOR} | non-African: {non_afr}")
    df = pd.DataFrame(rows)
    COUNTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(COUNTS_CSV, index=False)
    print(f"\nWrote counts CSV: {COUNTS_CSV.relative_to(_REPO)}")
    clears = df[df["clears_floor_n30"]]["species"].tolist()
    print(f"CLEARS Africa-only n>=30: {clears if clears else 'NONE'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
