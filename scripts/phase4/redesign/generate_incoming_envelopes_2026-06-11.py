"""Generate production 2.5-arc-min thinned-occurrence envelopes for the the incoming screen
incoming MESS set (33 species), reusing the CANONICAL stage01 thinning primitive
WITHOUT touching the locked SDM ensemble dir.

Why this is a sibling driver (not a stage01.py edit)
-----------------------------------------------------
stage01.py's slug/eligibility/summary helpers all KeyError on SPECIES_METADATA for
the 47 non-SDM species, and its manifest write pollutes the locked SDM ensemble.
This driver reuses ONLY the proven primitive `scripts/phase4/lib/thinning.thin_occurrences`
(resolution = THINNING_RESOLUTION_DEGREES = 0.0416667 deg = 2.5 arc-min; seed = 42),
the exact function stage01 uses, and writes to a namespaced redesign dir. It never
writes to data/processed/phase4/thinned_occurrences/ (the locked 7), only reads it
for the overlap cross-check.

Incoming MESS set (33) = W-30 + Echinothrips americanus + Haplothrips tritici
                         + Heliothrips haemorrhoidalis.
  - W-30 = the 30 species with a non-null w30_rank in universe_54_2026-06-04.csv.
  - 3 of the 33 (T. palmi, F. intonsa, T. parvispinus) already exist in the locked
    canonical dir -> NOT rewritten; cross-checked record-for-record instead.
  - 30 are materialised here.

Validation gate (all must PASS)
-------------------------------
GATE 1 (7/7)  method integrity: re-derive the 7 locked species; counts must equal the
              on-disk stage01 production counts exactly (proves the primitive is unchanged).
GATE 2 (3/3)  overlap cross-check: for the 3 incoming species already on disk, the
              re-derived envelope must equal the canonical locked copy record-for-record
              (row count + full (lon,lat,year) content after identical sort).
GATE 3 (33/33) count-vs-floor: every written/cross-checked envelope's row count must equal
              production_n_2_5arcmin in floor_rederivation_2026-06-10.csv (the de-risked
              expected counts).

Run:  .venv/bin/python3 scripts/phase4/redesign/generate_incoming_envelopes_2026-06-11.py
Out:  data/processed/phase4/redesign/thinned_occurrences/<slug>/occurrences.parquet  (30 new)
      data/processed/phase4/redesign/thinned_occurrences/incoming_envelope_manifest_2026-06-11.csv (33 rows)
"""
from __future__ import annotations

import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

# Make repo root importable when invoked directly (script dir != repo root).
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd

from scripts.phase4 import config as c
from scripts.phase4.lib.thinning import thin_occurrences

FLOOR_CSV = _REPO_ROOT / "outputs/phase4/redesign/layer2/floor_rederivation_2026-06-10.csv"
UNIVERSE_CSV = _REPO_ROOT / "data/processed/phase4/redesign/universe_54_2026-06-04.csv"
OUT_DIR = c.PHASE4_PROCESSED_DIR / "redesign" / "thinned_occurrences"
MANIFEST_PATH = OUT_DIR / "incoming_envelope_manifest_2026-06-11.csv"

EXTRAS = ["Echinothrips americanus", "Haplothrips tritici", "Heliothrips haemorrhoidalis"]

# Locked-7 canonical production counts for the method-integrity gate (GATE 1).
KNOWN_PRODUCTION = {
    "Ceratothripoides brunneus": 14,
    "Frankliniella intonsa": 531,
    "Frankliniella occidentalis": 481,
    "Megalurothrips sjostedti": 15,
    "Scirtothrips aurantii": 34,
    "Thrips palmi": 85,
    "Thrips parvispinus": 64,
}

# Incoming-set species already materialised in the locked canonical dir (slug = stage01 slug).
ON_DISK_CANONICAL = {
    "Thrips palmi": "thrips_palmi",
    "Frankliniella intonsa": "frankliniella_intonsa",
    "Thrips parvispinus": "thrips_parvispinus",
}

SORT_COLS = ["decimalLongitude", "decimalLatitude", "year"]


def slug(species: str) -> str:
    """Lowercase, spaces->underscore (matches the stage01 slug convention)."""
    return species.lower().replace(" ", "_")


def sort_like_stage01(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(by=SORT_COLS, na_position="last").reset_index(drop=True)


def derive(cleaned: pd.DataFrame, species: str) -> pd.DataFrame:
    sub = cleaned[cleaned["species"] == species].copy()
    thinned = thin_occurrences(sub, seed=c.THINNING_RANDOM_SEED)
    return sort_like_stage01(thinned)


def main() -> int:
    cleaned = pd.read_parquet(c.THRIPS_CLEANED_PATH)
    in_sha = hashlib.sha256(Path(c.THRIPS_CLEANED_PATH).read_bytes()).hexdigest()
    ts = datetime.now(timezone.utc).isoformat()

    # ---- Roster: W-30 (w30_rank rule) + 3 named extras = 33, all unique ----
    uni = pd.read_csv(UNIVERSE_CSV)
    w30 = uni[uni["w30_rank"].notna()].sort_values("w30_rank")["species"].tolist()
    assert len(w30) == 30, f"expected 30 W-species, got {len(w30)}"
    roster = w30 + EXTRAS
    assert len(roster) == 33 and len(set(roster)) == 33, f"roster not 33-unique: {len(roster)}/{len(set(roster))}"
    missing = [s for s in roster if s not in set(cleaned["species"].unique())]
    assert not missing, f"roster species absent from cleaned parquet: {missing}"

    floor = pd.read_csv(FLOOR_CSV).set_index("species")["production_n_2_5arcmin"]

    # ---- GATE 1: method integrity (7/7) ----
    g1_pass = 0
    print("=== GATE 1: method integrity (locked-7 counts reproduce) ===")
    for sp, exp in KNOWN_PRODUCTION.items():
        n = len(derive(cleaned, sp))
        ok = n == exp
        g1_pass += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {sp:30s} re-derived={n:4d}  expected={exp}")
        assert ok, f"GATE1 FAIL {sp}: {n} != {exp}"
    print(f"GATE 1: {g1_pass}/7 PASS\n")

    # ---- Generate 30 + cross-check 3 + count-vs-floor 33 ----
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    g2_pass = 0
    g3_pass = 0
    written = 0
    print("=== Per-species generation / cross-check ===")
    for sp in roster:
        thinned = derive(cleaned, sp)
        n = len(thinned)
        n_before = int((cleaned["species"] == sp).sum())

        # GATE 3: count vs floor CSV
        exp_floor = int(floor[sp])
        ok3 = n == exp_floor
        g3_pass += ok3
        assert ok3, f"GATE3 FAIL {sp}: re-derived {n} != floor {exp_floor}"

        if sp in ON_DISK_CANONICAL:
            # GATE 2: record-level equality vs the locked canonical copy; DO NOT rewrite it.
            canon_path = c.THINNED_DIR / ON_DISK_CANONICAL[sp] / c.THINNED_OCCURRENCES_FILENAME
            canon = sort_like_stage01(pd.read_parquet(canon_path))
            same_n = len(canon) == n
            same_content = (
                thinned[SORT_COLS].reset_index(drop=True).equals(
                    canon[SORT_COLS].reset_index(drop=True)
                )
            )
            ok2 = bool(same_n and same_content)
            g2_pass += ok2
            print(f"  XCHK  {sp:30s} canon={len(canon):4d} rederived={n:4d} "
                  f"content_equal={same_content}  {'PASS' if ok2 else 'FAIL'}")
            assert ok2, f"GATE2 FAIL {sp}: canon_n={len(canon)} rederived_n={n} content_equal={same_content}"
            source = "canonical-locked"
            env_path = str(canon_path.relative_to(_REPO_ROOT))
        else:
            out = OUT_DIR / slug(sp) / c.THINNED_OCCURRENCES_FILENAME
            out.parent.mkdir(parents=True, exist_ok=True)
            thinned.to_parquet(out, index=False)
            written += 1
            print(f"  WRITE {sp:30s} n_before={n_before:5d} n_thinned={n:4d}  -> {out.relative_to(_REPO_ROOT)}")
            source = "redesign-generated"
            env_path = str(out.relative_to(_REPO_ROOT))

        rows.append(dict(
            species=sp,
            slug=slug(sp),
            source=source,
            envelope_path=env_path,
            n_before=n_before,
            n_thinned=n,
            floor_csv_n=exp_floor,
            seed=c.THINNING_RANDOM_SEED,
            resolution_degrees=c.THINNING_RESOLUTION_DEGREES,
            input_parquet_sha256=in_sha,
            run_timestamp_utc=ts,
        ))

    manifest = pd.DataFrame(rows).sort_values("species").reset_index(drop=True)
    manifest.to_csv(MANIFEST_PATH, index=False)

    print(f"\nGATE 2 (overlap cross-check): {g2_pass}/3 PASS")
    print(f"GATE 3 (count vs floor CSV): {g3_pass}/33 PASS")
    print("\n=== SUMMARY ===")
    print(f"roster: 33  |  newly written: {written}  |  canonical-reused: {len(ON_DISK_CANONICAL)}")
    print(f"GATES: G1={g1_pass}/7  G2={g2_pass}/3  G3={g3_pass}/33  "
          f"(ALL PASS = {g1_pass == 7 and g2_pass == 3 and g3_pass == 33})")
    print(f"manifest: {MANIFEST_PATH.relative_to(_REPO_ROOT)} ({len(manifest)} rows)")
    print(f"new envelopes dir: {OUT_DIR.relative_to(_REPO_ROOT)}")
    assert written == 30, f"expected 30 new envelopes, wrote {written}"
    assert g1_pass == 7 and g2_pass == 3 and g3_pass == 33, "NOT ALL GATES PASSED"
    print("ALL GATES PASS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
