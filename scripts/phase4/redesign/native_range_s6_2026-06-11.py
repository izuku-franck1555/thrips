"""Realised-range vs native-range envelope sensitivity
for the 4 pre-registered species, STANDALONE and DECOUPLED from the C1 /
incoming-IN filter (design verdict).

The 4 species (F. occidentalis, T. palmi, S. dorsalis, T. parvispinus) are
all now Sub-Saharan-Africa-established per the C1 FINAL roster (T. palmi +
T. parvispinus = C1-OUT; F. occidentalis + S. dorsalis = reference-only, not in
the 33 incoming set) — so the main 2A loop (incoming-IN only) skipped them and
layer2a_native_realized_sensitivity.csv came back empty. S6 is an
envelope-CONSTRUCTION robustness check, valid regardless of establishment, so it
runs here on all 4 independently.

Both the realised-range and native-range envelopes are projected onto the SAME
Sub-Saharan African terrestrial denominator as the main run (5' SPAM grid; N-Africa
{DZ,EG,LY,MA,TN,EH} excluded; Sudan + S. Sudan retained; 24,993-cell seed-42 sample
of the 291,982-cell pool). Within-envelope fraction = one-sided MESS>=0 (Elith 2010).
ΔMESS = realised_fraction - native_fraction.

NO FABRICATION: missing native-range metadata is surfaced (S. dorsalis), not dropped.
Run:  .venv/bin/python3 -m scripts.phase4.redesign.native_range_s6_2026-06-11
Out:  outputs/phase4/redesign/layer2/layer2a_native_range_s6_subsaharan_2026-06-11.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import pandas as pd

from scripts.phase4 import config as c
from scripts.phase4.redesign import layer2_execution as L
from scripts.phase4.lib.thinning import thin_occurrences

S6_SPECIES = ["Frankliniella occidentalis", "Thrips palmi", "Scirtothrips dorsalis", "Thrips parvispinus"]
COLS = ["species", "decimalLongitude", "decimalLatitude", "countryCode"]
REDESIGN_THINNED = c.PHASE4_PROCESSED_DIR / "redesign" / "thinned_occurrences"
OUT = _REPO / "outputs/phase4/redesign/layer2/layer2a_native_range_s6_subsaharan_2026-06-11.csv"


def realised_occ(sp: str) -> tuple[pd.DataFrame, str]:
    """Return the species' production 2.5-arc-min realised envelope. Prefers an
    existing canonical/redesign envelope; otherwise materialises one via the
    proven stage01 method (thin_occurrences, seed 42) — replacing the prelim 0.1°."""
    slug = sp.lower().replace(" ", "_")
    canon = c.THINNED_DIR / slug / c.THINNED_OCCURRENCES_FILENAME
    if canon.exists():
        return pd.read_parquet(canon, columns=COLS), "production_2.5arcmin(canonical)"
    redes = REDESIGN_THINNED / slug / c.THINNED_OCCURRENCES_FILENAME
    if redes.exists():
        return pd.read_parquet(redes, columns=COLS), "production_2.5arcmin(redesign)"
    cleaned = pd.read_parquet(c.THRIPS_CLEANED_PATH)
    sub = cleaned[cleaned["species"] == sp].copy()
    thinned = (
        thin_occurrences(sub, seed=c.THINNING_RANDOM_SEED)
        .sort_values(by=["decimalLongitude", "decimalLatitude", "year"], na_position="last")
        .reset_index(drop=True)
    )
    redes.parent.mkdir(parents=True, exist_ok=True)
    thinned.to_parquet(redes, index=False)
    print(f"  materialised production envelope for {sp}: n_thinned={len(thinned)} -> {redes.relative_to(_REPO)}")
    return thinned[COLS].copy(), "production_2.5arcmin(generated_2026-06-11)"


def main() -> int:
    # Sub-Saharan terrestrial projection (identical to the main-run path).
    ac = L._load_active_crops()
    ref = L._spam_uri("harvested_area", str(ac.iloc[0]["spam_crop_code"]))
    _, _, africa_mask = L._load_country_mask(ref)
    terr, pool = L._build_subsaharan_terrestrial_projection(africa_mask, ref)
    print(f"Sub-Saharan terrestrial projection: pool={pool:,} cells; scenarios={list(terr)}")

    rows = []
    for sp in S6_SPECIES:
        occ, grid = realised_occ(sp)
        realised_training = L._sample_training_climate(occ)
        rule = c.ACCESSIBLE_AREA_CALIBRATION_RULES.get(sp)
        if rule is None:
            native_status, native_training, native_codes = "missing_native_country_rule", None, ""
        else:
            native_codes = ",".join(rule["country_codes"])
            native_occ = L._species_occurrences(occ, sp, country_codes=tuple(rule["country_codes"]))
            if len(native_occ):
                native_status, native_training = "computed", L._sample_training_climate(native_occ)
            else:
                native_status, native_training = "empty_native_occurrence_subset", None
        for label, proj in terr.items():
            r = {
                "species": sp, "c1_status": "OUT/established_SSA" if sp in {"Thrips palmi", "Thrips parvispinus"} else "reference_only_established_SSA",
                "scenario_label": label, "denominator": "subsaharan_terrestrial_crop_agnostic",
                "realised_grid": grid, "realised_n": int(len(occ)),
                "native_status": native_status, "native_countries": native_codes,
            }
            # realised
            if realised_training.size and proj.size:
                rm = L._analog_mask_by_range(realised_training, proj)
                rlo, rhi = L._bootstrap_ci(rm, replicates=c.TRACK1_MESS_BOOTSTRAP_REPLICATES, seed=c.DEFAULT_RANDOM_STATE)
                r.update(realised_fraction=float(rm.mean()), realised_ci_lower=rlo, realised_ci_upper=rhi)
            else:
                r.update(realised_fraction=None, realised_ci_lower=None, realised_ci_upper=None)
            # native
            if native_training is not None and native_training.size and proj.size:
                nm = L._analog_mask_by_range(native_training, proj)
                nlo, nhi = L._bootstrap_ci(nm, replicates=c.TRACK1_MESS_BOOTSTRAP_REPLICATES, seed=c.DEFAULT_RANDOM_STATE + 17)
                r.update(native_n=int(native_training.shape[0]), native_fraction=float(nm.mean()), native_ci_lower=nlo, native_ci_upper=nhi)
            else:
                r.update(native_n=0, native_fraction=None, native_ci_lower=None, native_ci_upper=None)
            r["delta_realised_minus_native"] = (
                r["realised_fraction"] - r["native_fraction"]
                if (r["realised_fraction"] is not None and r["native_fraction"] is not None) else None
            )
            rows.append(r)

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nWrote {OUT} ({len(df)} rows)")
    print("\n=== S6 grid (current): realised / native / ΔMESS ===")
    cur = df[df["scenario_label"] == "current"]
    for _, r in cur.iterrows():
        rf = "NA" if pd.isna(r["realised_fraction"]) else f"{r['realised_fraction']:.4f}"
        nf = "NA" if pd.isna(r["native_fraction"]) else f"{r['native_fraction']:.4f}"
        dd = "NA" if pd.isna(r["delta_realised_minus_native"]) else f"{r['delta_realised_minus_native']:+.4f}"
        print(f"  {r['species']:26s} realised={rf} native={nf} Δ={dd}  ({r['native_status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
