"""Outgoing-direction Africa-only MESS and crop-geography run.

Reuses the proven engine primitives (crop-geography, country-crop projection, Protocol-B
hull, ExDet-2, and the FROZEN-2A one-sided occurrence-envelope bootstrap) but implements the
contract's outgoing logic on the materialised Africa-only envelopes. Does NOT touch the frozen
2A run. NO FABRICATION; honesty firewall (`narrative_LOCKED_2026-06-14.md`): "host-crop area",
one-sided interval [LB, point], host-gate-only NEVER implied to have passed a climate gate.

Outgoing set: PRIMARY climate-evaluable {S. aurantii n=31}; host-gate-only {C. brunneus 14,
M. sjostedti 15} (climate_gate=not_evaluated, NO fraction); SENSITIVITY {F. schultzei n=34}
(kept separate, NOT promoted). CI = frozen-2A `_occurrence_bootstrap_lower` (B=1000; one-sided).
Run: .venv/bin/python3 -m scripts.phase4.redesign.layer2b_outgoing_run_2026-06-14
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import pandas as pd

from scripts.phase4 import config as c
from scripts.phase4.redesign import layer2_execution as L

AFRICA_ONLY = c.PHASE4_PROCESSED_DIR / "redesign" / "thinned_occurrences_africa_only"
OUT_DATA = c.PHASE4_PROCESSED_DIR / "redesign" / "layer2"
OUT_CSV = OUT_DATA / "layer2b_outgoing_country_species_crop_2026-06-14.csv"
FLOOR = c.STANDARD_SDM_MIN_RECORDS  # 30

# dispositions (from layer2b_africa_only_counts_2026-06-14.csv, n>=30 floor)
CLIMATE_EVALUABLE = {"Scirtothrips aurantii": "primary", "Frankliniella schultzei": "sensitivity"}
HOST_GATE_ONLY = {"Ceratothripoides brunneus", "Megalurothrips sjostedti"}
OUTGOING = list(CLIMATE_EVALUABLE) + sorted(HOST_GATE_ONLY)
COLS = ["species", "decimalLongitude", "decimalLatitude", "countryCode"]


def _slug(sp): return sp.lower().replace(" ", "_")


def _host_gated_cells(active_crops):
    mat = pd.read_csv(L.HOST_MATRIX_PATH)
    pos = mat[mat["tier_code"].astype(str).isin({"1", "2", "3"})].copy()
    pos = pos.merge(active_crops[["crop_name", "spam_crop_code"]], left_on="anchor_crop", right_on="crop_name", how="inner")
    return pos[pos["species"].isin(OUTGOING)][["species", "anchor_crop", "spam_crop_code", "tier_code"]].reset_index(drop=True)


def main() -> int:
    active_crops = L._load_active_crops()
    ref = L._spam_uri("harvested_area", str(active_crops.iloc[0]["spam_crop_code"]))
    country_mask, country_meta, _ = L._load_country_mask(ref)
    crop_country = L._build_crop_country_production(active_crops, country_mask, country_meta)
    cand = crop_country[(crop_country["continent"] != "Africa") & (crop_country["production_threshold_status"] != "none")].copy()
    cells = _host_gated_cells(active_crops)
    print(f"host-gated outgoing cells: {len(cells)} ({cells['species'].nunique()} species); non-African producing country×crop candidates: {len(cand)}", flush=True)

    # Africa-only training (Protocol A + B) per climate-evaluable species
    train = {}
    for sp in CLIMATE_EVALUABLE:
        env = pd.read_parquet(AFRICA_ONLY / _slug(sp) / c.THINNED_OCCURRENCES_FILENAME)
        a = L._sample_training_climate(env)
        b, poolb, noteb = L._protocol_b_training(env)
        train[(sp, "A")] = (a, "africa_only_thinned", int(len(env)), "occurrence_points_only")
        train[(sp, "B")] = (b, "africa_only_thinned_plus_500km_buffer", int(len(env)), f"{noteb}; pool={poolb}")
        print(f"  training {sp}: A n_rows={a.shape[0]} | B n_rows={b.shape[0]} (n_africa_only={len(env)})", flush=True)

    proj_cache, rows = {}, []
    n_cells = len(cells)
    for ci_idx, (_, gate) in enumerate(cells.iterrows(), 1):
        sp, crop, code, tier = gate["species"], gate["anchor_crop"], str(gate["spam_crop_code"]), str(gate["tier_code"])
        countries = cand[cand["anchor_crop"] == crop]
        print(f"[2B {ci_idx}/{n_cells}] {sp} x {crop} ({CLIMATE_EVALUABLE.get(sp,'host_gate_only')}): {len(countries)} producing countries | rows so far {len(rows)}", flush=True)
        for _, co in countries.iterrows():
            cid = int(co["country_id"])
            geo = {
                "iso_a2": str(co["iso_a2"]), "iso_a3": str(co["iso_a3"]), "country_name": str(co["country_name"]),
                "continent": str(co["continent"]), "country_production_t": float(co["country_production_t"]),
                "global_production_t": float(co["global_production_t"]), "country_share_global": float(co["country_share_global"]),
                "primary_threshold_met": bool(co["primary_threshold_met"]), "sensitivity_threshold_met": bool(co["sensitivity_threshold_met"]),
                "production_threshold_status": str(co["production_threshold_status"]),
            }
            base = {"species": sp, "set": CLIMATE_EVALUABLE.get(sp, "host_gate_only"), "anchor_crop": crop,
                    "spam_crop_code": code, "tier_code": tier, **geo}
            if sp in HOST_GATE_ONLY:
                rows.append({**base, "protocol": "n/a", "scenario": "n/a", "period": "n/a", "scenario_label": "n/a",
                             "climate_gate_status": f"host_gate_only(Africa-only n<{FLOOR})", "ci_method": "not_evaluated",
                             "within_envelope_fraction": None, "ci_lower": None, "ci_upper": None,
                             "climate_gate_pass": None, "exdet2_fraction": None, "exdet2_status": "not_evaluated"})
                continue
            for scen in L.LAYER2A_SCENARIOS:
                lab = str(scen["label"])
                key = (code, cid, lab)
                if key not in proj_cache:
                    proj_cache[key] = L._country_crop_projection(crop_code=code, country_id=cid, country_mask=country_mask,
                                                                 scenario=scen, seed=c.DEFAULT_RANDOM_STATE + cid + (len(proj_cache) % 997))
                proj, pool, ssize = proj_cache[key]
                for proto in ("A", "B"):
                    tr, tdef, nocc, tnote = train[(sp, proto)]
                    if tr.size == 0 or proj.size == 0:
                        point = lb = None; status = "empty_training_or_projection"; gate_pass = False
                        ex_frac = None; ex_status = "not_computed"
                    else:
                        mask = L._analog_mask_by_range(tr, proj)
                        point = float(mask.mean())
                        lb = L._occurrence_bootstrap_lower(tr, proj, replicates=c.TRACK1_MESS_BOOTSTRAP_REPLICATES, seed=c.DEFAULT_RANDOM_STATE + 29)
                        status = "computed"; gate_pass = bool(mask.any())
                        try:
                            t2 = L.exdet_type2_mask(tr, proj); ex_frac = float(t2.mean()); ex_status = "computed_flag_only"
                        except Exception as e:  # noqa: BLE001
                            ex_frac = None; ex_status = f"failed:{type(e).__name__}"
                    rows.append({**base, "protocol": proto, "training_definition": tdef, "n_africa_only_thinned": nocc,
                                 "n_training_rows": int(tr.shape[0]), "scenario": str(scen["scenario"]), "period": str(scen["period"]),
                                 "scenario_label": lab, "projection_pixel_pool": pool, "projection_sample_size": ssize,
                                 "ci_method": "occurrence_envelope_bootstrap_minmax_onesided", "bootstrap_replicates": c.TRACK1_MESS_BOOTSTRAP_REPLICATES,
                                 "gcm_ensemble": ",".join(L.FUTURE_GCMS) if scen["ssp"] is not None else "current_observed",
                                 "climate_gate_status": status, "within_envelope_fraction": point,
                                 "ci_lower": lb, "ci_upper": (point if lb is not None else None),
                                 "climate_gate_pass": gate_pass, "exdet2_fraction": ex_frac, "exdet2_status": ex_status})

    df = pd.DataFrame(rows)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    # B=1000 vs B=5000 sufficiency check (climate-evaluable species, current, top crop×country)
    print("\n=== B=1000 vs B=5000 (one-sided LB downward width) ===")
    d042 = []
    comp = df[(df["climate_gate_status"] == "computed") & (df["protocol"] == "A") & (df["scenario_label"] == "current")]
    for sp in CLIMATE_EVALUABLE:
        sub = comp[comp["species"] == sp]
        if sub.empty:
            print(f"  {sp}: no computed current rows"); continue
        top = sub.loc[sub["within_envelope_fraction"].idxmax()]
        tr = train[(sp, "A")][0]
        proj = proj_cache[(top["spam_crop_code"], None, "current")] if (top["spam_crop_code"], None, "current") in proj_cache else None
        # recompute the same projection deterministically
        cid = int(crop_country[(crop_country["iso_a3"] == top["iso_a3"]) & (crop_country["anchor_crop"] == top["anchor_crop"])]["country_id"].iloc[0])
        proj = proj_cache[(top["spam_crop_code"], cid, "current")][0]
        lb5 = L._occurrence_bootstrap_lower(tr, proj, replicates=5000, seed=c.DEFAULT_RANDOM_STATE + 29)
        point = float(top["within_envelope_fraction"]); w1 = point - float(top["ci_lower"]); w5 = point - lb5
        d042.append((sp, point, float(top["ci_lower"]), lb5, abs(w5 - w1)))
        print(f"  {sp:24s} top={top['anchor_crop']}/{top['iso_a3']} point={point:.4f} LB1000={top['ci_lower']:.4f} LB5000={lb5:.4f} |Δwidth|={abs(w5-w1):.5f}")

    print(f"\nWrote {OUT_CSV.relative_to(_REPO)} ({len(df)} rows)")
    cc = df[df["climate_gate_status"] == "computed"]
    print(f"computed climate rows: {len(cc)} | host-gate-only rows: {int((df['set']=='host_gate_only').sum())}")
    for sp in CLIMATE_EVALUABLE:
        passA = df[(df.species == sp) & (df.protocol == "A") & (df.scenario_label == "ssp245_2041-2060") & (df.climate_gate_pass == True)]
        print(f"  {sp} ({CLIMATE_EVALUABLE[sp]}): Protocol-A SSP2-4.5 passing country×crop rows = {len(passA)}; countries={passA['iso_a3'].nunique()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
