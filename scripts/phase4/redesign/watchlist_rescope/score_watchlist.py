#!/usr/bin/env python3
"""Composite invasion-risk priority score for the W-62 -> W-30 watch-list rescope.

Implements the pre-registered rule:

    P = w_occ*S_occ + w_reg*S_reg + w_poly*S_poly + w_clim*S_clim

with each component min-max normalised to [0,1] across the 62-species pool.
The weights, transforms, tie-break and cut rule are fixed here BEFORE the
ranking is computed; do not tune them to a desired species set.

Inputs
------
1. screening_universe.csv  (provides n_thinned, source_axis)  -- repo data
2. scoring_inputs.csv      (per-species live-retrieved inputs) -- see template:
       species, n_countries,
       s_reg_ordinal (0-4), s_reg_url, s_reg_access_date, s_reg_verbatim,
       host_families, s_poly_source, s_poly_url, s_poly_access_date,
       s_clim_proxy (0-1, optional; V4 only),
       flags                                  (semicolon list, optional)

Rows missing live inputs are reported as INCOMPLETE; the harness still runs on
whatever is present so partial progress is visible, but the FINAL cut requires a
fully-populated scoring_inputs.csv (see --require-complete).

Output
------
- ranked CSV (primary + V1-V4 columns, rank, in_W30 flag)
- markdown ranked table + top-30 + dropped-32 + boundary set + |R u W_new|
- printed summary

Deterministic; re-runs idempotent. Pure stdlib (no pandas dependency).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

# --- PRE-REGISTERED constants ---------------------------------------
PRIMARY_WEIGHTS = {"occ": 0.30, "reg": 0.35, "poly": 0.35, "clim": 0.00}
VARIANTS = {
    "primary": PRIMARY_WEIGHTS,
    "V1_equal": {"occ": 1 / 3, "reg": 1 / 3, "poly": 1 / 3, "clim": 0.00},
    "V2_reg":   {"occ": 0.25, "reg": 0.45, "poly": 0.30, "clim": 0.00},
    "V3_occ":   {"occ": 0.45, "reg": 0.30, "poly": 0.25, "clim": 0.00},
    "V4_clim":  {"occ": 0.15, "reg": 0.35, "poly": 0.35, "clim": 0.15},
}
S_REG_MAX = 4.0          # ordinal scale 0-4
CUT = 30                 # top-30 = new W (fixed a priori)
WATCH_AXES = {"W_only", "R_and_W"}

REPO = Path(__file__).resolve().parents[4]
DEFAULT_UNIVERSE = REPO / "data/processed/phase4/redesign/screening_universe.csv"
DEFAULT_INPUTS = Path(__file__).resolve().parent / "scoring_inputs.csv"


def _f(x, default=None):
    try:
        if x is None or str(x).strip() == "":
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


def minmax(values: dict[str, float]) -> dict[str, float]:
    """Min-max to [0,1] over present (non-None) values; None stays None."""
    present = [v for v in values.values() if v is not None]
    if not present:
        return {k: None for k in values}
    lo, hi = min(present), max(present)
    if hi == lo:
        return {k: (0.5 if v is not None else None) for k, v in values.items()}
    return {k: ((v - lo) / (hi - lo) if v is not None else None)
            for k, v in values.items()}


def load_watchlist(universe_path: Path) -> dict[str, dict]:
    pool: dict[str, dict] = {}
    with open(universe_path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["source_axis"] in WATCH_AXES:
                pool[r["species"]] = {
                    "species": r["species"],
                    "source_axis": r["source_axis"],
                    "n_thinned": _f(r["n_thinned"]),
                    "r_eppo_status_csv": (r.get("r_eppo_status") or "").strip(),
                }
    return pool


def load_inputs(inputs_path: Path, pool: dict[str, dict]) -> None:
    if not inputs_path.exists():
        return
    with open(inputs_path, newline="") as fh:
        for r in csv.DictReader(fh):
            sp = r["species"].strip()
            if sp not in pool:
                continue
            pool[sp].update({
                "n_countries": _f(r.get("n_countries")),
                "s_reg_ordinal": _f(r.get("s_reg_ordinal")),
                "host_families": _f(r.get("host_families")),
                "s_clim_proxy": _f(r.get("s_clim_proxy")),
                "flags": (r.get("flags") or "").strip(),
            })


def compute(pool: dict[str, dict]) -> list[dict]:
    rows = list(pool.values())

    # raw component bases (with log1p as specified)
    occ_thinned = {r["species"]: (math.log1p(r["n_thinned"]) if r.get("n_thinned") is not None else None) for r in rows}
    occ_country = {r["species"]: (math.log1p(r["n_countries"]) if r.get("n_countries") is not None else None) for r in rows}
    poly = {r["species"]: (math.log1p(r["host_families"]) if r.get("host_families") is not None else None) for r in rows}

    n_thinned_norm = minmax(occ_thinned)
    n_country_norm = minmax(occ_country)
    poly_norm = minmax(poly)

    for r in rows:
        sp = r["species"]
        # S_occ = mean of the two available sub-terms
        subs = [v for v in (n_thinned_norm[sp], n_country_norm[sp]) if v is not None]
        r["S_occ"] = (sum(subs) / len(subs)) if subs else None
        # S_reg already an ordinal -> /max (no min-max; absolute scale by design)
        r["S_reg"] = (r["s_reg_ordinal"] / S_REG_MAX) if r.get("s_reg_ordinal") is not None else None
        r["S_poly"] = poly_norm[sp]
        r["S_clim"] = r.get("s_clim_proxy")  # already 0-1 proxy or None

        r["complete"] = all(r.get(k) is not None for k in ("S_occ", "S_reg", "S_poly"))

        for vname, w in VARIANTS.items():
            comps = {"occ": r["S_occ"], "reg": r["S_reg"], "poly": r["S_poly"], "clim": r["S_clim"]}
            # treat missing clim as 0 contribution only for variants that use it
            usable = True
            total = 0.0
            for c, weight in w.items():
                if weight == 0:
                    continue
                val = comps[c]
                if val is None:
                    if c == "clim":
                        val = 0.0   # proxy optional; absent -> 0 contribution
                    else:
                        usable = False
                        break
                total += weight * val
            r[f"P_{vname}"] = round(total, 6) if usable else None
    return rows


def tiebreak_key(r: dict):
    # higher is better -> negate for ascending sort stability after primary P
    return (
        -(r["P_primary"] if r["P_primary"] is not None else -1),
        -(r["S_reg"] or 0),
        -(r["S_poly"] or 0),
        -(r["S_occ"] or 0),
        -(r["n_thinned"] or 0),
        r["species"],
    )


def rank_and_cut(rows: list[dict]) -> tuple[list[dict], set[str]]:
    ranked = sorted(rows, key=tiebreak_key)
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
        r["in_W30"] = i <= CUT
    # boundary species: top-30 membership flips across variants
    boundary = set()
    for vname in VARIANTS:
        complete = [r for r in rows if r.get(f"P_{vname}") is not None]
        v_sorted = sorted(
            complete,
            key=lambda r: (-(r[f"P_{vname}"]), -(r["S_reg"] or 0), -(r["S_poly"] or 0),
                           -(r["S_occ"] or 0), -(r["n_thinned"] or 0), r["species"]),
        )
        v_top = {r["species"] for r in v_sorted[:CUT]}
        primary_top = {r["species"] for r in ranked[:CUT]}
        boundary |= (v_top ^ primary_top)
    return ranked, boundary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE)
    ap.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    ap.add_argument("--out-csv", type=Path,
                    default=Path(__file__).resolve().parent / "watchlist_ranked.csv")
    ap.add_argument("--out-md", type=Path,
                    default=Path(__file__).resolve().parent / "watchlist_ranked.md")
    ap.add_argument("--require-complete", action="store_true",
                    help="exit non-zero unless all 62 rows have S_occ/S_reg/S_poly")
    args = ap.parse_args(argv)

    pool = load_watchlist(args.universe)
    load_inputs(args.inputs, pool)
    rows = compute(pool)
    ranked, boundary = rank_and_cut(rows)

    n_complete = sum(1 for r in rows if r["complete"])
    incomplete = [r["species"] for r in rows if not r["complete"]]

    # universe arithmetic
    w30 = [r for r in ranked if r["in_W30"]]
    overlap_new = sum(1 for r in w30 if r["source_axis"] == "R_and_W")
    union_new = 30 + CUT - overlap_new  # R=30 fixed

    # write CSV
    cols = ["rank", "species", "source_axis", "in_W30", "complete",
            "n_thinned", "n_countries", "host_families", "s_reg_ordinal",
            "S_occ", "S_reg", "S_poly", "S_clim",
            "P_primary", "P_V1_equal", "P_V2_reg", "P_V3_occ", "P_V4_clim",
            "boundary", "flags"]
    with open(args.out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in ranked:
            w.writerow([
                r["rank"], r["species"], r["source_axis"], r["in_W30"], r["complete"],
                r.get("n_thinned"), r.get("n_countries"), r.get("host_families"),
                r.get("s_reg_ordinal"),
                _round(r.get("S_occ")), _round(r.get("S_reg")), _round(r.get("S_poly")), _round(r.get("S_clim")),
                r.get("P_primary"), r.get("P_V1_equal"), r.get("P_V2_reg"),
                r.get("P_V3_occ"), r.get("P_V4_clim"),
                r["species"] in boundary, r.get("flags", ""),
            ])

    # write markdown
    md = []
    status = "FINAL" if n_complete == len(rows) else f"PARTIAL ({n_complete}/{len(rows)} complete)"
    md.append(f"# Watch-list ranking ({status})\n")
    md.append(f"- Pool: {len(rows)} W species · cut = top {CUT}")
    md.append(f"- |R u W_new| = 30 + {CUT} - {overlap_new} = **{union_new}** (surviving R∩W = {overlap_new})")
    md.append(f"- Boundary species (top-30 flips across variants): {sorted(boundary) or 'none'}")
    if incomplete:
        md.append(f"- INCOMPLETE rows (excluded from final cut): {incomplete}")
    md.append("\n| rank | species | axis | in_W30 | P_primary | S_occ | S_reg | S_poly | boundary |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for r in ranked:
        md.append(f"| {r['rank']} | *{r['species']}* | {r['source_axis']} | "
                  f"{'YES' if r['in_W30'] else '-'} | {r.get('P_primary')} | "
                  f"{_round(r.get('S_occ'))} | {_round(r.get('S_reg'))} | "
                  f"{_round(r.get('S_poly'))} | {'*' if r['species'] in boundary else ''} |")
    args.out_md.write_text("\n".join(md) + "\n")

    print(f"[score_watchlist] {status}; wrote {args.out_csv.name}, {args.out_md.name}")
    print(f"[score_watchlist] |R u W_new| = {union_new}; surviving R∩W = {overlap_new}; "
          f"boundary = {len(boundary)}")
    if incomplete:
        print(f"[score_watchlist] INCOMPLETE ({len(incomplete)}): {incomplete}")
    if args.require_complete and incomplete:
        print("[score_watchlist] --require-complete set and rows incomplete -> FAIL", file=sys.stderr)
        return 1
    return 0


def _round(x, n=4):
    return round(x, n) if isinstance(x, (int, float)) else x


if __name__ == "__main__":
    raise SystemExit(main())
