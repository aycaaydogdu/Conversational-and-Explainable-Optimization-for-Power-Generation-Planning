"""Turn one real EPİAŞ day into the CSV files the dispatch API already reads.

    python tools/real_data/build_case.py 2026-12-01

Reads
    data/real/raw/<date>/{consumption,generation,ptf}.csv      (from epias_fetch.py)
    data/real/assumptions/*.csv                                 (sourced tables, edit there)
Writes
    data/real/system/regions.csv, plants.csv                    fixed system data (no lines.csv:
                                                                 single node, like the demo)
    data/real/days/<date>/demand.csv, plant_state.csv           the two upload files
    data/real/days/<date>/ptf.csv, actual_by_fuel.csv, meta.json for the market comparison
                                                                 (actual_by_fuel.csv also holds the
                                                                 dammed hydro output, used by
                                                                 compare_market.py --hydro flexible)

What is modelled (see docs/real_data.md):
  * Wind, solar, hydro, geothermal, biomass, waste heat and net imports are taken as they
    actually ran that day. The LP dispatches the thermal fleet that had to cover the rest:
    demand_mw(hour) = actual thermal generation (gas + LNG + coal + lignite + oil).
  * The thermal fleet is the real installed capacity (ETKB, end of 2025) split into
    region x fuel x efficiency tiers. Cost = fuel price / efficiency, in TRY/MWh.
  * Regional demand uses 2024 consumption shares of the 21 distribution companies (ELDER).

Run the API on it:
    ENS491_SYSTEM_DATA=data/real/system python -m uvicorn backend.api:app
and upload data/real/days/<date>/demand.csv and plant_state.csv in the console.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "data" / "real"
ASSUME = REAL / "assumptions"
REGIONS = [("EGE", "Ege"), ("AKD", "Akdeniz"), ("DOG", "Doğu Anadolu"),
           ("GDO", "Güneydoğu Anadolu"), ("MAR", "Marmara"), ("KAR", "Karadeniz"),
           ("ICA", "İç Anadolu")]
# EPİAŞ generation columns that make up each modelled thermal fuel
THERMAL = {"gas": ("natural_gas", "lng", "fuel_oil", "naphtha"),
           "import_coal": ("import_coal",),
           "lignite": ("lignite", "black_coal", "asphaltite_coal")}
FUEL_CODE = {"gas": "GAS", "import_coal": "ICOAL", "lignite": "LIG"}


class CaseError(ValueError):
    """Raised when the raw day or an assumption table is not usable."""


def read(path: Path) -> list[dict]:
    if not path.exists():
        raise CaseError(f"Missing file: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path: Path, header: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def hourly(rows: list[dict], name: str) -> dict[int, dict]:
    out = {int(r["hour"]): r for r in rows}
    if sorted(out) != list(range(24)):
        raise CaseError(f"{name} must have hours 0..23, got {sorted(out)}")
    return out


# ---------------------------------------------------------------- assumptions
def marginal_costs(assume=ASSUME) -> dict[tuple[str, str], float]:
    """TRY per MWh of electricity for each (fuel, tier) = fuel price per MWh_th / efficiency."""
    price = {r["fuel"]: float(r["price"]) / float(r["mwh_th_per_unit"])
             for r in read(assume / "fuel_prices.csv")}
    return {(t["fuel"], t["tier"]): price[t["fuel"]] / float(t["efficiency"])
            for t in read(assume / "fuel_tiers.csv")}


def build_plants(assume=ASSUME) -> list[dict]:
    """One aggregate unit per region x fuel x tier, using available (not nameplate) MW."""
    cap = {r["fuel"]: float(r["installed_mw"]) for r in read(assume / "fleet_capacity.csv")}
    shares = defaultdict(dict)
    for r in read(assume / "fuel_region_shares.csv"):
        shares[r["fuel"]][r["region_code"]] = float(r["share"])
    for fuel, s in shares.items():
        if abs(sum(s.values()) - 1) > 1e-6:
            raise CaseError(f"fuel_region_shares.csv: {fuel} shares add up to {sum(s.values())}")
    cost = marginal_costs(assume)
    plants = []
    for t in read(assume / "fuel_tiers.csv"):
        fuel = t["fuel"]
        for region, share in shares[fuel].items():
            p_max = round(cap[fuel] * share * float(t["capacity_share"]) * float(t["availability"]))
            if p_max < 1:
                continue
            ramp = max(1, round(p_max * float(t["ramp_frac_per_h"])))
            plants.append({"plant_id": f"{region}_{FUEL_CODE[fuel]}_{t['tier']}", "region_code": region,
                           "fuel": fuel, "p_min_mw": 0, "p_max_mw": p_max,
                           "ramp_up_mw_per_h": ramp, "ramp_down_mw_per_h": ramp,
                           "cost_per_mwh": round(cost[(fuel, t["tier"])], 1)})
    return plants


def region_demand_shares(assume=ASSUME) -> dict[str, float]:
    by_region = defaultdict(float)
    for r in read(assume / "edas_consumption_2024.csv"):
        by_region[r["region_code"]] += float(r["total_twh"])
    total = sum(by_region.values())
    return {z: by_region[z] / total for z, _ in REGIONS}


# ---------------------------------------------------------------- the day
def actual_by_fuel(gen: dict[int, dict]) -> dict[int, dict[str, float]]:
    return {h: {fuel: sum(float(gen[h].get(c) or 0) for c in cols) for fuel, cols in THERMAL.items()}
            for h in range(24)}


def build_day(raw_dir: Path, plants: list[dict], shares: dict[str, float]):
    gen = hourly(read(raw_dir / "generation.csv"), "generation.csv")
    cons = hourly(read(raw_dir / "consumption.csv"), "consumption.csv")
    ptf = hourly(read(raw_dir / "ptf.csv"), "ptf.csv")
    fuel_mw = actual_by_fuel(gen)
    thermal = {h: sum(fuel_mw[h].values()) for h in range(24)}

    # demand.csv: the thermal residual split by regional consumption shares (0.1 MW steps;
    # the last region takes the rounding so every hour adds up exactly)
    demand_rows = []
    for h in range(24):
        parts, left = [], round(thermal[h], 1)
        for i, (z, _) in enumerate(REGIONS):
            mw = left if i == len(REGIONS) - 1 else round(thermal[h] * shares[z], 1)
            left = round(left - mw, 1)
            parts.append([h, z, mw])
        demand_rows += parts

    # plant_state.csv: hour-0 actual output of each fuel shared by available MW, capped at p_max
    warnings, state_rows = [], []
    by_fuel = defaultdict(list)
    for p in plants:
        by_fuel[p["fuel"]].append(p)
    for fuel, units in by_fuel.items():
        avail = sum(u["p_max_mw"] for u in units)
        actual0 = fuel_mw[0][fuel]
        if actual0 > avail:
            warnings.append(f"Hour 0 {fuel} ran {actual0:.0f} MW but the assumed available fleet is "
                            f"{avail:.0f} MW; initial outputs are capped. Check availability in "
                            f"fuel_tiers.csv.")
        for u in units:
            state_rows.append([u["plant_id"], round(min(u["p_max_mw"], actual0 * u["p_max_mw"] / avail), 1), 1])
    cap = sum(p["p_max_mw"] for p in plants)
    for h in range(24):
        if thermal[h] > cap:
            warnings.append(f"Hour {h}: thermal generation {thermal[h]:.0f} MW is above the modelled "
                            f"available thermal fleet {cap:.0f} MW")
    order = {p["plant_id"]: i for i, p in enumerate(plants)}
    state_rows.sort(key=lambda r: order[r[0]])
    return {"demand": demand_rows, "state": state_rows, "fuel_mw": fuel_mw, "thermal": thermal,
            "dammed_hydro": {h: float(gen[h].get("dammed_hydro") or 0) for h in range(24)},
            "consumption": {h: float(cons[h]["consumption_mw"]) for h in range(24)},
            "ptf": {h: float(ptf[h]["ptf_try_per_mwh"]) for h in range(24)}, "warnings": warnings}


def write_day(d: Path, day: dict) -> None:
    """Here we write the files of one day (used by main and by calibrate.py)."""
    write(d / "demand.csv", ["hour", "region_code", "demand_mw"], day["demand"])
    write(d / "plant_state.csv", ["plant_id", "initial_output_mw", "available"], day["state"])
    write(d / "ptf.csv", ["hour", "ptf_try_per_mwh"], [[h, day["ptf"][h]] for h in range(24)])
    write(d / "actual_by_fuel.csv", ["hour", "consumption_mw", "thermal_mw", *THERMAL, "dammed_hydro"],
          [[h, day["consumption"][h], round(day["thermal"][h], 1),
            *[round(day["fuel_mw"][h][f], 1) for f in THERMAL], round(day["dammed_hydro"][h], 1)]
           for h in range(24)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("date", nargs="?", help="YYYY-MM-DD, a folder under data/real/raw/")
    ap.add_argument("--raw", default=str(REAL / "raw"))
    ap.add_argument("--out", default=str(REAL))
    ap.add_argument("--system-only", action="store_true",
                    help="only rewrite data/real/system/ from the assumption tables")
    a = ap.parse_args(argv)
    out = Path(a.out)

    plants = build_plants()
    write(out / "system" / "regions.csv", ["region_code", "region_name"], REGIONS)
    cols = ["plant_id", "region_code", "p_min_mw", "p_max_mw", "ramp_up_mw_per_h",
            "ramp_down_mw_per_h", "cost_per_mwh"]
    write(out / "system" / "plants.csv", cols, [[p[c] for c in cols] for p in plants])
    if a.system_only:
        print(f"{len(plants)} thermal units, {sum(p['p_max_mw'] for p in plants)} MW available; "
              f"written to {out / 'system'}")
        return 0
    if not a.date:
        ap.error("give a date, or --system-only")

    day = build_day(Path(a.raw) / a.date, plants, region_demand_shares())
    d = out / "days" / a.date
    write_day(d, day)
    (d / "meta.json").write_text(json.dumps({
        "date": a.date, "plants": len(plants),
        "available_thermal_mw": sum(p["p_max_mw"] for p in plants),
        "peak_thermal_mw": round(max(day["thermal"].values()), 1),
        "warnings": day["warnings"]}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(plants)} thermal units, {sum(p['p_max_mw'] for p in plants)} MW available")
    print(f"thermal demand {min(day['thermal'].values()):.0f}-{max(day['thermal'].values()):.0f} MW")
    for w in day["warnings"]:
        print("WARNING:", w)
    print(f"written to {out / 'system'} and {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
