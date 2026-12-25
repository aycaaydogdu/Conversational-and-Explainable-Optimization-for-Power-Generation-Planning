"""Solve a real day with the project's own LP and compare it with what the market did.

    python tools/real_data/compare_market.py 2026-12-01 [--plot]

Loads data/real/system/ and data/real/days/<date>/ exactly the way backend/api.py loads an
upload, solves the strict baseline with backend/model.py + backend/solver.py, and compares
  * the LP's hourly system price (dual of the balance row) with the real PTF, and
  * the LP's thermal dispatch by fuel with the real generation by fuel.

Writes data/real/days/<date>/comparison.csv and comparison.json (and comparison.png with --plot).
The numbers only make sense for a day built by build_case.py from EPİAŞ data.

--hydro flexible  Dammed hydro is no longer taken as it ran. One aggregate reservoir unit
                  (HYDRO_ID) gets that day's actual water (the daily dammed hydro MWh, which
                  must all be used) and the LP decides in which hours to use it, between the
                  day's lowest and highest actual output (x HYDRO_HEADROOM). Demand grows by
                  the actual hydro output, so the LP now covers thermal + dammed hydro.
                  The files go to comparison_hydro.csv / .json / .png.
Each hour also gets the plant that sets the LP price (from solver.py price_setters).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FUELS = ("gas", "import_coal", "lignite")
FUEL_OF_CODE = {"GAS": "gas", "ICOAL": "import_coal", "LIG": "lignite", "HYD": "dammed_hydro"}
HYDRO_ID = "TR_HYD_DAM"     # one aggregate reservoir unit; the model is single-node, so its
HYDRO_REGION = "DOG"        # region only labels it (most dams are in the east)
HYDRO_HEADROOM = 1.03       # same margin as the coal/lignite availability in calibrate.py
HYDRO_FLOOR = 1.0           # lowest hourly output = day's lowest actual x this (minimum flows)


def fuel_of(plant_id: str) -> str:
    return FUEL_OF_CODE[plant_id.split("_")[1]]


def add_flexible_hydro(pi: dict, actual: dict) -> dict:
    """Here we hand the day's dammed hydro to the LP as one reservoir with a daily energy limit."""
    if "dammed_hydro" not in actual[0]:
        raise ValueError("actual_by_fuel.csv has no dammed_hydro column: rebuild the day with build_case.py")
    hyd = {h: float(actual[h]["dammed_hydro"]) for h in range(24)}
    lo, hi = min(hyd.values()) * HYDRO_FLOOR, max(hyd.values()) * HYDRO_HEADROOM
    pi["plants"].append({"plant_id": HYDRO_ID, "region_code": HYDRO_REGION, "p_min_mw": round(lo, 1),
                         "p_max_mw": round(hi, 1), "ramp_up_mw_per_h": round(hi, 1),
                         "ramp_down_mw_per_h": round(hi, 1), "cost_per_mwh": 0.0, "available": True,
                         "initial_output_mw": round(hyd[0], 1)})
    for h in range(24):
        total = pi["demand_mw_by_hour"][h]
        regions = pi["demand_mw_by_region_by_hour"][h]
        for z in regions:                                   # hydro shared like the thermal demand
            regions[z] = regions[z] + hyd[h] * (regions[z] / total if total else 1 / len(regions))
        pi["demand_mw_by_hour"][h] = total + hyd[h]
    pi["energy_limits"] = [{"limit_id": "DAMMED_HYDRO", "plant_ids": [HYDRO_ID],
                            "energy_mwh": round(sum(hyd.values()), 1), "sense": "eq"}]
    pi["provenance"]["dammed_hydro"] = "actual_by_fuel.csv (daily total = water available)"
    return pi


def planning_input(system_dir: Path, day_dir: Path) -> dict:
    """Here we build the same planning input the API builds after a confirmed review."""
    from backend import api
    api.SYSTEM_DATA = system_dir
    regions, plants = api.system_data()
    totals, by_region = api.demand_by_hour((day_dir / "demand.csv").read_bytes(), regions)
    inputs = api.read_plants((day_dir / "plant_state.csv").read_bytes(), plants)
    blank = [pid for pid, p in inputs.items() if p["initial_output_mw"] is None]
    if blank:
        raise ValueError(f"plant_state.csv has blank initial outputs: {blank}")
    return {"hours": list(range(24)), "interval_hours": 1, "currency": "TRY",
            "demand_mw_by_hour": totals, "demand_mw_by_region_by_hour": by_region,
            "plants": list(inputs.values()), "mode": "strict",
            "provenance": {"plants": "data/real/system/plants.csv", "demand": "demand.csv",
                           "availability": "plant_state.csv"}}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compare(system_dir: Path, day_dir: Path, hydro: str = "fixed") -> dict:
    from backend.model import build_model
    from backend.solver import solve

    pi = planning_input(system_dir, day_dir)
    actual = {int(r["hour"]): r for r in read_csv(day_dir / "actual_by_fuel.csv")}
    if hydro == "flexible":
        pi = add_flexible_hydro(pi, actual)
    elif hydro != "fixed":
        raise ValueError("hydro must be 'fixed' or 'flexible'")
    res = solve(build_model(pi))
    mode = "strict"
    if res["status"] == "infeasible":
        # the real thermal fleet covered this day, so infeasible means an assumption is too tight
        # (availability or ramp in fuel_tiers.csv); solve flexible to show where
        pi["mode"] = mode = "flexible"
        res = solve(build_model(pi))
    if res["status"] != "optimal":
        raise RuntimeError(f"LP status {res['status']}")

    ptf = {int(r["hour"]): float(r["ptf_try_per_mwh"]) for r in read_csv(day_dir / "ptf.csv")}
    price = {p["hour"]: p["price_per_mwh"] for p in res["prices"]}
    model_fuel = {h: dict.fromkeys(FUELS + ("dammed_hydro",), 0.0) for h in range(24)}
    for g in res["generation"]:
        model_fuel[g["hour"]][fuel_of(g["plant_id"])] += g["output_mw"]
    unserved = {u["hour"]: u["unserved_mw"] for u in res.get("unserved", [])}
    setter = {s_["hour"]: s_ for s_ in res["price_setters"]}

    rows = []
    for h in range(24):
        row = {"hour": h, "thermal_demand_mw": round(pi["demand_mw_by_hour"][h], 1),
               "ptf_try_per_mwh": ptf[h], "lp_price_try_per_mwh": round(price[h], 1),
               **{f"actual_{f}_mw": float(actual[h][f]) for f in FUELS},
               **{f"lp_{f}_mw": round(model_fuel[h][f], 1) for f in FUELS},
               "lp_unserved_mw": unserved.get(h, 0.0),
               "price_reason": setter[h]["reason"], "price_set_by": " ".join(setter[h]["plant_ids"])}
        if hydro == "flexible":
            row["actual_dammed_hydro_mw"] = float(actual[h]["dammed_hydro"])
            row["lp_dammed_hydro_mw"] = round(model_fuel[h]["dammed_hydro"], 1)
        rows.append(row)

    # price metrics only where the LP is not at VOLL (a shortage hour has no meaningful price)
    pairs = [(r["lp_price_try_per_mwh"], r["ptf_try_per_mwh"]) for r in rows if r["lp_unserved_mw"] == 0]
    err = [m - a for m, a in pairs]
    mae = sum(abs(e) for e in err) / len(err) if err else math.nan
    mean_ptf = sum(a for _, a in pairs) / len(pairs) if pairs else math.nan

    def corr(x, y):
        n = len(x)
        if n < 3:
            return math.nan
        mx, my = sum(x) / n, sum(y) / n
        sx = math.sqrt(sum((v - mx) ** 2 for v in x))
        sy = math.sqrt(sum((v - my) ** 2 for v in y))
        return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else math.nan

    energy_actual = {f: sum(r[f"actual_{f}_mw"] for r in rows) for f in FUELS}
    energy_lp = {f: sum(r[f"lp_{f}_mw"] for r in rows) for f in FUELS}
    total = sum(energy_actual.values())
    summary = {
        "date": day_dir.name, "lp_status": res["status"], "lp_mode": mode,
        "verified": res["verification"]["verified"],
        "lp_total_cost_try": res["summary"]["total_cost"],
        "hours_compared_for_price": len(pairs),
        "mean_ptf": round(mean_ptf, 1), "mean_lp_price": round(sum(m for m, _ in pairs) / len(pairs), 1) if pairs else None,
        "price_mae_try_per_mwh": round(mae, 1), "price_mae_pct_of_mean_ptf": round(100 * mae / mean_ptf, 1) if pairs else None,
        "price_correlation": round(corr([m for m, _ in pairs], [a for _, a in pairs]), 3),
        "energy_share_actual": {f: round(energy_actual[f] / total, 3) for f in FUELS},
        "energy_share_lp": {f: round(energy_lp[f] / total, 3) for f in FUELS},
        "unserved_mwh": round(sum(unserved.values()), 1),
        "hydro": hydro,
        "water_value_try_per_mwh": (res["energy_limits"][0]["value_per_mwh"]
                                    if hydro == "flexible" else None),
        "price_reasons": {k: sum(1 for r in rows if r["price_reason"] == k)
                          for k in sorted({r["price_reason"] for r in rows})},
        "warnings": res["warnings"],
    }
    return {"rows": rows, "summary": summary}


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = [r["hour"] for r in rows]
    colors = {"gas": "#2a78d6", "import_coal": "#eb6834", "lignite": "#1baf7a"}
    names = {"gas": "Doğal gaz", "import_coal": "İthal kömür", "lignite": "Linyit"}
    fig, ax = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    ax[0].step(h, [r["ptf_try_per_mwh"] for r in rows], where="mid", color="#0b0b0b", lw=2, label="Gerçek PTF")
    ax[0].step(h, [r["lp_price_try_per_mwh"] for r in rows], where="mid", color="#2a78d6", lw=2,
               ls="--", label="LP sistem fiyatı")
    ax[0].set_ylabel("TL/MWh"); ax[0].set_title("Saatlik fiyat", loc="left"); ax[0].legend(frameon=False)
    for f in FUELS:
        ax[1].plot(h, [r[f"actual_{f}_mw"] for r in rows], color=colors[f], lw=2, label=f"{names[f]} (gerçek)")
        ax[1].plot(h, [r[f"lp_{f}_mw"] for r in rows], color=colors[f], lw=2, ls="--", label=f"{names[f]} (LP)")
    ax[1].set_ylabel("MW"); ax[1].set_xlabel("Saat"); ax[1].set_title("Termik üretim, yakıta göre", loc="left")
    ax[1].legend(frameon=False, ncol=2, fontsize=8)
    for a in ax:
        a.grid(alpha=0.3); a.spines[["top", "right"]].set_visible(False)
    ax[1].set_xticks(range(0, 24, 2))
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("date")
    ap.add_argument("--real", default=str(ROOT / "data" / "real"))
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--hydro", choices=("fixed", "flexible"), default="fixed",
                    help="dammed hydro as it ran (fixed) or scheduled by the LP (flexible)")
    a = ap.parse_args(argv)
    real = Path(a.real)
    day_dir = real / "days" / a.date
    out = compare(real / "system", day_dir, hydro=a.hydro)
    rows = out["rows"]
    name = "comparison" if a.hydro == "fixed" else "comparison_hydro"
    with (day_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    (day_dir / f"{name}.json").write_text(json.dumps(out["summary"], indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    if a.plot:
        plot(rows, day_dir / f"{name}.png")
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
