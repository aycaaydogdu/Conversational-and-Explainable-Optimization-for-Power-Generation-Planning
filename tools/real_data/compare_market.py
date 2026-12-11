"""Solve a real day with the project's own LP and compare it with what the market did.

    python tools/real_data/compare_market.py 2026-12-01 [--plot]

Loads data/real/system/ and data/real/days/<date>/ exactly the way backend/api.py loads an
upload, solves the strict baseline with backend/model.py + backend/solver.py, and compares
  * the LP's hourly system price (dual of the balance row) with the real PTF, and
  * the LP's thermal dispatch by fuel with the real generation by fuel.

Writes data/real/days/<date>/comparison.csv and comparison.json (and comparison.png with --plot).
The numbers only make sense for a day built by build_case.py from EPİAŞ data.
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
FUEL_OF_CODE = {"GAS": "gas", "ICOAL": "import_coal", "LIG": "lignite"}


def fuel_of(plant_id: str) -> str:
    return FUEL_OF_CODE[plant_id.split("_")[1]]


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


def compare(system_dir: Path, day_dir: Path) -> dict:
    from backend.model import build_model
    from backend.solver import solve

    pi = planning_input(system_dir, day_dir)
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
    actual = {int(r["hour"]): r for r in read_csv(day_dir / "actual_by_fuel.csv")}
    price = {p["hour"]: p["price_per_mwh"] for p in res["prices"]}
    model_fuel = {h: dict.fromkeys(FUELS, 0.0) for h in range(24)}
    for g in res["generation"]:
        model_fuel[g["hour"]][fuel_of(g["plant_id"])] += g["output_mw"]
    unserved = {u["hour"]: u["unserved_mw"] for u in res.get("unserved", [])}

    rows = []
    for h in range(24):
        rows.append({"hour": h, "thermal_demand_mw": round(pi["demand_mw_by_hour"][h], 1),
                     "ptf_try_per_mwh": ptf[h], "lp_price_try_per_mwh": round(price[h], 1),
                     **{f"actual_{f}_mw": float(actual[h][f]) for f in FUELS},
                     **{f"lp_{f}_mw": round(model_fuel[h][f], 1) for f in FUELS},
                     "lp_unserved_mw": unserved.get(h, 0.0)})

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
    a = ap.parse_args(argv)
    real = Path(a.real)
    day_dir = real / "days" / a.date
    out = compare(real / "system", day_dir)
    rows = out["rows"]
    with (day_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    (day_dir / "comparison.json").write_text(json.dumps(out["summary"], indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    if a.plot:
        plot(rows, day_dir / "comparison.png")
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
