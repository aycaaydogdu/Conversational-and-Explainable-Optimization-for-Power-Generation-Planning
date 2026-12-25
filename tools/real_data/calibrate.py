"""Calibration experiments: change one assumption at a time and measure the price error.

    python tools/real_data/calibrate.py 2026-12-10

calibrated_hourly.csv holds every hour of the calibrated runs (step 3 and the validation days):
prices, dispatch by fuel and the plant that sets the LP price (read it with explain_prices.py).

Each step starts from data/real/assumptions/, writes a changed copy to a temporary folder,
rebuilds the case and runs compare_market. Nothing in data/real/assumptions/ is modified.

Steps
  0  as is                                  the sourced/assumed tables
  1  availability from the day              fuel fleet available MW = that day's highest actual
                                            output x 1.03 (a proxy for EPİAŞ's declared available
                                            capacity, EAK, which is published day-ahead)
  2  1 + coal below gas in the merit order  imported coal 110 USD/t instead of 130 USD/t
  3  2 + gas markup fitted on this day      one factor on all gas costs, chosen to minimise the
                                            price error ON THIS DAY (in-sample: must be checked
                                            on a different day before it is trusted)

Out-of-sample check (the settings of step 3 are kept fixed and applied to other days):

    python tools/real_data/calibrate.py 2026-12-10 --validate 2026-12-06 2026-12-08 2026-12-09

The same with dammed hydro scheduled by the LP (results go to <day>/hydro_flexible/):

    python tools/real_data/calibrate.py 2026-12-10 --validate 2026-12-06 2026-12-08 2026-12-09 --hydro flexible
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_case as bc  # noqa: E402
import compare_market as cm  # noqa: E402

USD_TRY, COAL_MWH_PER_T = 50.8851, 6.978
HYDRO = "fixed"            # set by --hydro; "flexible" lets the LP schedule dammed hydro


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path, rws):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rws[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rws)


def observed_max(raw_day: Path) -> dict[str, float]:
    gen = rows(raw_day / "generation.csv")
    return {fuel: max(sum(float(r[c] or 0) for c in cols) for r in gen) for fuel, cols in bc.THERMAL.items()}


def run(assume: Path, raw: Path, date: str, work: Path) -> dict:
    plants = bc.build_plants(assume)
    out = work / "case"
    cols = ["plant_id", "region_code", "p_min_mw", "p_max_mw", "ramp_up_mw_per_h",
            "ramp_down_mw_per_h", "cost_per_mwh"]
    bc.write(out / "system" / "regions.csv", ["region_code", "region_name"], bc.REGIONS)
    bc.write(out / "system" / "plants.csv", cols, [[p[c] for c in cols] for p in plants])
    day = bc.build_day(raw / date, plants, bc.region_demand_shares(assume))
    d = out / "days" / date
    bc.write_day(d, day)
    return cm.compare(out / "system", d, hydro=HYDRO)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("date")
    ap.add_argument("--raw", default=str(ROOT / "data" / "real" / "raw"))
    ap.add_argument("--out", default=None, help="folder for calibration.json (default: the day folder)")
    ap.add_argument("--validate", nargs="*", default=[], metavar="DATE",
                    help="other days to test step 3's settings on, unchanged")
    ap.add_argument("--hydro", choices=("fixed", "flexible"), default="fixed",
                    help="dammed hydro as it ran (fixed) or scheduled by the LP within its daily water")
    a = ap.parse_args(argv)
    global HYDRO
    HYDRO = a.hydro
    raw = Path(a.raw)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        assume = tmp / "assume"
        shutil.copytree(bc.ASSUME, assume)

        def record(step, label, res, note=""):
            s = res["summary"]
            results.append({"step": step, "label": label, "lp_status": s["lp_status"], "verified": s["verified"],
                            "mean_ptf": s["mean_ptf"], "mean_lp_price": s["mean_lp_price"],
                            "price_mae": s["price_mae_try_per_mwh"], "price_mae_pct": s["price_mae_pct_of_mean_ptf"],
                            "correlation": s["price_correlation"], "share_lp": s["energy_share_lp"],
                            "share_actual": s["energy_share_actual"], "note": note, "rows": res["rows"]})

        record(0, "as is", run(assume, raw, a.date, tmp / "s0"))

        # 1: availability from the day's highest actual output per fuel
        peak = observed_max(raw / a.date)
        cap = {r["fuel"]: float(r["installed_mw"]) for r in rows(assume / "fleet_capacity.csv")}
        tiers = rows(assume / "fuel_tiers.csv")
        for t in tiers:
            share_avail = sum(float(x["capacity_share"]) * float(x["availability"]) for x in tiers if x["fuel"] == t["fuel"])
        new = []
        for fuel in cap:
            ft = [t for t in tiers if t["fuel"] == fuel]
            now = sum(float(t["capacity_share"]) * float(t["availability"]) for t in ft)
            target = min(1.0, peak[fuel] * 1.03 / cap[fuel])
            if fuel == "gas":
                target = now          # gas is the flexible fuel; its availability is not the binding fact
            for t in ft:
                t = dict(t); t["availability"] = f"{min(1.0, float(t['availability']) * target / now):.4f}"; new.append(t)
        write_rows(assume / "fuel_tiers.csv", new)
        record(1, "availability = day's peak x 1.03 (coal, lignite)", run(assume, raw, a.date, tmp / "s1"),
               f"lignite {peak['lignite']:.0f} MW, import coal {peak['import_coal']:.0f} MW peak output")

        # 2: imported coal at 110 USD/t
        prices = rows(assume / "fuel_prices.csv")
        for p in prices:
            if p["fuel"] == "import_coal":
                p["price"] = f"{110 * USD_TRY:.1f}"
        write_rows(assume / "fuel_prices.csv", prices)
        record(2, "+ imported coal 110 USD/t", run(assume, raw, a.date, tmp / "s2"))

        # 3: one markup on gas costs, fitted on this day (grid search)
        base_gas = next(float(p["price"]) for p in prices if p["fuel"] == "gas")
        best = None
        for m in [1.0 + 0.02 * i for i in range(31)]:
            for p in prices:
                if p["fuel"] == "gas":
                    p["price"] = f"{base_gas * m:.1f}"
            write_rows(assume / "fuel_prices.csv", prices)
            res = run(assume, raw, a.date, tmp / "s3")
            mae = res["summary"]["price_mae_try_per_mwh"]
            if best is None or mae < best[0]:
                best = (mae, m, res)
        record(3, f"+ gas cost x {best[1]:.2f} (fitted on this day)", best[2],
               "IN-SAMPLE: validate on another day before using")

        # out-of-sample: same prices and markup; coal/lignite availability from each day's own peak
        # (stands in for the declared available capacity EPİAŞ publishes day-ahead)
        for p in prices:
            if p["fuel"] == "gas":
                p["price"] = f"{base_gas * best[1]:.1f}"
        write_rows(assume / "fuel_prices.csv", prices)
        validation, validation_rows = [], []
        for day in a.validate:
            vt = tmp / f"v_{day}"
            shutil.copytree(assume, vt / "assume")
            dpeak = observed_max(raw / day)
            vt_tiers = rows(bc.ASSUME / "fuel_tiers.csv")
            out_tiers = []
            for fuel in cap:
                ft = [t for t in vt_tiers if t["fuel"] == fuel]
                now = sum(float(t["capacity_share"]) * float(t["availability"]) for t in ft)
                target = now if fuel == "gas" else min(1.0, dpeak[fuel] * 1.03 / cap[fuel])
                for t in ft:
                    t = dict(t); t["availability"] = f"{min(1.0, float(t['availability']) * target / now):.4f}"
                    out_tiers.append(t)
            write_rows(vt / "assume" / "fuel_tiers.csv", out_tiers)
            for label, adir in (("as is", bc.ASSUME), ("calibrated on " + a.date, vt / "assume")):
                res_ = run(Path(adir), raw, day, vt / label.replace(" ", "_"))
                s_ = res_["summary"]
                if label != "as is":
                    validation_rows += [{"date": day, **r} for r in res_["rows"]]
                validation.append({"date": day, "settings": label, "lp_status": s_["lp_status"],
                                   "verified": s_["verified"], "mean_ptf": s_["mean_ptf"],
                                   "mean_lp_price": s_["mean_lp_price"], "price_mae": s_["price_mae_try_per_mwh"],
                                   "price_mae_pct": s_["price_mae_pct_of_mean_ptf"],
                                   "correlation": s_["price_correlation"], "share_lp": s_["energy_share_lp"],
                                   "share_actual": s_["energy_share_actual"]})

    out = Path(a.out) if a.out else ROOT / "data" / "real" / "days" / a.date
    if a.hydro == "flexible" and not a.out:
        out = out / "hydro_flexible"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "rows"} for r in results],
                                                      indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "calibration_hourly.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["hour", "ptf"] + [f"lp_step{r['step']}" for r in results])
        for h in range(24):
            w.writerow([h, results[0]["rows"][h]["ptf_try_per_mwh"]] + [r["rows"][h]["lp_price_try_per_mwh"] for r in results])
    step3 = [{"date": a.date, **r} for r in results[-1]["rows"]]
    write_rows(out / "calibrated_hourly.csv", step3 + validation_rows)
    if a.validate:
        (out / "validation.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
        for v in validation:
            print(f"{v['date']} {v['settings']:24s} MAE {v['price_mae']:7.1f} ({v['price_mae_pct']:4.1f}%) "
                  f"corr {v['correlation']:6.3f} mean LP {v['mean_lp_price']:7.1f} vs PTF {v['mean_ptf']:7.1f} "
                  f"shares {v['share_lp']} actual {v['share_actual']}")
    for r in results:
        print(f"step {r['step']}: MAE {r['price_mae']:7.1f} TL/MWh ({r['price_mae_pct']:4.1f}%)  corr {r['correlation']:6.3f}  "
              f"mean LP {r['mean_lp_price']:7.1f}  shares {r['share_lp']}  | {r['label']}")
    print("actual shares", results[0]["share_actual"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
