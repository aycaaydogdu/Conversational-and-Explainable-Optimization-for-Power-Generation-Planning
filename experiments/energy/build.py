"""Build reproducible energy cases and run the reference dispatch model offline."""

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
DAYS = ["2026-12-06", "2026-12-08", "2026-12-09", "2026-12-10"]
FIXED = ["wind", "sun", "dammed_hydro", "river", "geothermal", "biomass", "waste_heat"]
THERMAL = [
    "natural_gas",
    "lng",
    "fuel_oil",
    "naphtha",
    "import_coal",
    "lignite",
    "black_coal",
    "asphaltite_coal",
]
VOLL = 25000
PROFILES = [
    "Referans tüketim ve kaynaklar",
    "Tüm gün talep −%10",
    "Tüm gün talep −%5",
    "Tüm gün talep +%5",
    "Tüm gün talep +%10",
    "Tüm gün talep +%15",
    "Tüm gün talep +%25",
    "Sabah 06–10 talep +%12",
    "Akşam 18–22 talep +%15",
    "Gece 00–06 talep +%10",
    "Soğutma yükü 12–18 +%20",
    "Isıtma yükü 06–09 ve 17–22 +%12",
    "Yük kaydırma · 18–22 talebinin %10’u 01–05’e",
    "Marmara 08–18 talep +%20",
    "Akdeniz ve Ege 12–20 talep +%20",
    "Doğu ve Güneydoğu 17–23 talep +%25",
    "Karadeniz ve İç Anadolu 06–10 talep +%20",
    "Rüzgâr üretimi −%50",
    "Güneş üretimi −%60",
    "Hidroelektrik üretimi −%30",
    "Rüzgâr üretimi +%30",
    "12–21 talep +%15 ve tüm gün hidro −%30",
    "MAR_GAS_A tüm gün devre dışı",
    "Saat 19’da tek saatlik talep +%35",
    "Gece 00–06 talep −%10 ve rüzgâr +%30",
]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def raw(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    assert sorted(r["hour"] for r in rows) == list(range(24))
    assert all(math.isfinite(v) for r in rows for v in r.values())
    return sorted(rows, key=lambda r: r["hour"])


def allocated(value, shares):
    """Largest-remainder split in hundredths of a MW, total preserved."""
    n = round(100 * value)
    parts = {k: math.floor(n * v) for k, v in shares.items()}
    for k in sorted(parts, key=lambda z: parts[z] - n * shares[z])[: n - sum(parts.values())]:
        parts[k] += 1
    assert sum(parts.values()) == n and min(parts.values()) >= 0
    return {k: v / 100 for k, v in parts.items()}


def factor(i, h, z):
    if i in range(1, 7):
        return [1, 0.90, 0.95, 1.05, 1.10, 1.15, 1.25][i]
    cond = {
        7: (6 <= h < 10, 1.12),
        8: (18 <= h < 22, 1.15),
        9: (h < 6, 1.10),
        10: (12 <= h < 18, 1.20),
        11: (6 <= h < 9 or 17 <= h < 22, 1.12),
        13: (z == "MAR" and 8 <= h < 18, 1.20),
        14: (z in ("EGE", "AKD") and 12 <= h < 20, 1.20),
        15: (z in ("DOG", "GDO") and 17 <= h < 23, 1.25),
        16: (z in ("KAR", "ICA") and 6 <= h < 10, 1.20),
        21: (12 <= h < 21, 1.15),
        23: (h == 19, 1.35),
        24: (h < 6, 0.9),
    }
    yes, x = cond.get(i, (False, 1))
    return x if yes else 1


def profile(i, obs, shares):
    out = []
    regions = []
    for h, b in enumerate(obs):
        gross = b["consumption_mw"]
        if i == 12:
            if 18 <= h < 22:
                gross -= round(0.1 * gross, 2)
            if 1 <= h < 5:
                gross += round(0.1 * obs[h + 17]["consumption_mw"], 2)
        weights = {z: s * factor(i, h, z) for z, s in shares.items()}
        target = round(gross * sum(weights.values()), 2)
        fractions = {z: x / sum(weights.values()) for z, x in weights.items()}
        local = allocated(target, fractions)
        fixed = {k: b[k] for k in FIXED}
        if i == 17:
            fixed["wind"] *= 0.50
        if i == 18:
            fixed["sun"] *= 0.40
        if i in (19, 21):
            for k in ("dammed_hydro", "river"):
                fixed[k] *= 0.70
        if i == 20 or (i == 24 and h < 6):
            fixed["wind"] *= 1.30
        fixed = {k: round(v, 2) for k, v in fixed.items()}
        ie = b["import_export"]
        other = round(sum(fixed.values()), 2)
        thermal = round(target - other - ie, 2)
        if thermal < 0:
            raise ValueError("Negative net load needs an explicit curtailment policy")
        loads = allocated(thermal, fractions)
        for z in shares:
            regions.append(
                dict(hour=h, region_code=z, gross_demand_mw=local[z], demand_mw=loads[z])
            )
        out.append(
            dict(
                hour=h,
                required_mw=target,
                **fixed,
                net_import_mw=ie,
                nonthermal_mw=other,
                thermal_required_mw=thermal,
            )
        )
    return out, regions


def fleet(folder, bc, base, n):
    times = n // 35
    pp = []
    ss = []
    for p in base:
        for j in range(times):
            name = p["plant_id"] + (f"_{j:02}" if j else "")
            r = {"plant_id": name, "region_code": p["region_code"]}
            for k in ("p_min_mw", "p_max_mw", "ramp_up_mw_per_h", "ramp_down_mw_per_h"):
                r[k] = round(p[k] / times, 10)
            r["cost_per_mwh"] = p["cost_per_mwh"]
            pp.append(r)
            ss.append(
                dict(plant_id=name, parent_id=p["plant_id"], fuel=p["fuel"], fraction=1 / times)
            )
    assert (
        len(set(p["plant_id"] for p in pp)) == n
        and abs(sum(p["p_max_mw"] for p in pp) - 36449) < 1e-5
    )
    write(folder / "plants.csv", pp)
    write(folder / "mapping.csv", ss)
    write(folder / "regions.csv", [dict(region_code=z, region_name=name) for z, name in bc.REGIONS])
    return pp, ss


def states(pp, ss, initial, n, offline):
    rr = []
    for p, m in zip(pp, ss):
        z = m["parent_id"]
        on = not (offline and z == "MAR_GAS_A")
        start = round(initial[z] / (n // 35), 10) if on else 0
        rr.append(
            dict(
                plant_id=p["plant_id"],
                initial_output_mw=min(start, p["p_max_mw"]),
                available=int(on),
            )
        )
    return rr


def run(case, api, model, solver, state):
    regs, plants = api.system_data()
    totals, regional, gross = api.read_demand((case / "demand.csv").read_bytes(), regs)
    inputs = api.read_plants(state.read_bytes(), plants)
    review = api.prepare_review(
        SimpleNamespace(initial_outputs=[], scenario=None),
        inputs,
        regs,
        totals,
        regional,
        gross=gross,
    )
    pi = review["planning_input"]
    pi.update(mode="strict")
    lp = model.build_model(pi)
    sol = solver.solve(lp)
    strict = sol["status"]
    if strict == "infeasible":
        pi.update(mode="flexible", voll_per_mwh=VOLL)
        lp = model.build_model(pi)
        sol = solver.solve(lp)
    if sol["status"] == "optimal":
        assert sol["verification"]["verified"]
    elif sol["status"] != "infeasible":
        raise ValueError(sol["status"])
    return strict, sol, len(lp.c)


def main(repo, root, sizes):
    if not __debug__:
        raise RuntimeError("Run without -O")
    if root.exists():
        raise FileExistsError(root)
    sys.path.insert(0, str(repo.resolve()))
    import fleet as bc

    from backend import api, model, solver

    assert Path(api.__file__).resolve().parent == repo / "backend"
    api.CURRENCY = "TRY"
    base = bc.build_plants()
    shares = bc.region_demand_shares()
    fleets = {n: fleet(root / "systems" / str(n), bc, base, n) for n in sizes}
    summary = []
    hourly = []
    reg_all = []
    audit = []
    scale = []
    warnings = []
    for day in DAYS:
        source = HERE / "raw" / day
        gen = raw(source / "generation.csv")
        cons = raw(source / "consumption.csv")
        ptf = raw(source / "ptf.csv")
        initial, notes = bc.initial_outputs(gen[0], base)
        warnings.extend(dict(day=day, warning=x) for x in notes)
        obs = []
        for h, g in enumerate(gen):
            c = cons[h]["consumption_mw"]
            assert all(g[k] >= 0 for k in THERMAL + FIXED) and c > 0
            t = round(sum(g[k] for k in THERMAL), 2)
            domestic = round(t + sum(g[k] for k in FIXED), 2)
            assert abs(domestic + g["import_export"] - g["total"]) < 0.011
            row = dict(
                date=day,
                hour=h,
                consumption_mw=c,
                **{k: g[k] for k in THERMAL + FIXED},
                thermal_recorded_mw=t,
                domestic_generation_mw=domestic,
                import_export=g["import_export"],
                recorded_supply_mw=g["total"],
                source_gap_mw=round(c - g["total"], 2),
                ptf_try_per_mwh=ptf[h]["ptf_try_per_mwh"],
            )
            audit.append(row)
            obs.append(row)
        for i, label in enumerate(PROFILES):
            key = day[5:].replace("-", "") + f"_S{i:02}"
            folder = root / "cases" / key
            load, regions = profile(i, obs, shares)
            write(
                folder / "demand.csv",
                [
                    {k: r[k] for k in ("hour", "region_code", "demand_mw", "gross_demand_mw")}
                    for r in regions
                ],
            )
            write(
                folder / "consumption.csv",
                [dict(hour=r["hour"], consumption_mw=r["required_mw"]) for r in load],
            )
            write(
                folder / "supply_inputs.csv",
                [
                    {k: v for k, v in r.items() if k not in ("required_mw", "thermal_required_mw")}
                    for r in load
                ],
            )
            reg_all.extend([dict(case_id=key, **r) for r in regions])
            for n in sizes:
                pp, ss = fleets[n]
                state = folder / ("plant_state.csv" if n == 35 else f"plant_state_{n}.csv")
                write(state, states(pp, ss, initial, n, i == 22))
            api.SYSTEM_DATA = root / "systems" / "35"
            strict, sol, nvars = run(folder, api, model, solver, folder / "plant_state.csv")
            ok = sol["status"] == "optimal"
            capacity = sum(p["p_max_mw"] for p in base if i != 22 or p["plant_id"] != "MAR_GAS_A")
            totals = defaultdict(float)
            if ok:
                write(
                    folder / "dispatch.csv",
                    [
                        {k: g[k] for k in ("hour", "region_code", "plant_id", "output_mw")}
                        for g in sol["generation"]
                    ],
                )
                for r in sol["generation"]:
                    fuel = r["plant_id"].split("_")[1]
                    totals[r["hour"], fuel] += r["output_mw"]
            loss = {r["hour"]: r["unserved_mw"] for r in sol.get("unserved", [])}
            prices = {r["hour"]: r["price_per_mwh"] for r in sol.get("prices", [])}
            rows = []
            for h, r in enumerate(load):
                values = [round(totals[h, k], 3) for k in ["GAS", "ICOAL", "LIG"]]
                thermal = round(sum(values), 3)
                domestic = round(thermal + r["nonthermal_mw"], 3)
                supply = round(domestic + r["net_import_mw"], 3)
                unmet = loss.get(h, 0)
                if ok:
                    assert abs(r["required_mw"] - supply - unmet) < 0.003
                if not i:
                    assert (
                        abs(
                            r["thermal_required_mw"]
                            - obs[h]["thermal_recorded_mw"]
                            - obs[h]["source_gap_mw"]
                        )
                        < 0.011
                    )
                inputs = dict(
                    case_id=key, date=day, profile=f"S{i:02}", **r, available_thermal_mw=capacity
                )
                result = dict(
                    price_try_per_mwh=prices.get(h),
                    gas_group_mw=values[0],
                    import_coal_mw=values[1],
                    lignite_group_mw=values[2],
                    planned_thermal_mw=thermal,
                    planned_domestic_mw=domestic,
                    planned_supply_mw=supply,
                    unserved_mw=unmet,
                    served_mw=round(r["required_mw"] - unmet, 3),
                )
                rows.append(dict(**inputs, **{k: v if ok else None for k, v in result.items()}))
            hourly.extend(rows)
            write(folder / "balance.csv", rows)

            def energy(col):
                return round(sum(r[col] for r in rows), 3) if rows[0][col] is not None else None

            meta = dict(
                case_id=key,
                base_date=day,
                profile=f"S{i:02}",
                label=label,
                synthetic_shock=int(i != 0),
                strict=strict,
                mode=sol["mode"],
                status=sol["status"],
                required_mwh=energy("required_mw"),
                thermal_required_mwh=energy("thermal_required_mw"),
                nonthermal_mwh=energy("nonthermal_mw"),
                net_import_mwh=energy("net_import_mw"),
                planned_thermal_mwh=energy("planned_thermal_mw"),
                planned_domestic_mwh=energy("planned_domestic_mw"),
                planned_supply_mwh=energy("planned_supply_mw"),
                served_mwh=energy("served_mw"),
                unserved_mwh=energy("unserved_mw"),
                peak_gross_mw=max(r["required_mw"] for r in rows),
                peak_thermal_mw=max(r["thermal_required_mw"] for r in rows),
                available_thermal_mw=capacity,
                shortfall_hours=len(loss) if ok else None,
                cost_with_penalty_try=sol.get("summary", {}).get("total_cost"),
                verification=sol.get("verification", {}).get("verified"),
                solver=sol["solver"]["name"],
            )
            summary.append(meta)
            for n in sizes:
                if n == 35:
                    s0, s, v = strict, sol, nvars
                else:
                    api.SYSTEM_DATA = root / "systems" / str(n)
                    s0, s, v = run(folder, api, model, solver, folder / f"plant_state_{n}.csv")
                assert s0 == strict and s["status"] == sol["status"]
                if ok:
                    assert abs(s["summary"]["total_cost"] - meta["cost_with_penalty_try"]) < 1
                    assert abs(s["summary"]["unserved_mwh"] - meta["unserved_mwh"]) < 0.01
                scale.append(
                    dict(
                        case_id=key,
                        n=n,
                        variables=v,
                        available_mw=capacity,
                        strict=s0,
                        status=s["status"],
                        mode=s["mode"],
                        objective_try=s.get("summary", {}).get("total_cost"),
                        unserved_mwh=s.get("summary", {}).get("unserved_mwh"),
                        verified=s.get("verification", {}).get("verified"),
                    )
                )
        print(day, "complete", flush=True)
    assert (
        len(hourly) == 2400 and len(reg_all) == 16800 and len(summary) == 100 and len(audit) == 96
    )
    write(root / "observed.csv", audit)
    write(root / "hourly.csv", hourly)
    write(root / "regional.csv", reg_all)
    write(root / "summary.csv", summary)
    write(root / "scaling.csv", scale)
    if warnings:
        write(root / "warnings.csv", warnings)
    from cases import compact

    compact(root)
    print(Counter((r["strict"], r["status"]) for r in summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=HERE.parents[1])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--small", action="store_true")
    args = p.parse_args()
    main(args.repo.resolve(), args.out.resolve(), [35] if args.small else [35, 350, 1050])
