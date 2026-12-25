"""Check exported tables without backend dependencies or network access."""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from cases import Inputs

if not __debug__:
    raise RuntimeError("Run without -O")
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data"


def read(name):
    with (D / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def index(rows, key):
    result = {r[key]: r for r in rows}
    assert len(result) == len(rows)
    return result


def close(a, b, eps=0.004):
    assert abs(float(a) - float(b)) < eps, (a, b)


def group(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["case_id"]].append(r)
    return d


def total(rows, k):
    return sum(float(r[k]) for r in rows)


observed = read("observed.csv")
obs = {(r["date"], int(r["hour"])): r for r in observed}
assert len(obs) == len(observed) == 96
other = "wind sun dammed_hydro river geothermal biomass waste_heat".split()
fuels = "natural_gas lng fuel_oil naphtha import_coal lignite black_coal asphaltite_coal".split()
for r in observed:
    close(sum(float(r[k]) for k in fuels), r["thermal_recorded_mw"])
    close(sum(float(r[k]) for k in fuels + other), r["domestic_generation_mw"])
    close(
        float(r["domestic_generation_mw"]) + float(r["import_export"]),
        r["recorded_supply_mw"],
        0.011,
    )
    close(float(r["consumption_mw"]) - float(r["recorded_supply_mw"]), r["source_gap_mw"])
summary = index(read("summary.csv"), "case_id")
hrs, reg, sc = [group(read(k + ".csv")) for k in ["hourly", "regional", "scaling"]]
assert len(summary) == 100 and summary.keys() == hrs.keys() == reg.keys() == sc.keys()
sizes = sorted(int(x["n"]) for x in sc["1206_S00"])
assert sizes in ([35], [35, 350, 1050])
plants = {}
parent = {}
for n in sizes:
    plants[n] = index(read(f"systems/{n}/plants.csv"), "plant_id")
    parent[n] = {r["plant_id"]: r["parent_id"] for r in read(f"systems/{n}/mapping.csv")}
    assert len(plants[n]) == n and plants[n].keys() == parent[n].keys()
    for name, ref in plants[35].items():
        children = [plants[n][pid] for pid, z in parent[n].items() if z == name]
        assert len(children) == n // 35
        for k in ["p_min_mw", "p_max_mw", "ramp_up_mw_per_h", "ramp_down_mw_per_h"]:
            close(total(children, k), ref[k], 0.00001)
        assert all(
            p["region_code"] == ref["region_code"] and p["cost_per_mwh"] == ref["cost_per_mwh"]
            for p in children
        )
counts = Counter()
inputs = Inputs(D)
outputs = group(read("dispatch_mw.csv"))
assert set(outputs) == {key for key, r in summary.items() if r["status"] == "optimal"}
for case, s in summary.items():
    assert s["profile"] == case[5:] and case[:4] == s["base_date"][5:].replace("-", "")
    h = hrs[case]
    folder = Path("cases") / case
    assert len(h) == 24 and [int(x["hour"]) for x in h] == list(range(24))
    if (D / folder).exists():
        assert h == read(folder / "balance.csv")
    assert len(reg[case]) == 168
    assert sorted(int(t["n"]) for t in sc[case]) == sizes
    solved = s["status"] == "optimal"
    counts[s["strict"], s["status"]] += 1
    starts = {}
    for t in sc[case]:
        n = int(t["n"])
        assert t["status"] == s["status"] and t["strict"] == s["strict"]
        if solved:
            assert t["verified"] == "True"
            close(t["objective_try"], s["cost_with_penalty_try"], 1)
            close(t["unserved_mwh"], s["unserved_mwh"], 0.01)
        state = index(inputs.pair(case, n)[1], "plant_id")
        if (D / folder).exists():
            assert state == index(
                read(folder / ("plant_state.csv" if n == 35 else f"plant_state_{n}.csv")),
                "plant_id",
            )
        assert state.keys() == plants[n].keys()
        active = 0
        init = defaultdict(float)
        for pid, v in state.items():
            base = parent[n][pid]
            assert int(v["available"]) == int(not (s["profile"] == "S22" and base == "MAR_GAS_A"))
            active += int(v["available"]) * float(plants[n][pid]["p_max_mw"])
            init[base] += float(v["initial_output_mw"])
        close(active, s["available_thermal_mw"])
        if n == 35:
            starts = dict(init)
        for pid, val in init.items():
            close(val, starts[pid], 0.00001)
    dispatch = defaultdict(float)
    if solved:
        rows = outputs[case]
        assert [int(t["hour"]) for t in rows] == list(range(24))
        previous = starts.copy()
        cost = 0
        for t in rows:
            assert set(t) == set(plants[35]) | {"case_id", "hour"}
            for pid, p in plants[35].items():
                mw = float(t[pid])
                assert -0.001 <= mw <= float(p["p_max_mw"]) + 0.001
                assert (
                    -float(p["ramp_down_mw_per_h"]) - 0.002
                    <= mw - previous[pid]
                    <= float(p["ramp_up_mw_per_h"]) + 0.002
                )
                if s["profile"] == "S22" and pid == "MAR_GAS_A":
                    close(mw, 0)
                previous[pid] = mw
                cost += mw * float(p["cost_per_mwh"])
                dispatch[int(t["hour"])] += mw
        close(cost + 25000 * float(s["unserved_mwh"]), s["cost_with_penalty_try"], 0.02)
        assert int(s["shortfall_hours"]) == sum(float(x["unserved_mw"]) > 0 for x in h)
        assert (s["strict"] == "optimal") == (float(s["unserved_mwh"]) == 0)
    else:
        assert not (folder / "dispatch.csv").exists()
        floor = sum(
            max(0, starts[pid] - float(p["ramp_down_mw_per_h"])) for pid, p in plants[35].items()
        )
        assert floor > float(h[0]["thermal_required_mw"])
        print(
            case,
            "hour 0 minimum",
            round(floor, 2),
            "MW, required",
            h[0]["thermal_required_mw"],
            "MW",
        )
    if (D / folder).exists():
        assert inputs.pair(case)[0] == read(folder / "demand.csv")
        gross = index(read(folder / "consumption.csv"), "hour")
    for hour, r in enumerate(h):
        ob = obs[s["base_date"], hour]
        if s["profile"] == "S00":
            close(ob["consumption_mw"], r["required_mw"])
        if (D / folder).exists():
            close(gross[str(hour)]["consumption_mw"], r["required_mw"])
        local = [v for v in reg[case] if int(v["hour"]) == hour]
        assert len(set(t["region_code"] for t in local)) == 7
        close(total(local, "gross_demand_mw"), r["required_mw"])
        close(total(local, "demand_mw"), r["thermal_required_mw"])
        close(sum(float(r[k]) for k in other), r["nonthermal_mw"])
        close(
            float(r["thermal_required_mw"]) + float(r["nonthermal_mw"]) + float(r["net_import_mw"]),
            r["required_mw"],
        )
        if solved:
            close(dispatch[hour], r["planned_thermal_mw"])
            close(dispatch[hour] + float(r["nonthermal_mw"]), r["planned_domestic_mw"])
            close(float(r["planned_domestic_mw"]) + float(r["net_import_mw"]), r["served_mw"])
            close(float(r["served_mw"]) + float(r["unserved_mw"]), r["required_mw"])
        else:
            assert not r["planned_domestic_mw"] and not r["unserved_mw"]
    for k in (
        "required thermal_required nonthermal net_import planned_thermal planned_domestic planned_supply served unserved"
    ).split():
        if h[0][k + "_mw"] != "":
            close(total(h, k + "_mw"), s[k + "_mwh"])
        else:
            assert not s[k + "_mwh"]
    if s["profile"] == "S12":
        close(s["required_mwh"], summary[case[:4] + "_S00"]["required_mwh"])
print(
    "OK",
    len(observed),
    "observations,",
    len(summary),
    "cases,",
    sum(map(len, hrs.values())),
    "hours,",
    sum(map(len, reg.values())),
    "regional rows,",
    sum(map(len, sc.values())),
    "fleet comparisons",
)
print(dict(counts))
