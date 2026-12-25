"""Tests for the daily energy limit (reservoir / water value) and the price explanation.

    pytest tests/test_hydro_and_price_setters.py

Small hand-made systems: every expected number can be checked on paper.
"""
import copy
import json

import pytest

from model import PlanningInputError, build_model
from solver import solve

HOURS = [0, 1, 2, 3]
DEMAND = {0: 100, 1: 150, 2: 200, 3: 120}


def unit(pid, p_max, cost, p_min=0, ramp=500, initial=0):
    return {"plant_id": pid, "region_code": "A", "p_min_mw": p_min, "p_max_mw": p_max,
            "ramp_up_mw_per_h": ramp, "ramp_down_mw_per_h": ramp, "cost_per_mwh": cost,
            "available": True, "initial_output_mw": initial}


def system(**extra):
    pi = {"hours": HOURS, "demand_mw_by_hour": dict(DEMAND),
          "demand_mw_by_region_by_hour": {t: {"A": d} for t, d in DEMAND.items()},
          "plants": [unit("CHEAP", 120, 1000, initial=50), unit("PEAK", 200, 3000),
                     unit("HYD", 60, 0)],
          "mode": "strict"}
    pi.update(extra)
    return pi


WATER = [{"limit_id": "RES", "plant_ids": ["HYD"], "energy_mwh": 100}]


def output(res, pid):
    return {g["hour"]: g["output_mw"] for g in res["generation"] if g["plant_id"] == pid}


# ---------------------------------------------------------------- energy limit
def test_water_goes_to_the_most_expensive_hour_first():
    res = solve(build_model(system(energy_limits=WATER)))
    assert res["status"] == "optimal" and res["verification"]["verified"]
    hyd = output(res, "HYD")
    assert sum(hyd.values()) == pytest.approx(100)
    assert hyd[2] == pytest.approx(60)              # the only hour where PEAK (3000) would run
    e = res["energy_limits"][0]
    assert e["binding"] and e["used_mwh"] == pytest.approx(100)
    # the last MWh of water replaces CHEAP, so it is worth CHEAP's cost
    assert e["value_per_mwh"] == pytest.approx(1000)
    json.dumps(res)


def test_more_water_lowers_cost_by_its_value():
    base = solve(build_model(system(energy_limits=WATER)))
    more = copy.deepcopy(WATER); more[0]["energy_mwh"] = 101
    plus = solve(build_model(system(energy_limits=more)))
    saved = base["summary"]["total_cost"] - plus["summary"]["total_cost"]
    assert saved == pytest.approx(base["energy_limits"][0]["value_per_mwh"])


def test_max_sense_may_leave_water_unused():
    limit = [{"limit_id": "RES", "plant_ids": ["HYD"], "energy_mwh": 1000, "sense": "max"}]
    res = solve(build_model(system(energy_limits=limit)))
    e = res["energy_limits"][0]
    assert e["used_mwh"] == pytest.approx(240)      # 60 MW x 4 h is all it can do
    assert not e["binding"] and e["value_per_mwh"] == pytest.approx(0)


def test_without_limit_nothing_changes():
    a = solve(build_model(system()))
    b = solve(build_model(system(energy_limits=[])))
    assert a["summary"]["total_cost"] == b["summary"]["total_cost"]
    assert a["energy_limits"] == []


@pytest.mark.parametrize("bad, match", [
    ([{"limit_id": "R", "plant_ids": ["NOPE"], "energy_mwh": 10}], "unknown"),
    ([{"limit_id": "R", "plant_ids": ["HYD"], "energy_mwh": -1}], "0 or more"),
    ([{"limit_id": "R", "plant_ids": ["HYD"], "energy_mwh": 1, "sense": "min"}], "sense"),
    ([{"plant_ids": ["HYD"], "energy_mwh": 1}], "limit_id"),
    (WATER + WATER, "not unique"),
])
def test_bad_energy_limits_are_refused(bad, match):
    with pytest.raises(PlanningInputError, match=match):
        build_model(system(energy_limits=bad))


def test_too_much_water_is_a_warning():
    limit = [{"limit_id": "RES", "plant_ids": ["HYD"], "energy_mwh": 500}]
    lp = build_model(system(energy_limits=limit, mode="flexible"))
    assert any("more than its plants can produce" in w for w in lp.warnings)


# ---------------------------------------------------------------- price setters
def setter(res, hour):
    return next(s for s in res["price_setters"] if s["hour"] == hour)


def test_marginal_plant_sets_the_price():
    res = solve(build_model(system()))
    s = setter(res, 2)                               # 200 MW: CHEAP full, HYD full, PEAK marginal
    assert s["reason"] == "marginal_plant" and s["plant_ids"] == ["PEAK"]
    assert s["price_per_mwh"] == pytest.approx(3000)
    assert all(x["reason"] == "marginal_plant" for x in res["price_setters"])


def test_reservoir_sets_the_price_through_its_water_value():
    # one cheap thermal unit too small, hydro marginal in two hours: price = water value
    pi = system(energy_limits=[{"limit_id": "RES", "plant_ids": ["HYD"], "energy_mwh": 150}])
    pi["plants"][2]["p_max_mw"] = 100
    res = solve(build_model(pi))
    wv = res["energy_limits"][0]["value_per_mwh"]
    hydro_hours = [s for s in res["price_setters"] if "HYD" in s["plant_ids"]]
    assert hydro_hours
    for s in hydro_hours:
        assert s["price_per_mwh"] == pytest.approx(wv)


def test_ramp_limit_explains_a_price_no_plant_has():
    # SLOW cannot come down fast enough after the peak, so in hour 2 one more MW of demand
    # would SAVE money (PEAK could stay lower in hour 1): a negative price no plant has
    pi = system()
    pi["plants"] = [unit("SLOW", 300, 1000, ramp=10, initial=80), unit("PEAK", 300, 3000)]
    pi["demand_mw_by_hour"] = {0: 100, 1: 140, 2: 60, 3: 60}
    pi["demand_mw_by_region_by_hour"] = {t: {"A": d} for t, d in pi["demand_mw_by_hour"].items()}
    res = solve(build_model(pi))
    s = setter(res, 2)
    assert s["reason"] == "ramp_limited" and "SLOW" in s["plant_ids"]
    assert s["price_per_mwh"] < 0
    assert setter(res, 1)["reason"] == "marginal_plant"


def test_unserved_hour_is_explained():
    pi = system(mode="flexible")
    pi["plants"] = [unit("CHEAP", 120, 1000, initial=50)]
    res = solve(build_model(pi))
    s = setter(res, 2)                               # 200 MW demand, 120 MW plant
    assert s["reason"] == "unserved" and s["price_per_mwh"] == pytest.approx(25000)
