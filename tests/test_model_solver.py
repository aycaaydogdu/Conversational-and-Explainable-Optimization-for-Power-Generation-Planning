"""Tests for model.py, solver.py and scenarios.py.  Run with:  python -m pytest -q

Small cases are worked out by hand, so we know the right answer before solving.
"""
import json

import pytest
from conftest import plant, tiny

from model import PlanningInputError, build_model
from scenarios import ScenarioError, build_scenario
from solver import solve


def price(res, node, hour):
    return next(p["price_per_mwh"] for p in res["prices"] if p["node"] == node and p["hour"] == hour)


def output(res, pid, hour):
    return next(g["output_mw"] for g in res["generation"] if g["plant_id"] == pid and g["hour"] == hour)


# ---------------------------------------------------------------- hand-checked cases
def test_two_regions_congested_line():
    # Here we check the textbook case: cheap A (10) exports to B over a 30 MW line,
    # B's expensive plant (50) covers the rest. Prices 10 and 50, line value 40.
    pi = tiny({0: {"A": 0, "B": 60}}, [plant("GA", "A", 10, 100, 30), plant("GB", "B", 50, 100, 30)],
              lines=[{"line_id": "A-B", "from_region": "A", "to_region": "B", "capacity_mw": 30}])
    res = solve(build_model(pi))
    assert output(res, "GA", 0) == pytest.approx(30) and output(res, "GB", 0) == pytest.approx(30)
    assert price(res, "A", 0) == pytest.approx(10) and price(res, "B", 0) == pytest.approx(50)
    assert res["flows"][0]["congested"] and res["flows"][0]["shadow_price"] == pytest.approx(40)


def test_without_lines_the_system_is_one_node():
    # Same data, no lines: the cheap plant serves everything at one system price
    pi = tiny({0: {"A": 0, "B": 60}}, [plant("GA", "A", 10, 100, 30), plant("GB", "B", 50, 100, 30)])
    res = solve(build_model(pi))
    assert res["network"] == "system"
    assert output(res, "GA", 0) == pytest.approx(60) and price(res, "SYSTEM", 0) == pytest.approx(10)


def test_ramp_forces_expensive_plant():
    # Demand jumps 50 -> 100; the cheap plant can add only 20 MW/h, so the peaker
    # covers 30 MW in hour 1 and sets the price there.
    pi = tiny({0: {"A": 50}, 1: {"A": 100}},
              [plant("CHEAP", "A", 10, 200, 50, ramp=20), plant("PEAK", "A", 80, 200, 0)])
    res = solve(build_model(pi))
    assert output(res, "CHEAP", 1) == pytest.approx(70) and output(res, "PEAK", 1) == pytest.approx(30)
    assert price(res, "SYSTEM", 1) == pytest.approx(80)
    assert any(r["plant_id"] == "CHEAP" and r["hour"] == 1 and r["side"] == "up"
               for r in res["binding_ramps"])


def test_strict_infeasible_and_flexible_diagnosis():
    # 120 MW demand, 100 MW capacity: strict has no solution, flexible shows 20 MW unserved
    plants = [plant("G", "A", 10, 100, 100)]
    res = solve(build_model(tiny({0: {"A": 120}}, plants, mode="strict")))
    assert res["status"] == "infeasible" and "hint" in res
    res = solve(build_model(tiny({0: {"A": 120}}, plants)))
    assert res["summary"]["unserved_mwh"] == pytest.approx(20)
    assert any("above available capacity" in w for w in res["warnings"])


# ---------------------------------------------------------------- example data
@pytest.mark.parametrize("fixture", ["pi_system", "pi_regional"])
def test_example_data_is_verified(fixture, request):
    pi = request.getfixturevalue(fixture)
    res = solve(build_model(pi))
    assert res["status"] == "optimal" and res["verification"]["verified"]
    assert res["summary"]["unserved_mwh"] == 0
    json.dumps(res)  # api.py can send it as JSON


@pytest.mark.parametrize("hour", [0, 10, 18])
def test_price_is_cost_of_one_more_mw(pi_system, hour):
    # A price lies between the cost of serving 1 MW less and 1 MW more
    base = solve(build_model(pi_system))
    lam = price(base, "SYSTEM", hour)
    pi_system["demand_mw_by_hour"][hour] += 1
    up = solve(build_model(pi_system))["summary"]["total_cost"]
    pi_system["demand_mw_by_hour"][hour] -= 2
    down = solve(build_model(pi_system))["summary"]["total_cost"]
    z = base["summary"]["total_cost"]
    assert z - down - 1e-6 <= lam <= up - z + 1e-6


def test_json_style_hour_keys_are_accepted(pi_system):
    # JSON turns int keys into strings; the model must still work
    pi = json.loads(json.dumps(pi_system))
    assert solve(build_model(pi))["status"] == "optimal"


def test_bad_input_has_clear_message(pi_system):
    del pi_system["plants"][0]["cost_per_mwh"]
    with pytest.raises(PlanningInputError, match="P01 is missing"):
        build_model(pi_system)


# ---------------------------------------------------------------- scenarios
def test_evening_demand_scenario(pi_system):
    base = solve(build_model(pi_system))
    req = {"name": "Evening +10%", "changes": [{"type": "demand_change", "percent": 10,
                                                "hours": [17, 18, 19]}]}
    new = build_scenario(pi_system, req)
    assert pi_system["demand_mw_by_hour"][18] == 760          # base input untouched
    assert new["demand_mw_by_hour"][18] == pytest.approx(836)
    assert sum(new["demand_mw_by_region_by_hour"][18].values()) == pytest.approx(836)
    res = solve(build_model(new))
    assert res["summary"]["total_cost"] > base["summary"]["total_cost"]


def test_regional_demand_keeps_totals_consistent(pi_regional):
    new = build_scenario(pi_regional, {"type": "demand_change", "percent": 20, "regions": ["MAR"]})
    for t in new["hours"]:
        assert new["demand_mw_by_hour"][t] == pytest.approx(sum(new["demand_mw_by_region_by_hour"][t].values()))
    assert solve(build_model(new))["verification"]["verified"]


def test_why_not_counterfactual(pi_system):
    # Forcing the expensive gas plant up at hour 10 must cost more than the base plan
    base = solve(build_model(pi_system))
    assert output(base, "P07", 10) < 60
    res = solve(build_model(build_scenario(
        pi_system, {"type": "force_output", "plant_id": "P07", "hours": [10], "min_mw": 60})))
    assert output(res, "P07", 10) == pytest.approx(60)
    assert res["summary"]["total_cost"] > base["summary"]["total_cost"]


def test_outage_and_unknown_change(pi_system):
    res = solve(build_model(build_scenario(pi_system, {"type": "plant_outage", "plant_id": "P03"})))
    assert all(g["output_mw"] == 0 for g in res["generation"] if g["plant_id"] == "P03")
    with pytest.raises(ScenarioError, match="Unknown change type"):
        build_scenario(pi_system, {"type": "make_it_cheaper"})
