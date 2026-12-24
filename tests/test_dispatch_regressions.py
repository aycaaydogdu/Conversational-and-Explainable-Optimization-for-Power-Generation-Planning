"""Regression cases for counterfactuals, residual demand and authorised repairs."""
import json

import pytest
from fastapi.testclient import TestClient

from backend import api, clarify
from backend.model import build_model
from backend.scenarios import ScenarioError, build_scenario
from backend.solver import solve
from conftest import plant, tiny


@pytest.mark.parametrize("available,minimum", [(True, 300), (False, 20)])
def test_impossible_minimum_stays_infeasible(available, minimum):
    pi = tiny({0: {"A": 200}}, [plant("G", "A", 10, 180, 0, available=available),
                                plant("B", "A", 20, 250, 0)], mode="strict")
    alt = build_scenario(pi, {"type": "force_output", "plant_id": "G", "min_mw": minimum})
    result = solve(build_model(alt))
    assert result["status"] == "infeasible"
    assert any("exceeds available capacity" in msg for msg in result["warnings"])
    assert solve(build_model(pi))["status"] == "optimal"


@pytest.mark.parametrize("net,loss", [(60, 0), (120, 20), (100.001, .001)])
def test_cheap_penalty_cannot_buy_avoidable_shortfall(net, loss):
    pi = tiny({0: {"A": net}}, [plant("G", "A", 1000, 100, 0)])
    pi["voll_per_mwh"] = 1
    result = solve(build_model(pi))
    assert result["verification"]["verified"]
    assert result["summary"]["unserved_mwh"] == pytest.approx(loss)
    assert result["summary"]["total_cost"] == pytest.approx(round(min(net, 100) * 1000 + loss, 2))


@pytest.mark.parametrize("hour,expected", [(17, "infeasible"), (18, "optimal"), (19, "infeasible")])
def test_only_confirmed_hours_allow_shortfall(hour, expected):
    pi = tiny({h: {"A": 120 if h == hour else 80} for h in range(24)},
              [plant("G", "A", 10, 100, 0)])
    scenario = dict(kind="repair", start_hour=18, end_hour_exclusive=19,
                    shortfall_penalty_per_mwh=1)
    result = api.execute({"planning_input": pi, "scenario_request": scenario})["baseline"]
    assert result["status"] == expected
    if expected == "optimal":
        assert result["unserved"] == [{"node": "SYSTEM", "hour": 18, "unserved_mw": 20}]


@pytest.mark.parametrize("reverse", [True, False])
def test_no_fictitious_energy_delta_when_one_plan_is_infeasible(reverse):
    sides = [{"status": "infeasible"}, {"status": "optimal", "summary": {
        "total_cost": 1000, "energy_mwh_by_plant": {"A": 50}}}]
    if reverse:
        sides.reverse()
    comparison = api.compare_results(*sides)
    assert comparison["cost_difference"] is None
    assert comparison["energy_mwh_difference_by_plant"] == {}


def test_regional_gross_change_preserves_fixed_supply_and_base():
    pi = tiny({0: {"A": 30, "B": 40}}, [])
    pi["gross_demand_mw_by_region_by_hour"] = {"0": {"A": 100, "B": 60}}
    change = dict(type="demand_change", percent=10, regions=["A"])
    alt = build_scenario(json.loads(json.dumps(pi)), change)
    assert alt["demand_mw_by_region_by_hour"][0] == {"A": 40, "B": 40}
    assert alt["gross_demand_mw_by_region_by_hour"][0]["A"] == 110
    assert alt["demand_mw_by_hour"][0] == 80
    assert pi["demand_mw_by_hour"][0] == 70
    with pytest.raises(ScenarioError, match="Surplus"):
        build_scenario(pi, dict(change, percent=-50))


@pytest.mark.parametrize("gross,expected", [(False, "optimal"), (True, "infeasible")])
def test_gross_column_survives_review_and_changes_peak(monkeypatch, tmp_path, gross, expected):
    # 8 December at 18:00. A 15% increase in 53,855.26 MW exceeds thermal
    # capacity. The old three-column input scales only 29,471.84 MW.
    (tmp_path / "regions.csv").write_text("region_code,region_name\nA,Area\n")
    (tmp_path / "plants.csv").write_text(
        "plant_id,region_code,p_min_mw,p_max_mw,ramp_up_mw_per_h,ramp_down_mw_per_h,cost_per_mwh\n"
        "G,A,0,36449,36449,36449,10\n")
    monkeypatch.setattr(api, "SYSTEM_DATA", tmp_path)

    async def decision(*args):
        return clarify.Clarification(status="ready", message="OK", initial_outputs=[],
            scenario=clarify.ScenarioRequest(kind="what_if", start_hour=18, end_hour_exclusive=19,
                region_code=None, demand_change_percent=15, plant_id=None,
                minimum_output_mw=None, shortfall_penalty_per_mwh=None))

    monkeypatch.setattr(api, "clarify", decision)
    header = "hour,region_code,demand_mw" + (",gross_demand_mw" if gross else "")
    rows = [f"{h},A,29471.84" + (",53855.26" if gross else "") for h in range(24)]
    with TestClient(api.app) as client:
        review = client.post("/dispatch", data={"message": "What if +15%?"}, files={
            "demand": ("demand.csv", "\n".join([header, *rows])),
            "plant_state": ("plant_state.csv", "plant_id,initial_output_mw,available\nG,0,1\n")})
        assert review.status_code == 200
        result = client.post("/dispatch/solve", json={"review_token": review.json()["review_token"]})
        assert result.status_code == 200
        assert result.json()["baseline"]["status"] == "optimal"
        assert result.json()["alternative"]["status"] == expected


@pytest.mark.parametrize("load,penalty,expected", [
    (60, 1, 10), (120, 1, 1), (120, 25000, 25000),
])
def test_flexible_price_includes_change_in_minimum_shortfall(load, penalty, expected):
    def run(demand):
        pi = tiny({0: {"A": demand}}, [plant("G", "A", 10, 100, 0)])
        pi["voll_per_mwh"] = penalty
        return solve(build_model(pi))

    base, extra = run(load), run(load + 1)
    assert base["verification"]["verified"] and extra["verification"]["verified"]
    price = base["prices"][0]["price_per_mwh"]
    assert price == pytest.approx(expected)
    assert price == pytest.approx(extra["summary"]["total_cost"] - base["summary"]["total_cost"])


def test_extra_load_can_reduce_previous_shortfall_through_ramp_down():
    def run(second):
        pi = tiny({0: {"A": 80}, 1: {"A": second}}, [plant("G", "A", 10, 100, 40, ramp=10)])
        return solve(build_model(pi))

    base, extra = run(30), run(31)
    assert base["summary"]["unserved_mwh"] - extra["summary"]["unserved_mwh"] == 1
    price = base["prices"][1]["price_per_mwh"]
    assert price == pytest.approx(2 * 10 - 25000)
    assert price == pytest.approx(extra["summary"]["total_cost"] - base["summary"]["total_cost"])
