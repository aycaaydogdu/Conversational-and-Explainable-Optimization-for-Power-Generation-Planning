"""Tests for scenarios.py and the model.py changes.

    python test_scenarios_extra.py        (or: pytest test_scenarios_extra.py)

Uses a small 3-region, 3-hour example and solves it with SciPy/HiGHS, so it does not
depend on solver.py.
"""
import copy

from scipy.optimize import Bounds, LinearConstraint, milp

from model import PlanningInputError, build_model
from scenarios import ScenarioError, build_scenario, changes_from_slots


def plant(pid, region, pmin, pmax, cost, init, ramp=1000, **extra):
    return dict(plant_id=pid, region_code=region, p_min_mw=pmin, p_max_mw=pmax,
                ramp_up_mw_per_h=ramp, ramp_down_mw_per_h=ramp, cost_per_mwh=cost,
                available=True, initial_output_mw=init, **extra)


H = [0, 1, 2]
DEM = {"MAR": 300.0, "EGE": 100.0, "ICA": 100.0}
BASE = {
    "hours": H, "interval_hours": 1, "currency": "TRY", "mode": "flexible",
    "demand_mw_by_hour": {t: sum(DEM.values()) for t in H},
    "demand_mw_by_region_by_hour": {t: dict(DEM) for t in H},
    "plants": [
        plant("EGE_LINY", "EGE", 50, 400, 900, 200),
        plant("EGE_RES", "EGE", 0, 100, 0, 50),
        plant("MAR_DGKC", "MAR", 0, 200, 2500, 100),
        plant("ICA_GT", "ICA", 0, 80, 3500, 40),
        dict(plant("MAR_COLD", "MAR", 50, 150, 3000, 0, ramp=60), available=False, cold_reserve=True),
    ],
    "lines": [
        dict(line_id="EGE-MAR", from_region="EGE", to_region="MAR", capacity_mw=150),
        dict(line_id="EGE-ICA", from_region="EGE", to_region="ICA", capacity_mw=100),
    ],
}


def solve(pi):
    lp = build_model(pi)
    r = milp(lp.c, constraints=LinearConstraint(lp.A, lp.row_lo, lp.row_hi),
             bounds=Bounds(lp.col_lo, lp.col_hi))
    return r, lp


def unserved(r, lp):
    return sum(r.x[j] for (g, _), j in lp.cols.items() if g == "u")


def p_of(pi, pid):
    return next(p for p in pi["plants"] if p["plant_id"] == pid)


def line_of(pi, lid):
    return next(l for l in pi["lines"] if l["line_id"] == lid)


# ---------------------------------------------------------------- new change types
def test_base_solves_and_is_untouched():
    before = copy.deepcopy(BASE)
    build_scenario(BASE, {"type": "plant_outage", "plant_id": "EGE_LINY"})
    assert BASE == before
    r, _ = solve(BASE)
    assert r.status == 0


def test_line_capacity_delta_add_and_remove():
    s = build_scenario(BASE, {"type": "line_capacity_delta", "line_id": "EGE-MAR", "delta_mw": 250})
    assert line_of(s, "EGE-MAR")["capacity_mw"] == 400
    s = build_scenario(BASE, {"type": "line_capacity_delta", "line_id": "EGE-MAR", "delta_mw": -50})
    assert line_of(s, "EGE-MAR")["capacity_mw"] == 100


def test_line_capacity_delta_below_zero_is_refused():
    try:
        build_scenario(BASE, {"type": "line_capacity_delta", "line_id": "EGE-MAR", "delta_mw": -200})
    except ScenarioError as e:
        assert "below 0" in str(e)
    else:
        raise AssertionError("expected ScenarioError")


def test_wider_line_lowers_cost():
    r0, _ = solve(BASE)
    r1, _ = solve(build_scenario(BASE, {"type": "line_capacity_delta", "line_id": "EGE-MAR",
                                        "delta_mw": 100}))
    assert r1.fun < r0.fun


def test_wind_factor_uses_RES_suffix():
    s = build_scenario(BASE, {"type": "wind_factor", "factor": 0.7})
    assert p_of(s, "EGE_RES")["p_max_mw"] == 70
    assert p_of(s, "EGE_LINY")["p_max_mw"] == 400


def test_wind_factor_lowers_initial_output_when_needed():
    s = build_scenario(BASE, {"type": "wind_factor", "factor": 0.3})
    assert p_of(s, "EGE_RES")["initial_output_mw"] == 30
    assert solve(s)[0].status == 0


def test_cold_reserve_brings_back_plant_with_cold_start():
    s = build_scenario(BASE, {"type": "cold_reserve"})
    p = p_of(s, "MAR_COLD")
    assert p["available"] and p["p_min_mw"] == 0 and p["initial_output_mw"] == 0
    assert solve(s)[0].status == 0


def test_cold_reserve_without_reserve_plants_is_refused():
    base = copy.deepcopy(BASE)
    base["plants"] = [p for p in base["plants"] if p["plant_id"] != "MAR_COLD"]
    try:
        build_scenario(base, {"type": "cold_reserve"})
    except ScenarioError:
        pass
    else:
        raise AssertionError("expected ScenarioError")


def test_cold_reserve_reduces_shortage():
    short = build_scenario(BASE, {"type": "plant_outage", "plant_id": "MAR_DGKC"})
    r0, lp0 = solve(short)
    r1, lp1 = solve(build_scenario(short, {"type": "cold_reserve"}))
    assert unserved(r1, lp1) < unserved(r0, lp0)


def test_demand_response_is_used_before_unserved_demand():
    short = build_scenario(BASE, {"type": "plant_outage", "plant_id": "MAR_DGKC"})
    r0, lp0 = solve(short)
    r1, lp1 = solve(build_scenario(short, {"type": "demand_response", "max_percent": 10}))
    dr = sum(r1.x[j] for (g, _), j in lp1.cols.items() if g == "d")
    assert dr > 0
    assert unserved(r1, lp1) < unserved(r0, lp0)
    assert r1.fun < r0.fun


def test_demand_response_limited_to_max_percent():
    s = build_scenario(BASE, {"type": "demand_response", "max_percent": 5})
    _, lp = solve(s)
    for (g, (n, t)), j in lp.cols.items():
        if g == "d":
            assert abs(lp.col_hi[j] - 0.05 * DEM[n]) < 1e-9


def test_line_emergency_raises_all_lines():
    s = build_scenario(BASE, {"type": "line_emergency"})
    assert line_of(s, "EGE-MAR")["capacity_mw"] == 180
    assert line_of(s, "EGE-ICA")["capacity_mw"] == 120


# ---------------------------------------------------------------- fixed bugs
def test_capacity_zero_means_out_of_service():
    s = build_scenario(BASE, {"type": "plant_capacity", "plant_id": "EGE_LINY", "p_max_mw": 0})
    assert p_of(s, "EGE_LINY")["available"] is False
    assert solve(s)[0].status == 0


def test_capacity_below_pmin_and_initial_output():
    s = build_scenario(BASE, {"type": "plant_capacity", "plant_id": "EGE_LINY", "p_max_mw": 40})
    p = p_of(s, "EGE_LINY")
    assert p["p_min_mw"] == 40 and p["initial_output_mw"] == 40
    assert len(s["scenario_warnings"]) == 2
    assert solve(s)[0].status == 0


def test_changes_given_as_dict():
    s = build_scenario(BASE, {"changes": {"type": "plant_outage", "plant_id": "ICA_GT"}})
    assert p_of(s, "ICA_GT")["available"] is False


def test_negative_line_capacity_refused():
    try:
        build_scenario(BASE, {"type": "line_capacity", "line_id": "EGE-MAR", "capacity_mw": -10})
    except ScenarioError:
        pass
    else:
        raise AssertionError("expected ScenarioError")


def test_force_on_unavailable_plant_warns():
    s = build_scenario(BASE, {"changes": [{"type": "plant_outage", "plant_id": "ICA_GT"},
                                          {"type": "force_output", "plant_id": "ICA_GT", "min_mw": 30}]})
    lp = build_model(s)
    assert any("ignored" in w for w in lp.warnings)


def test_force_above_capacity_warns():
    s = build_scenario(BASE, {"type": "force_output", "plant_id": "ICA_GT", "min_mw": 500})
    assert any("above its capacity" in w for w in build_model(s).warnings)


# ---------------------------------------------------------------- model.py checks
def _expect_input_error(pi, text):
    try:
        build_model(pi)
    except PlanningInputError as e:
        assert text in str(e), str(e)
    else:
        raise AssertionError("expected PlanningInputError")


def test_duplicate_line_ids_refused():
    pi = copy.deepcopy(BASE)
    pi["lines"].append(dict(pi["lines"][0]))
    _expect_input_error(pi, "Line ids are not unique")


def test_line_same_region_refused():
    pi = copy.deepcopy(BASE)
    pi["lines"].append(dict(line_id="X", from_region="MAR", to_region="MAR", capacity_mw=10))
    _expect_input_error(pi, "same region")


def test_negative_regional_demand_refused():
    pi = copy.deepcopy(BASE)
    pi["demand_mw_by_region_by_hour"][0]["ICA"] = -5
    _expect_input_error(pi, "Negative demand")


def test_orphan_plant_refused_in_regional_mode():
    pi = copy.deepcopy(BASE)
    pi["plants"].append(plant("AKD_GT", "AKD", 30, 60, 99, 30))
    _expect_input_error(pi, "no demand and no line")


# ---------------------------------------------------------------- parser slots (T1 keys)
def test_slots_to_request():
    req = changes_from_slots({"intent": "what_if", "demand_factor": 1.4,
                              "line_capacity_delta": {"EGE-MAR": 250},
                              "unit_outage": ["MAR_DGKC"]})
    types = [c["type"] for c in req["changes"]]
    assert types == ["demand_change", "line_capacity_delta", "plant_outage"]
    assert abs(req["changes"][0]["percent"] - 40) < 1e-9
    build_scenario(BASE, req)


def test_slots_repair_list():
    req = changes_from_slots({"intent": "repair", "repair": ["line_emergency"]})
    assert req["changes"] == [{"type": "line_emergency"}]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
