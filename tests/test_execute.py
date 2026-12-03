"""Glue between a confirmed review and the solver. No OpenAI key required."""
import json
from pathlib import Path

import pytest
from fastapi import HTTPException

from backend.api import (
    compare_results,
    demand_by_hour,
    evidence_accepted,
    execute,
    read_plants,
    system_data,
    to_solver_scenario,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "data" / "examples"


def example_review(scenario):
    regions, plants = system_data()
    totals, by_region = demand_by_hour((EXAMPLES / "demand.csv").read_bytes(), regions)
    inputs = read_plants((EXAMPLES / "plant_state.csv").read_bytes(), plants)
    review = {
        "planning_input": {
            "hours": list(range(24)), "interval_hours": 1, "currency": "TRY",
            "demand_mw_by_hour": totals, "demand_mw_by_region_by_hour": by_region,
            "plants": list(inputs.values()),
            "provenance": {"demand": "demand.csv", "plants": "plants.csv"},
        },
        "scenario_request": scenario,
    }
    return json.loads(json.dumps(review))


def test_to_solver_scenario_translates_each_kind():
    assert to_solver_scenario(None) == ("strict", None, None)
    mode, voll, request = to_solver_scenario({
        "kind": "what_if", "start_hour": 17, "end_hour_exclusive": 22,
        "region_code": "MAR", "demand_change_percent": 10,
    })
    assert (mode, voll) == ("strict", None)
    assert request["changes"] == [{
        "type": "demand_change", "percent": 10, "hours": [17, 18, 19, 20, 21],
        "regions": ["MAR"],
    }]
    _, _, why = to_solver_scenario({
        "kind": "why_not", "start_hour": 10, "end_hour_exclusive": 11,
        "plant_id": "P07", "minimum_output_mw": 60,
    })
    assert why["changes"] == [{
        "type": "force_output", "plant_id": "P07", "hours": [10], "min_mw": 60,
    }]
    assert to_solver_scenario({
        "kind": "repair", "shortfall_penalty_per_mwh": 4000,
    }) == ("flexible", 4000, None)


def test_evidence_accepted_uses_nested_verification():
    assert evidence_accepted({"status": "infeasible"})
    assert evidence_accepted({"status": "optimal", "verification": {"verified": True}})
    assert not evidence_accepted({"status": "optimal", "verified": True})
    assert not evidence_accepted({"status": "optimal", "verification": {"verified": False}})
    assert not evidence_accepted({"status": "error:solver"})


def test_compare_results_reports_cost_and_energy_delta():
    comparison = compare_results(
        {"summary": {"total_cost": 100, "energy_mwh_by_plant": {"P01": 10, "P02": 5}}},
        {"summary": {"total_cost": 130, "energy_mwh_by_plant": {"P01": 8, "P03": 4}}},
    )
    assert comparison["cost_difference"] == 30
    assert comparison["energy_mwh_difference_by_plant"] == {"P01": -2, "P02": -5, "P03": 4}


def test_execute_evening_demand_costs_more_than_baseline():
    scenario = {
        "kind": "what_if", "start_hour": 17, "end_hour_exclusive": 22,
        "region_code": None, "demand_change_percent": 10,
        "plant_id": None, "minimum_output_mw": None, "shortfall_penalty_per_mwh": None,
    }
    result = execute(example_review(scenario))
    baseline, alternative = result["baseline"], result["alternative"]
    assert result["status"] == "completed"
    assert result["comparison"] is not None
    assert baseline["status"] == "optimal" and baseline["mode"] == "strict"
    assert baseline["verification"]["verified"] is True
    assert alternative["status"] == "optimal" and alternative["verification"]["verified"] is True
    assert alternative["summary"]["total_cost"] > baseline["summary"]["total_cost"]
    assert result["comparison"]["cost_difference"] == round(
        alternative["summary"]["total_cost"] - baseline["summary"]["total_cost"], 2
    )
    assert set(result["comparison"]["energy_mwh_difference_by_plant"]) == {
        plant["plant_id"] for plant in example_review(None)["planning_input"]["plants"]
    }


def test_execute_repair_solves_one_flexible_plan():
    result = execute(example_review({
        "kind": "repair", "shortfall_penalty_per_mwh": 4000,
        "start_hour": 0, "end_hour_exclusive": 24,
    }))
    assert result["alternative"] is None and result["comparison"] is None
    assert result["baseline"]["mode"] == "flexible"
    assert result["baseline"]["verification"]["verified"] is True


def test_execute_rejects_unknown_scenario_plant():
    review = example_review({
        "kind": "why_not", "start_hour": 10, "end_hour_exclusive": 11,
        "plant_id": "P99", "minimum_output_mw": 60,
    })
    with pytest.raises(HTTPException) as caught:
        execute(review)
    assert caught.value.status_code == 422


def test_execute_rejects_incomplete_planning_input():
    review = example_review(None)
    del review["planning_input"]["plants"]
    with pytest.raises(HTTPException) as caught:
        execute(review)
    assert caught.value.status_code == 422
