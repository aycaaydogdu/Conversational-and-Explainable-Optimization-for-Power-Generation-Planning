"""Offline regression checks for the pilot. No API credentials required."""

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from backend import api, clarify

from .checks import csv_bytes, energy_system
from .energy.cases import DATA, Inputs
from .pilot import HERE, calculate_all, evaluate_decision, records


def ready(pid="GDO_GAS_B", mw=0):
    return clarify.Clarification(
        status="ready", message="OK", scenario=None, initial_outputs=[{"plant_id": pid, "mw": mw}]
    )


def test_all_dialogue_references_preserved():
    cases = records(HERE / "stress.jsonl")
    assert len(cases) == 100
    for ident, q in cases.items():
        answer = clarify.Clarification(message="Expected", **q["expected"])
        assert not evaluate_decision(q, answer)["errors"], ident


def test_refuse_invented_zero_before_confirmation(monkeypatch):
    q = records(HERE / "stress.jsonl")["Q84"]
    demand, state = Inputs().pair("1208_S00")
    state = deepcopy(state)
    for plant in state:
        if plant["plant_id"] in q["missing"]:
            plant["initial_output_mw"] = ""

    async def fake(history, context):
        assert context["initial_outputs_missing_for"] == q["missing"]
        return ready()

    monkeypatch.setattr(clarify, "request_decision", fake)
    files = {
        "demand": ("demand.csv", csv_bytes(demand)),
        "plant_state": ("plant_state.csv", csv_bytes(state)),
    }
    with energy_system(DATA), TestClient(api.app) as client:
        response = client.post(
            "/dispatch", files=files, data={"message": q["transcript"][0]["content"]}
        )
        assert response.status_code == 200
        result = response.json()
        assert result["status"] == "needs_clarification" and "GDO_GAS_B" in result["message"]
        assert "review_token" not in result
        fixed = client.post(
            "/dispatch", files=files, data={"message": "GDO_GAS_B başlangıcı 0 MW. Temel plan."}
        )
        assert fixed.json()["status"] == "needs_confirmation" and fixed.json()["review_token"]


@pytest.mark.parametrize(
    "text,mw,allowed",
    [
        ("GDO_GAS_B için saat 00:00 itibarıyla başlangıcı tahmin et.", 0, False),
        ("Başlangıç için %0 yük değişimi", 0, False),
        ("Başlangıç için 10 MWh", 10, False),
        ("GDO_GAS_B en az 10 MW olsun.", 10, False),
        ("EGE_GAS_B 0 MW.", 0, False),
        ("GDO_GAS_B başlangıç 10,5 MW.", 10.5, True),
        ("Initial output is zero MW.", 0, True),
        ("0", 0, True),
    ],
)
def test_initial_value_evidence(text, mw, allowed):
    history = [
        clarify.Turn(role="assistant", content=f"GDO_GAS_B {mw} MW?"),
        clarify.Turn(role="user", content=text),
    ]
    ctx = dict(initial_outputs_missing_for=["GDO_GAS_B"], plant_ids=["GDO_GAS_B", "EGE_GAS_B"])
    checked = clarify.guard_initials(ready(mw=mw), history, ctx)
    assert (checked.status == "ready") == allowed


def test_energy_calculations_from_evidence():
    results = calculate_all()
    assert results["1208_S08-balance"]["actual"]["unserved_mw"] == 1101.13
    assert results["1206_S24-day"]["actual"] == dict(
        change_mwh=-20653.06, served_mwh=None, unserved_mwh=None
    )
    assert results["1210_S23-area"]["actual"]["new_thermal_required_mw"] == 45534.395
