"""Checks on the shipped data and a real solve. No model service is needed."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from backend.model import build_model
from backend.solver import solve

from .checks import energy_system, make
from .energy.cases import DATA, Inputs, read


def test_exported_physics_and_fleets():
    subprocess.run([sys.executable, str(DATA.parent / "verify.py"), str(DATA)], check=True)


def test_numeric_examples():
    items = [
        json.loads(r) for r in (DATA / "questions.jsonl").read_text(encoding="utf8").splitlines()
    ]
    assert len({r["id"] for r in items}) == 300
    assert Counter(r["kind"] for r in items) == {"balance": 100, "daily": 100, "regional": 100}
    for item in items:
        x, y = item["evidence"], item["expected"]
        if item["kind"] == "daily":
            assert y["change_mwh"] == pytest.approx(x["required_mwh"] - x["base_required_mwh"])
            if x["planned_domestic_mwh"] is None:
                assert y["served_mwh"] is y["unserved_mwh"] is None
            else:
                assert y["served_mwh"] == pytest.approx(
                    x["planned_domestic_mwh"] + x["net_import_mwh"]
                )
                assert y["unserved_mwh"] == pytest.approx(
                    x["required_mwh"] - y["served_mwh"], abs=0.001
                )
        elif item["kind"] == "regional":
            delta = x["regional_gross_mw"][x["target"]] * x["change_percent"] / 100
            new = x["system_thermal_required_mw"] + delta
            assert y["new_thermal_required_mw"] == pytest.approx(new, abs=0.0001)
            assert y["capacity_excess_mw"] == pytest.approx(
                max(0, new - x["available_thermal_mw"]), abs=0.0001
            )
        else:
            assert y["thermal_required_mw"] == pytest.approx(
                x["required_mw"] - x["nonthermal_mw"] - x["net_import_mw"]
            )
            if x["planned_thermal_mw"] is None:
                assert (
                    y["unserved_mw"]
                    is y["planned_domestic_mw"]
                    is y["planned_minus_recorded_mw"]
                    is None
                )
            else:
                production = x["nonthermal_mw"] + x["planned_thermal_mw"]
                assert y["planned_domestic_mw"] == pytest.approx(production)
                assert y["planned_minus_recorded_mw"] == pytest.approx(
                    production - x["recorded_domestic_mw"], abs=0.001
                )
                assert y["unserved_mw"] == pytest.approx(
                    x["required_mw"] - production - x["net_import_mw"], abs=0.001
                )


def test_exported_case_roundtrip(tmp_path):
    cases = Inputs()
    for n in (35, 350, 1050):
        folder = tmp_path / str(n)
        cases.export("1208_S08", n, folder)
        assert len(read(folder / "plant_state.csv")) == n
        assert len(read(folder / "demand.csv")) == 168
        assert "gross_demand_mw" in read(folder / "demand.csv")[0]
        with pytest.raises(FileExistsError):
            cases.export("1208_S08", n, folder)
    with energy_system(DATA):
        pi = make(cases, "1208_S08")
        pi["mode"] = "strict"
        assert solve(build_model(pi))["status"] == "infeasible"
        pi.update(mode="flexible", voll_per_mwh=25000)
        answer = solve(build_model(pi))
        assert answer["verification"]["verified"]
        assert answer["summary"]["unserved_mwh"] == pytest.approx(1101.13)
        assert answer["prices"][18]["price_per_mwh"] == 25000


def test_saved_runs():
    folder = Path(__file__).parent / "results"
    api_rows = read(folder / "api_replay.csv")
    assert len({(r["case_id"], r["id"]) for r in api_rows}) == 400
    assert Counter(r["outcome"] for r in api_rows) == {
        "optimal": 193,
        "surplus_rejected": 12,
        "infeasible": 3,
        "": 192,
    }
    intervals = read(folder / "intervals.csv")
    assert (
        len(
            {
                (r["kind"], r["start_hour"], r["end_hour_exclusive"])
                for r in intervals
                if r["verified"] == "1"
            }
        )
        == 900
    )
    prices = read(folder / "marginal_prices.csv")
    assert len(prices) == 164
    assert all(
        abs(float(r["reported_try_per_mwh"]) - float(r["extra_mwh_cost_try"])) < 0.02
        for r in prices
    )


def test_blind_numeric_scoring():
    from .energy.score import DATA, blind, check, records, score

    dataset = records(DATA)
    assert all("expected" not in blind(row) for row in dataset.values())
    gold = {key: {"answer": row["expected"]} for key, row in dataset.items()}
    assert score(dataset, gold)["correct"] == 300
    assert score(dataset, {})["error_counts"] == {"unanswered": 300}
    assert check({"x": None}, {}) == ["missing.x"]
    assert check({"x": None}, {"x": 0}) == ["unknown_value.x"]
    assert not check({"x": 100.01}, {"x": 100})
    for invalid in (True, "1", float("nan"), 1.02):
        assert check({"x": 1}, {"x": invalid}) == ["wrong.x"]
    with pytest.raises(ValueError):
        score(dataset, {"unknown": {}})
