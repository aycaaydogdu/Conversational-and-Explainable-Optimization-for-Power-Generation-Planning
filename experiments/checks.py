"""Offline regression suite. Run from the repository root with -m experiments.checks."""

import argparse
import csv
import io
import json
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import api
from backend.clarify import Clarification
from backend.model import build_model
from backend.solver import solve

from .dialogues.evaluate import validate
from .energy.cases import DATA, Inputs, read, write

HERE = Path(__file__).resolve().parent


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


@contextmanager
def energy_system(data):
    with (
        patch.object(api, "SYSTEM_DATA", data / "systems" / "35"),
        patch.object(api, "CURRENCY", "TRY"),
    ):
        yield


def make(inputs, key):
    demand, states = inputs.pair(key)
    regions, plants = api.system_data()
    totals, by_region, gross = api.read_demand(csv_bytes(demand), regions)
    plants = api.read_plants(csv_bytes(states), plants)
    review = api.prepare_review(
        SimpleNamespace(initial_outputs=[], scenario=None),
        plants,
        regions,
        totals,
        by_region,
        gross=gross,
    )
    return review["planning_input"]


def replay(inputs):
    """Use labelled parser outputs so failures here isolate upload, review and solver."""
    records = []
    items = [
        json.loads(line)
        for line in (HERE / "dialogues/stress.jsonl").read_text(encoding="utf8").splitlines()
    ]
    validate(items, HERE.parent)

    async def labelled(history, context):
        assert [t.model_dump() for t in history] == q["transcript"]
        assert context["initial_outputs_missing_for"] == sorted(q["missing"])
        return Clarification(message="Offline reference", **q["expected"])

    with patch.object(api, "clarify", labelled), TestClient(api.app) as client:
        for key in sorted(k for k in inputs.demand if k.endswith("_S00")):
            demand, states = inputs.pair(key)
            for q in items:
                state = deepcopy(states)
                for row in state:
                    if row["plant_id"] in q["missing"]:
                        row["initial_output_mw"] = ""
                dialog = q["transcript"]
                res = client.post(
                    "/dispatch",
                    files={
                        "demand": ("demand.csv", csv_bytes(demand)),
                        "plant_state": ("plant_state.csv", csv_bytes(state)),
                    },
                    data={"message": dialog[-1]["content"], "history": json.dumps(dialog[:-1])},
                )
                assert res.status_code == 200, (q["id"], res.text[:150])
                ans = res.json()
                expected = q["expected"]
                rec = dict(
                    case_id=key,
                    id=q["id"],
                    category=q["category"],
                    label=expected["status"],
                    review=ans["status"],
                    kind=(expected["scenario"] or {}).get("kind", ""),
                    outcome="",
                    baseline="",
                    cost_try="",
                    delta_try="",
                    detail="",
                )
                if expected["status"] != "ready":
                    assert ans["status"] == expected["status"] and "review_token" not in ans
                else:
                    assert (
                        ans["status"] == "needs_confirmation"
                        and ans["scenario_request"] == expected["scenario"]
                    )
                    result = client.post(
                        "/dispatch/solve", json={"review_token": ans["review_token"]}
                    )
                    if result.status_code == 422:
                        reason = result.json()["detail"]
                        assert "Surplus generation" in reason, (q["id"], reason)
                        rec.update(outcome="surplus_rejected", detail=reason)
                    else:
                        assert result.status_code == 200, (q["id"], result.text[:150])
                        plan = result.json()
                        evidence = plan["alternative"] or plan["baseline"]
                        assert api.evidence_accepted(evidence)
                        rec.update(
                            outcome=evidence["status"],
                            baseline=plan["baseline"]["status"],
                            cost_try=evidence.get("summary", {}).get("total_cost"),
                            delta_try=(plan["comparison"] or {}).get("cost_difference"),
                        )
                        if evidence["status"] == "infeasible" and plan["comparison"]:
                            assert not plan["comparison"]["energy_mwh_difference_by_plant"]
                records.append(rec)
    assert len(records) == 400 and sum(bool(t["outcome"]) for t in records) == 208
    return records


def windows():
    """Test all 300 non-empty intervals per operation on a hand-solvable system."""

    def unit(name, cost):
        return dict(
            plant_id=name,
            region_code="A",
            cost_per_mwh=cost,
            available=True,
            p_min_mw=0,
            p_max_mw=100,
            ramp_up_mw_per_h=100,
            ramp_down_mw_per_h=100,
            initial_output_mw=0,
        )

    hours = list(range(24))
    settings = {
        "what_if": dict(demand_change_percent=10),
        "why_not": dict(plant_id="B", minimum_output_mw=10),
        "repair": dict(shortfall_penalty_per_mwh=1),
    }
    for start in hours:
        for end in range(start + 1, 25):
            scope = set(range(start, end))
            for kind, params in settings.items():
                totals = {h: 210 if h in scope and kind == "repair" else 50 for h in hours}
                pi = dict(
                    hours=hours,
                    demand_mw_by_hour=totals,
                    demand_mw_by_region_by_hour={h: {"A": mw} for h, mw in totals.items()},
                    plants=[unit("A", 10), unit("B", 20)],
                )
                req = dict(kind=kind, start_hour=start, end_hour_exclusive=end, **params)
                plans = api.execute(dict(planning_input=pi, scenario_request=req))
                plan = plans["alternative"] or plans["baseline"]
                assert plan["verification"]["verified"]
                if kind == "repair":
                    assert {t["hour"] for t in plan["unserved"]} == scope
                    assert plan["summary"]["unserved_mwh"] == 10 * len(scope)
                    # Inject a second shortage immediately outside the allowed interval.
                    if len(scope) < 24:
                        h = end if end < 24 else start - 1
                        totals[h] = 210
                        pi["demand_mw_by_region_by_hour"][h]["A"] = 210
                        assert (
                            api.execute(dict(planning_input=pi, scenario_request=req))["baseline"][
                                "status"
                            ]
                            == "infeasible"
                        )
                else:
                    outputs = {
                        (g["plant_id"], g["hour"]): g["output_mw"] for g in plan["generation"]
                    }
                    for h in hours:
                        assert outputs["A", h] + outputs["B", h] == (
                            55 if h in scope and kind == "what_if" else 50
                        )
                        assert outputs["B", h] == (10 if h in scope and kind == "why_not" else 0)
                yield dict(kind=kind, start_hour=start, end_hour_exclusive=end, verified=1)


def prices(inputs):
    """Recheck all shortage hours plus the two previously observed ramp effects."""
    rows = []
    for s in read(inputs.root / "summary.csv"):
        if s["mode"] != "flexible" or s["status"] != "optimal":
            continue
        key = s["case_id"]
        pi = make(inputs, key)
        pi.update(mode="flexible", voll_per_mwh=25000)
        base = solve(build_model(pi))
        assert base["verification"]["verified"]
        selected = {r["hour"] for r in base["unserved"]}
        if key in ("1206_S23", "1210_S23"):
            selected.add(20)
        for h in sorted(selected):
            changed = deepcopy(pi)
            changed["demand_mw_by_hour"][h] += 1
            changed["demand_mw_by_region_by_hour"][h]["MAR"] += 1
            changed["gross_demand_mw_by_region_by_hour"][h]["MAR"] += 1
            extra = solve(build_model(changed))
            assert extra["verification"]["verified"]
            delta = round(extra["summary"]["total_cost"] - base["summary"]["total_cost"], 2)
            p = next(t["price_per_mwh"] for t in base["prices"] if t["hour"] == h)
            assert abs(delta - p) < 0.02, (key, h, delta, p)
            rows.append(
                dict(
                    case_id=key,
                    hour=h,
                    reported_try_per_mwh=p,
                    extra_mwh_cost_try=delta,
                    change_in_shortfall_mwh=round(
                        extra["summary"]["unserved_mwh"] - base["summary"]["unserved_mwh"], 6
                    ),
                )
            )
    assert len(rows) == 164
    return rows


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    inputs = Inputs(args.data)
    with energy_system(args.data):
        records = replay(inputs)
        write(args.out / "api_replay.csv", records)
        print(
            "Dialogue outcomes", Counter(t["outcome"] or t["review"] for t in records), flush=True
        )
        values = prices(inputs)
        write(args.out / "marginal_prices.csv", values)
        print("Prices", len(values), flush=True)
    scopes = list(windows())
    write(args.out / "intervals.csv", scopes)
    print("Windows", Counter(t["kind"] for t in scopes))


if __name__ == "__main__":
    main()
