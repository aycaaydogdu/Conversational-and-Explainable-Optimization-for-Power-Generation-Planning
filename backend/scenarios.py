"""What-if / alternative-plan scenarios.

    new_input = build_scenario(planning_input, scenario_request)
    lp        = model.build_model(new_input)
    result    = solver.solve(lp)

Here we never touch the model itself: a scenario is the same planning input with
some values changed. The base input is not modified (we work on a deep copy), so
the base plan and the scenario can be solved side by side and compared.

SCENARIO REQUEST 
    {"name": "Evening demand +10%",
     "changes": [ <change>, ... ]}          a single <change> dict is also accepted

  <change> types:
    {"type": "demand_change", "percent": 10, "hours": [17, 18, 19], "regions": ["MAR"]}
        hours / regions optional: left out = all hours / all regions
    {"type": "plant_outage",  "plant_id": "P05"}
    {"type": "plant_capacity","plant_id": "P05", "p_max_mw": 120}
    {"type": "cost_change",   "plant_id": "P05", "percent": 20}      or "cost_per_mwh": 3100
    {"type": "ramp_change",   "plant_id": "P05", "ramp_up_mw_per_h": 50, "ramp_down_mw_per_h": 50}
    {"type": "force_output",  "plant_id": "P07", "hours": [18], "min_mw": 60}
        used by why-not questions: "what if this plant had run anyway?"
    {"type": "line_capacity", "line_id": "MAR-ICA", "capacity_mw": 40}
"""
from __future__ import annotations

import copy
import math


class ScenarioError(ValueError):
    """Raised when a scenario request cannot be applied; the message is user-facing."""


def _plant(pi, pid):
    for p in pi["plants"]:
        if p["plant_id"] == pid:
            return p
    raise ScenarioError(f"Unknown plant: {pid}")


def _hours(pi, change):
    hours = [int(h) for h in pi["hours"]]
    want = change.get("hours")
    if want is None:
        return hours
    bad = [h for h in want if int(h) not in hours]
    if bad:
        raise ScenarioError(f"Hours outside the planning day: {bad}")
    return [int(h) for h in want]


def _demand_change(pi, ch):
    # Here we scale demand by `percent` in the chosen hours and regions and keep the
    # hourly totals equal to the sum of the regions.
    change = float(ch["percent"]) / 100
    if not math.isfinite(change) or change < -1:
        raise ScenarioError("Demand change must be finite and at least -100%")
    regions = ch.get("regions")
    by_region = {int(t): r for t, r in pi["demand_mw_by_region_by_hour"].items()}
    total = {int(t): float(v) for t, v in pi["demand_mw_by_hour"].items()}
    gross = {int(t): r for t, r in pi.get("gross_demand_mw_by_region_by_hour", {}).items()}
    known = {z for r in by_region.values() for z in r}
    if regions:
        bad = [z for z in regions if z not in known]
        if bad:
            raise ScenarioError(f"Unknown regions: {bad}")
    for t in _hours(pi, ch):
        if gross and set(gross.get(t, {})) != set(by_region.get(t, {})):
            raise ScenarioError(f"Gross demand must cover every region in hour {t}")
        if not by_region.get(t):
            if gross or regions is not None:
                raise ScenarioError(f"Regional demand missing in hour {t}")
            total[t] *= 1 + change
            continue
        for z, net in by_region[t].items():
            if regions is not None and z not in regions:
                continue
            # Hold non-dispatchable supply and net imports fixed.
            basis = float(gross[t][z]) if gross else float(net)
            delta = basis * change
            revised = float(net) + delta
            if not math.isfinite(revised) or revised < -1e-9:
                raise ScenarioError(f"Invalid net demand in {z}, hour {t}. "
                                    "Surplus generation requires an explicit curtailment rule.")
            by_region[t][z] = max(0.0, revised)
            if gross:
                gross[t][z] = basis + delta
        total[t] = sum(by_region[t].values())
    if gross:
        pi["gross_demand_mw_by_region_by_hour"] = gross
    pi["demand_mw_by_region_by_hour"] = by_region
    pi["demand_mw_by_hour"] = total


def _apply(pi, ch):
    kind = ch.get("type")
    if kind == "demand_change":
        _demand_change(pi, ch)
    elif kind == "plant_outage":
        _plant(pi, ch["plant_id"])["available"] = False
    elif kind == "plant_capacity":
        _plant(pi, ch["plant_id"])["p_max_mw"] = float(ch["p_max_mw"])
    elif kind == "cost_change":
        p = _plant(pi, ch["plant_id"])
        if "cost_per_mwh" in ch:
            p["cost_per_mwh"] = float(ch["cost_per_mwh"])
        else:
            p["cost_per_mwh"] = float(p["cost_per_mwh"]) * (1 + float(ch["percent"]) / 100)
    elif kind == "ramp_change":
        p = _plant(pi, ch["plant_id"])
        for k in ("ramp_up_mw_per_h", "ramp_down_mw_per_h"):
            if k in ch:
                p[k] = float(ch[k])
    elif kind == "force_output":
        # Here we set an hourly minimum; model.py reads it as min_output_by_hour
        p = _plant(pi, ch["plant_id"])
        mins = dict(p.get("min_output_by_hour", {}))
        for t in _hours(pi, ch):
            mins[t] = float(ch["min_mw"])
        p["min_output_by_hour"] = mins
    elif kind == "line_capacity":
        for ln in pi.get("lines") or []:
            if ln["line_id"] == ch["line_id"]:
                ln["capacity_mw"] = float(ch["capacity_mw"])
                break
        else:
            raise ScenarioError(f"Unknown line: {ch['line_id']}")
    else:
        raise ScenarioError(f"Unknown change type: {kind}")


def build_scenario(planning_input: dict, scenario_request: dict) -> dict:
    """Here we return a changed copy of the planning input; the original stays as it is."""
    pi = copy.deepcopy(planning_input)
    changes = scenario_request.get("changes", [scenario_request]) \
        if "changes" in scenario_request else [scenario_request]
    if not changes:
        raise ScenarioError("The scenario request has no changes")
    for ch in changes:
        try:
            _apply(pi, ch)
        except KeyError as e:
            raise ScenarioError(f"Change {ch.get('type')} is missing the field {e}") from None
    pi["scenario"] = {"name": scenario_request.get("name", "scenario"), "changes": changes}
    return pi
