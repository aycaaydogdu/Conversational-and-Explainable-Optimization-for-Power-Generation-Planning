"""What-if / alternative-plan / repair scenarios.

    new_input = build_scenario(planning_input, scenario_request)
    lp        = model.build_model(new_input)
    result    = solver.solve(lp)

Here we never touch the model itself: a scenario is the same planning input with
some values changed. The base input is not modified (we work on a deep copy), so
the base plan and the scenario can be solved side by side and compared.

SCENARIO REQUEST
    {"name": "Evening demand +10%",
     "changes": [ <change>, ... ]}          a single <change> dict is also accepted,
                                            on its own or as "changes": {...}

  <change> types (what-if):
    {"type": "demand_change", "percent": 10, "hours": [17, 18, 19], "regions": ["MAR"]}
        hours / regions optional: left out = all hours / all regions
    {"type": "plant_outage",  "plant_id": "P05"}
    {"type": "plant_capacity","plant_id": "P05", "p_max_mw": 120}
        0 MW = out of service; below p_min or initial output, both are lowered too
    {"type": "cost_change",   "plant_id": "P05", "percent": 20}      or "cost_per_mwh": 3100
    {"type": "ramp_change",   "plant_id": "P05", "ramp_up_mw_per_h": 50, "ramp_down_mw_per_h": 50}
    {"type": "force_output",  "plant_id": "P07", "hours": [18], "min_mw": 60}
        used by why-not questions: "what if this plant had run anyway?"
    {"type": "line_capacity", "line_id": "MAR-ICA", "capacity_mw": 40}
    {"type": "line_capacity_delta", "line_id": "EGE-MAR", "delta_mw": 250}     (+ adds, - removes)
    {"type": "wind_factor",   "factor": 0.7}             optional "plant_ids": [...]
        scales the capacity of wind plants (fuel_type "wind", or id ending in _RES)

  <change> types (repair):
    {"type": "cold_reserve"}                             optional "plant_ids": [...]
        brings back plants marked "cold_reserve": true that are out of service;
        they start cold (initial output 0, p_min 0) and are limited by their ramp
    {"type": "demand_response", "max_percent": 5, "cost_per_mwh": 8000}
        optional "regions", "hours"; consumers may drop up to max_percent of demand
        at cost_per_mwh (must be below VOLL, otherwise it is never used)
    {"type": "line_emergency", "percent": 20}            optional "line_ids": [...]
        short-term emergency rating: line capacity * (1 + percent/100)

  T1 / parser slots can be turned into a request with changes_from_slots().

Default values for the repair changes are below; the team can change them.
"""
from __future__ import annotations

import copy

DEFAULT_DR_MAX_PERCENT = 5.0          # demand_response: share of demand that may be dropped
DEFAULT_DR_COST = 8000.0              # demand_response: TRY/MWh paid to consumers (< VOLL 25000)
DEFAULT_EMERGENCY_PERCENT = 20.0      # line_emergency: short-term rating above normal capacity


class ScenarioError(ValueError):
    """Raised when a scenario request cannot be applied; the message is user-facing."""


# ---------------------------------------------------------------- lookups
def _plant(pi, pid):
    for p in pi["plants"]:
        if p["plant_id"] == pid:
            return p
    raise ScenarioError(f"Unknown plant: {pid}")


def _line(pi, lid):
    for ln in pi.get("lines") or []:
        if ln["line_id"] == lid:
            return ln
    raise ScenarioError(f"Unknown line: {lid}")


def _hours(pi, change):
    hours = [int(h) for h in pi["hours"]]
    want = change.get("hours")
    if want is None:
        return hours
    bad = [h for h in want if int(h) not in hours]
    if bad:
        raise ScenarioError(f"Hours outside the planning day: {bad}")
    return [int(h) for h in want]


def _regions(pi):
    return {z for r in pi["demand_mw_by_region_by_hour"].values() for z in r}


def _is_wind(p):
    if "fuel_type" in p:
        return str(p["fuel_type"]).lower() == "wind"
    return str(p["plant_id"]).upper().endswith("_RES")


def _warn(pi, msg):
    pi.setdefault("scenario_warnings", []).append(msg)


def _set_capacity(pi, p, new_max):
    # Here we change a plant's capacity and keep p_min and the initial output inside it.
    # 0 MW means the plant is out of service.
    new_max = float(new_max)
    if new_max < 0:
        raise ScenarioError(f"Plant {p['plant_id']}: capacity cannot be negative")
    if new_max == 0:
        p["available"] = False
        p["p_max_mw"] = 0.0
        p["p_min_mw"] = 0.0
        p["initial_output_mw"] = 0.0
        return
    if float(p["p_min_mw"]) > new_max:
        _warn(pi, f"Plant {p['plant_id']}: minimum output lowered from {float(p['p_min_mw']):.0f} "
                  f"to {new_max:.0f} MW to fit the new capacity")
        p["p_min_mw"] = new_max
    if float(p["initial_output_mw"]) > new_max:
        _warn(pi, f"Plant {p['plant_id']}: initial output lowered from "
                  f"{float(p['initial_output_mw']):.0f} to {new_max:.0f} MW to fit the new capacity")
        p["initial_output_mw"] = new_max
    p["p_max_mw"] = new_max


def _set_line(ln, cap):
    if cap < 0:
        raise ScenarioError(f"Line {ln['line_id']}: capacity would go below 0 MW ({cap:.0f} MW)")
    ln["capacity_mw"] = float(cap)


# ---------------------------------------------------------------- change types
def _demand_change(pi, ch):
    # Here we scale demand by `percent` in the chosen hours and regions and keep the
    # hourly totals equal to the sum of the regions.
    f = 1 + float(ch["percent"]) / 100
    if f < 0:
        raise ScenarioError("Demand cannot drop by more than 100%")
    regions = ch.get("regions")
    by_region = {int(t): r for t, r in pi["demand_mw_by_region_by_hour"].items()}
    total = {int(t): float(v) for t, v in pi["demand_mw_by_hour"].items()}
    if regions:
        bad = [z for z in regions if z not in _regions(pi)]
        if bad:
            raise ScenarioError(f"Unknown regions: {bad}")
    for t in _hours(pi, ch):
        if regions is None:
            total[t] *= f
        if t in by_region:
            for z in by_region[t]:
                if regions is None or z in regions:
                    by_region[t][z] = float(by_region[t][z]) * f
            if regions is not None:
                total[t] = sum(float(v) for v in by_region[t].values())
    pi["demand_mw_by_region_by_hour"] = by_region
    pi["demand_mw_by_hour"] = total


def _wind_factor(pi, ch):
    f = float(ch["factor"])
    if f < 0:
        raise ScenarioError("Wind factor cannot be negative")
    plants = ([_plant(pi, pid) for pid in ch["plant_ids"]] if ch.get("plant_ids")
              else [p for p in pi["plants"] if _is_wind(p)])
    if not plants:
        raise ScenarioError("No wind plants found (set fuel_type 'wind' or give plant_ids)")
    for p in plants:
        _set_capacity(pi, p, float(p["p_max_mw"]) * f)


def _cold_reserve(pi, ch):
    if ch.get("plant_ids"):
        plants = [_plant(pi, pid) for pid in ch["plant_ids"]]
    else:
        plants = [p for p in pi["plants"] if p.get("cold_reserve") and not p.get("available", True)]
    plants = [p for p in plants if not p.get("available", True)]
    if not plants:
        raise ScenarioError("There is no out-of-service cold-reserve plant to bring back "
                            "(mark them with \"cold_reserve\": true)")
    for p in plants:
        if float(p.get("p_max_mw", 0)) <= 0:
            raise ScenarioError(f"Cold-reserve plant {p['plant_id']} has no capacity")
        p["available"] = True
        p["p_min_mw"] = 0.0             # cold start: it can be at 0 and ramp up
        p["initial_output_mw"] = 0.0
    pi.setdefault("repairs", []).append({"type": "cold_reserve",
                                         "plant_ids": [p["plant_id"] for p in plants]})


def _demand_response(pi, ch):
    pct = float(ch.get("max_percent", DEFAULT_DR_MAX_PERCENT))
    cost = float(ch.get("cost_per_mwh", DEFAULT_DR_COST))
    if not 0 < pct <= 100:
        raise ScenarioError("Demand response max_percent must be between 0 and 100")
    voll = float(pi.get("voll_per_mwh", 25000.0))
    if cost >= voll:
        _warn(pi, f"Demand response costs {cost:.0f} per MWh, not less than VOLL {voll:.0f}, "
                  f"so it will not be used")
    regions = ch.get("regions")
    if regions:
        bad = [z for z in regions if z not in _regions(pi)]
        if bad:
            raise ScenarioError(f"Unknown regions: {bad}")
    pi["demand_response"] = {"max_fraction": pct / 100, "cost_per_mwh": cost,
                             "regions": regions, "hours": _hours(pi, ch) if ch.get("hours") else None}


def _line_emergency(pi, ch):
    pct = float(ch.get("percent", DEFAULT_EMERGENCY_PERCENT))
    if pct <= 0:
        raise ScenarioError("Emergency rating must raise the capacity (percent > 0)")
    lines = ([_line(pi, lid) for lid in ch["line_ids"]] if ch.get("line_ids")
             else list(pi.get("lines") or []))
    if not lines:
        raise ScenarioError("This plan has no lines to raise")
    for ln in lines:
        _set_line(ln, float(ln["capacity_mw"]) * (1 + pct / 100))


def _apply(pi, ch):
    if not isinstance(ch, dict):
        raise ScenarioError(f"Each change must be an object, got {ch!r}")
    kind = ch.get("type")
    if kind == "demand_change":
        _demand_change(pi, ch)
    elif kind == "plant_outage":
        p = _plant(pi, ch["plant_id"])
        p["available"] = False
    elif kind == "plant_capacity":
        _set_capacity(pi, _plant(pi, ch["plant_id"]), ch["p_max_mw"])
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
                if float(ch[k]) < 0:
                    raise ScenarioError(f"Plant {p['plant_id']}: {k} cannot be negative")
                p[k] = float(ch[k])
    elif kind == "force_output":
        # Here we set an hourly minimum; model.py reads it as min_output_by_hour
        p = _plant(pi, ch["plant_id"])
        m = float(ch["min_mw"])
        if m < 0:
            raise ScenarioError("Forced output cannot be negative")
        mins = dict(p.get("min_output_by_hour", {}))
        for t in _hours(pi, ch):
            mins[t] = m
        p["min_output_by_hour"] = mins
    elif kind == "line_capacity":
        _set_line(_line(pi, ch["line_id"]), float(ch["capacity_mw"]))
    elif kind == "line_capacity_delta":
        ln = _line(pi, ch["line_id"])
        _set_line(ln, float(ln["capacity_mw"]) + float(ch["delta_mw"]))
    elif kind == "wind_factor":
        _wind_factor(pi, ch)
    elif kind == "cold_reserve":
        _cold_reserve(pi, ch)
    elif kind == "demand_response":
        _demand_response(pi, ch)
    elif kind == "line_emergency":
        _line_emergency(pi, ch)
    else:
        raise ScenarioError(f"Unknown change type: {kind}")


def build_scenario(planning_input: dict, scenario_request: dict) -> dict:
    """Here we return a changed copy of the planning input; the original stays as it is."""
    if not isinstance(scenario_request, dict):
        raise ScenarioError("The scenario request must be an object")
    pi = copy.deepcopy(planning_input)
    changes = scenario_request.get("changes", [scenario_request])
    if isinstance(changes, dict):
        changes = [changes]
    if not isinstance(changes, list) or not changes:
        raise ScenarioError("The scenario request has no changes")
    for ch in changes:
        try:
            _apply(pi, ch)
        except KeyError as e:
            raise ScenarioError(f"Change {ch.get('type')} is missing the field {e}") from None
        except (TypeError, ValueError) as e:
            if isinstance(e, ScenarioError):
                raise
            raise ScenarioError(f"Change {ch.get('type')} has a value of the wrong type: {e}") from None
    pi["scenario"] = {"name": scenario_request.get("name", "scenario"), "changes": changes}
    return pi


# ---------------------------------------------------------------- slots from the parser
def changes_from_slots(intent: dict) -> dict:
    """Here we turn the parser's intent (T1 change keys) into a scenario request.

    what_if slots: demand_factor, region_demand_factor, line_capacity, line_capacity_delta,
                   unit_capacity, unit_cost, force_min, unit_outage, wind_factor
    repair:        intent["repair"] = name or list of names
    A factor of 1.25 becomes percent 25.
    """
    src = intent.get("changes", intent)
    out = []
    for key, val in src.items():
        if key in ("intent", "changes", "repair", "unit_id", "amount"):
            continue
        if key == "demand_factor":
            out.append({"type": "demand_change", "percent": (float(val) - 1) * 100})
        elif key == "region_demand_factor":
            for z, f in val.items():
                out.append({"type": "demand_change", "percent": (float(f) - 1) * 100, "regions": [z]})
        elif key == "line_capacity":
            out += [{"type": "line_capacity", "line_id": l, "capacity_mw": c} for l, c in val.items()]
        elif key == "line_capacity_delta":
            out += [{"type": "line_capacity_delta", "line_id": l, "delta_mw": d} for l, d in val.items()]
        elif key == "unit_capacity":
            out += [{"type": "plant_capacity", "plant_id": u, "p_max_mw": c} for u, c in val.items()]
        elif key == "unit_cost":
            out += [{"type": "cost_change", "plant_id": u, "cost_per_mwh": c} for u, c in val.items()]
        elif key == "force_min":
            out += [{"type": "force_output", "plant_id": u, "min_mw": m} for u, m in val.items()]
        elif key == "unit_outage":
            ids = val if isinstance(val, list) else [val]
            out += [{"type": "plant_outage", "plant_id": u} for u in ids]
        elif key == "wind_factor":
            out.append({"type": "wind_factor", "factor": val})
        else:
            raise ScenarioError(f"Unknown change key: {key}")
    repairs = intent.get("repair") or []
    for name in ([repairs] if isinstance(repairs, str) else repairs):
        if name not in ("cold_reserve", "demand_response", "line_emergency"):
            raise ScenarioError(f"Unknown repair: {name}")
        out.append({"type": name})
    if not out:
        raise ScenarioError("No change was found in the request")
    return {"name": intent.get("intent", "scenario"), "changes": out}
