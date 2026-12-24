# 24 saatlik LP'nin amaç fonksiyonunu ve kısıtlarını kurar

"""LP model for day-ahead generation planning.

    lp = build_model(planning_input)      # this file
    result = solver.solve(lp)             # solver.py

INPUT CONTRACT (the confirmed dict that api.py sends, see "Efe için" note)
    hours                         [0, 1, ..., 23]
    interval_hours                1
    currency                      "TRY"
    demand_mw_by_hour             {hour: total MW}
    demand_mw_by_region_by_hour   {hour: {region_code: MW}}
    plants                        [{plant_id, region_code, p_min_mw, p_max_mw,
                                    ramp_up_mw_per_h, ramp_down_mw_per_h,
                                    cost_per_mwh, available, initial_output_mw}, ...]
    provenance                    where each value came from (passed through untouched)
  optional:
    lines                         [{line_id, from_region, to_region, capacity_mw}, ...]
    mode                          "flexible" (default) | "strict"
    voll_per_mwh                  cost of unserved demand, default 25000
    shortfall_hours               flexible mode only, defaults to all planning hours

HOW THE NETWORK IS MODELLED
  - No `lines` given  -> "system" mode: one balance per hour with demand_mw_by_hour
                         (the whole country as one node).
  - `lines` given     -> "regional" mode: one balance per region-hour with
                         demand_mw_by_region_by_hour, flows limited by line capacity.

MODES
  - flexible: minimise total unserved energy in authorised hours, then cost.
    Excess generation and shortages outside those hours can still be infeasible.
  - strict:   no unserved demand; if demand cannot be met, the LP is infeasible.

Each constraint group is its own function below. New groups (reserve, hydro budget,
storage, renewables) are added as new functions; existing ones do not change.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

INF = float("inf")
DEFAULT_VOLL = 25000.0

PLANT_FIELDS = ("plant_id", "region_code", "p_min_mw", "p_max_mw", "ramp_up_mw_per_h",
                "ramp_down_mw_per_h", "cost_per_mwh", "available", "initial_output_mw")
LINE_FIELDS = ("line_id", "from_region", "to_region", "capacity_mw")


class PlanningInputError(ValueError):
    """Raised when the planning input is incomplete or inconsistent.

    The message is written so api.py can show it to the user as it is.
    """


@dataclass
class LP:
    """Solver-independent LP:  min c'x  s.t.  row_lo <= A x <= row_hi,  col_lo <= x <= col_hi."""
    c: np.ndarray
    A: sp.csc_matrix
    row_lo: np.ndarray
    row_hi: np.ndarray
    col_lo: np.ndarray
    col_hi: np.ndarray
    col_names: list[str]
    row_names: list[str]
    cols: dict                      # (group, key) -> column index, e.g. ("p", ("P01", 18))
    rows: dict                      # (group, key) -> row index,    e.g. ("balance", ("MAR", 18))
    network: str                    # "system" | "regional"
    mode: str                       # "flexible" | "strict"
    nodes: list[str]                # balance nodes: ["SYSTEM"] or the region codes
    hours: list[int]
    plants: list[dict]
    lines: list[dict]
    demand: dict                    # (node, hour) -> MW actually used in the balance rows
    currency: str = "TRY"
    provenance: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- input checks
def _hour_map(d: dict, name: str) -> dict:
    # Here we accept hour keys as int or str (JSON turns int keys into strings)
    try:
        return {int(k): v for k, v in d.items()}
    except (TypeError, ValueError, AttributeError):
        raise PlanningInputError(f"'{name}' must be a dict keyed by hour") from None


def validate(planning_input: dict) -> dict:
    """Here we check the planning input and return a cleaned copy.

    Hard problems raise PlanningInputError. Soft problems (e.g. demand above
    capacity) become warnings: the flexible model will show the gap.
    """
    pi = planning_input
    for key in ("hours", "demand_mw_by_hour", "demand_mw_by_region_by_hour", "plants"):
        if key not in pi:
            raise PlanningInputError(f"Planning input is missing '{key}'")
    hours = sorted(int(h) for h in pi["hours"])
    if not hours or hours != list(range(hours[0], hours[0] + len(hours))):
        raise PlanningInputError(f"Hours must be consecutive, got {hours}")
    if float(pi.get("interval_hours", 1)) != 1.0:
        raise PlanningInputError("Only 1-hour intervals are supported for now")

    total = _hour_map(pi["demand_mw_by_hour"], "demand_mw_by_hour")
    by_region = {t: {z: float(v) for z, v in r.items()}
                 for t, r in _hour_map(pi["demand_mw_by_region_by_hour"],
                                       "demand_mw_by_region_by_hour").items()}
    warnings = []
    for t in hours:
        if t not in total:
            raise PlanningInputError(f"No total demand for hour {t}")
        if float(total[t]) < 0:
            raise PlanningInputError(f"Negative demand in hour {t}")
        if t in by_region:
            s = sum(by_region[t].values())
            if abs(s - float(total[t])) > 1e-6 * max(1.0, s):
                warnings.append(f"Hour {t}: regional demands add up to {s:.1f} MW but the "
                                f"total is {float(total[t]):.1f} MW")
    regions = sorted({z for r in by_region.values() for z in r})

    plants = []
    for p in pi["plants"]:
        missing = [f for f in PLANT_FIELDS if f not in p]
        if missing:
            raise PlanningInputError(f"Plant {p.get('plant_id', '?')} is missing {missing}")
        q = {f: p[f] for f in PLANT_FIELDS}
        # optional, set by scenarios.force_output: {hour: minimum MW}
        q["min_output_by_hour"] = {int(t): float(m) for t, m in p.get("min_output_by_hour", {}).items()}
        for f in PLANT_FIELDS[2:]:
            if f != "available":
                q[f] = float(q[f])
        q["available"] = bool(q["available"])
        pid = q["plant_id"]
        if not 0 <= q["p_min_mw"] <= q["p_max_mw"]:
            raise PlanningInputError(f"Plant {pid}: need 0 <= p_min_mw <= p_max_mw")
        if q["ramp_up_mw_per_h"] < 0 or q["ramp_down_mw_per_h"] < 0:
            raise PlanningInputError(f"Plant {pid}: ramp limits cannot be negative")
        if q["available"] and not q["p_min_mw"] - 1e-9 <= q["initial_output_mw"] <= q["p_max_mw"] + 1e-9:
            raise PlanningInputError(
                f"Plant {pid}: initial output {q['initial_output_mw']} MW is outside "
                f"[{q['p_min_mw']}, {q['p_max_mw']}] MW")
        for hour, minimum in q["min_output_by_hour"].items():
            if hour not in hours or not np.isfinite(minimum) or minimum < 0:
                raise PlanningInputError(f"Plant {pid}: invalid minimum for hour {hour}")
            capacity = q["p_max_mw"] if q["available"] else 0.0
            if minimum > capacity:
                warnings.append(f"Plant {pid}, hour {hour}: requested minimum {minimum:g} MW "
                                f"exceeds available capacity {capacity:g} MW")
        if regions and q["region_code"] not in regions:
            warnings.append(f"Plant {pid} is in region {q['region_code']}, which has no demand")
        plants.append(q)
    if len({p["plant_id"] for p in plants}) != len(plants):
        raise PlanningInputError("Plant ids are not unique")

    lines = []
    for ln in pi.get("lines") or []:
        missing = [f for f in LINE_FIELDS if f not in ln]
        if missing:
            raise PlanningInputError(f"Line {ln.get('line_id', '?')} is missing {missing}")
        q = {f: ln[f] for f in LINE_FIELDS}
        q["capacity_mw"] = float(q["capacity_mw"])
        for z in (q["from_region"], q["to_region"]):
            if z not in regions:
                raise PlanningInputError(f"Line {q['line_id']} uses unknown region {z}")
        lines.append(q)
    if lines:
        for t in hours:
            for z in regions:
                if z not in by_region.get(t, {}):
                    raise PlanningInputError(f"No demand for region {z} in hour {t}")

    cap = sum(p["p_max_mw"] for p in plants if p["available"])
    for t in hours:
        if float(total[t]) > cap:
            warnings.append(f"Hour {t}: demand {float(total[t]):.0f} MW is above available "
                            f"capacity {cap:.0f} MW")

    mode = pi.get("mode", "flexible")
    if mode not in ("flexible", "strict"):
        raise PlanningInputError("mode must be 'flexible' or 'strict'")
    allowed = set(pi.get("shortfall_hours", hours))
    if not allowed.issubset(hours):
        raise PlanningInputError("Shortfall hours must lie within the planning horizon")
    voll = float(pi.get("voll_per_mwh", DEFAULT_VOLL))
    if mode == "flexible" and (not np.isfinite(voll) or voll <= 0):
        raise PlanningInputError("Shortfall penalty must be finite and positive")
    return {"hours": hours, "total": {t: float(total[t]) for t in hours}, "by_region": by_region,
            "regions": regions, "plants": plants, "lines": lines, "mode": mode,
            "voll": voll, "shortfall_hours": allowed,
            "currency": pi.get("currency", "TRY"), "provenance": pi.get("provenance", {}),
            "warnings": warnings}


# ---------------------------------------------------------------- builder
class _Builder:
    """Here we collect columns, rows and matrix entries, then freeze them into an LP."""

    def __init__(self):
        self.c, self.lo, self.hi, self.cn = [], [], [], []
        self.rlo, self.rhi, self.rn = [], [], []
        self.ri, self.ci, self.v = [], [], []
        self.cols, self.rows = {}, {}

    def col(self, group, key, cost, lo, hi):
        j = len(self.c)
        self.c.append(cost); self.lo.append(lo); self.hi.append(hi)
        self.cn.append(f"{group}[{','.join(map(str, key))}]")
        self.cols[(group, key)] = j
        return j

    def row(self, group, key, lo, hi, entries):
        i = len(self.rlo)
        self.rlo.append(lo); self.rhi.append(hi)
        self.rn.append(f"{group}[{','.join(map(str, key))}]")
        self.rows[(group, key)] = i
        for j, coef in entries:
            self.ri.append(i); self.ci.append(j); self.v.append(coef)
        return i


# ---------------------------------------------------------------- variables
def _add_generation(b, v):
    # Here we add p[g,t]: output of each plant in each hour, within its capacity.
    # An unavailable plant is fixed at zero for the whole day.
    # A scenario may also force an hourly minimum (min_output_by_hour, used by why-not).
    for g in v["plants"]:
        lo, hi = (g["p_min_mw"], g["p_max_mw"]) if g["available"] else (0.0, 0.0)
        for t in v["hours"]:
            key = (g["plant_id"], t)
            j = b.col("p", key, g["cost_per_mwh"], lo, hi)
            # A conflicting request must make the counterfactual infeasible.
            forced = g["min_output_by_hour"].get(t, 0.0)
            if forced > lo:
                b.row("forced_min", key, forced, INF, [(j, 1.0)])


def _add_flows(b, v):
    # Here we add f[l,t]: flow on each line, positive from_region -> to_region, limited both ways
    for ln in v["lines"]:
        for t in v["hours"]:
            b.col("f", (ln["line_id"], t), 0.0, -ln["capacity_mw"], ln["capacity_mw"])


def _add_unserved(b, v, nodes, demand):
    # Here we add u[n,t]: demand we fail to serve, priced at VOLL (flexible mode only)
    for n in nodes:
        for t in v["hours"]:
            limit = demand[(n, t)] if t in v["shortfall_hours"] else 0.0
            b.col("u", (n, t), v["voll"], 0.0, limit)


# ---------------------------------------------------------------- constraints
def _balance(b, v, nodes, demand, regional):
    # 1. Here we make generation (+ inflow - outflow) (+ unserved) equal demand at every
    #    node and hour. The dual of this row is the price at that node and hour.
    for n in nodes:
        for t in v["hours"]:
            e = [(b.cols[("p", (g["plant_id"], t))], 1.0) for g in v["plants"]
                 if not regional or g["region_code"] == n]
            if regional:
                e += [(b.cols[("f", (ln["line_id"], t))], 1.0) for ln in v["lines"] if ln["to_region"] == n]
                e += [(b.cols[("f", (ln["line_id"], t))], -1.0) for ln in v["lines"] if ln["from_region"] == n]
            if v["mode"] == "flexible":
                e.append((b.cols[("u", (n, t))], 1.0))
            b.row("balance", (n, t), demand[(n, t)], demand[(n, t)], e)


def _ramping(b, v):
    # 4. Here we limit how fast a plant changes output: -ramp_down <= p[t] - p[t-1] <= ramp_up.
    #    For the first hour, p[t-1] is initial_output_mw (the hour before hour 0).
    #    One ranged row per plant-hour; the sign of its dual tells which side binds.
    t0 = v["hours"][0]
    for g in v["plants"]:
        if not g["available"]:
            continue
        gid, up, dn = g["plant_id"], g["ramp_up_mw_per_h"], g["ramp_down_mw_per_h"]
        for t in v["hours"]:
            j = b.cols[("p", (gid, t))]
            if t == t0:
                p0 = g["initial_output_mw"]
                b.row("ramp", (gid, t), p0 - dn, p0 + up, [(j, 1.0)])
            else:
                b.row("ramp", (gid, t), -dn, up, [(j, 1.0), (b.cols[("p", (gid, t - 1))], -1.0)])


def build_model(planning_input: dict) -> LP:
    """Here we build the base LP from the confirmed planning input (see INPUT CONTRACT)."""
    v = validate(planning_input)
    regional = bool(v["lines"])
    if regional:
        nodes = v["regions"]
        demand = {(z, t): float(v["by_region"][t][z]) for z in nodes for t in v["hours"]}
    else:
        nodes = ["SYSTEM"]
        demand = {("SYSTEM", t): v["total"][t] for t in v["hours"]}

    b = _Builder()
    _add_generation(b, v)
    if regional:
        _add_flows(b, v)
    if v["mode"] == "flexible":
        _add_unserved(b, v, nodes, demand)
    _balance(b, v, nodes, demand, regional)
    _ramping(b, v)

    A = sp.csc_matrix((b.v, (b.ri, b.ci)), shape=(len(b.rlo), len(b.c)))
    return LP(np.array(b.c, float), A, np.array(b.rlo, float), np.array(b.rhi, float),
              np.array(b.lo, float), np.array(b.hi, float), b.cn, b.rn, b.cols, b.rows,
              "regional" if regional else "system", v["mode"], nodes, v["hours"],
              v["plants"], v["lines"], demand, v["currency"], v["provenance"], v["warnings"])
