# LP'yi çözücüye gönderir, sonucu ve çözüm durumunu döndürür

"""Solver and evidence for the LP built by model.py.


    result = solve(lp)     # -> plain dict, JSON-serialisable

Here we solve the LP with HiGHS and turn the raw solution into the evidence the
UI shows and the LLM explains. Every number in the result comes from the solver;
nothing is estimated. If you add another solver (OR-Tools, cuOpt, our own PDLP),
give it the same signature as _solve_highs.

RESULT
  status        "optimal" | "infeasible" | "unbounded" | "error:..."
  network/mode  copied from the LP
  solver        name, time_ms, iterations
  summary       total cost, energy by plant, highest price, counts
  verification  constraint violations, primal/dual objective, duality gap, verified
  prices        [{node, hour, price_per_mwh}]       node = region code or "SYSTEM"
  generation    [{plant_id, region_code, hour, output_mw, cost_per_mwh, reduced_cost, state}]
  flows         [{line_id, hour, flow_mw, direction, capacity_mw, congested, shadow_price}]
  binding_ramps [{plant_id, hour, side, value_per_mw}]
  unserved      [{node, hour, unserved_mw}]       flexible mode only
  warnings      input warnings from model.validate
  provenance    passed through from the planning input
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import scipy.sparse as sp

TOL = 1e-6
INF = float("inf")


# ---------------------------------------------------------------- HiGHS adapter
def _solve_highs(c, A, row_lo, row_hi, col_lo, col_hi) -> dict:
    """Here we pass a sparse LP to HiGHS (dual simplex) and read back values and duals."""
    import highspy

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    m = highspy.HighsLp()
    m.num_col_, m.num_row_ = len(c), len(row_lo)
    big = highspy.kHighsInf
    m.col_cost_ = c
    m.col_lower_ = np.where(np.isinf(col_lo), -big, col_lo)
    m.col_upper_ = np.where(np.isinf(col_hi), big, col_hi)
    m.row_lower_ = np.where(np.isinf(row_lo), -big, row_lo)
    m.row_upper_ = np.where(np.isinf(row_hi), big, row_hi)
    A = sp.csc_matrix(A)
    m.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    m.a_matrix_.start_, m.a_matrix_.index_, m.a_matrix_.value_ = A.indptr, A.indices, A.data
    h.passModel(m)
    t0 = time.perf_counter()
    h.run()
    ms = (time.perf_counter() - t0) * 1000
    st = h.getModelStatus()
    out = {"solver": f"HiGHS {h.version()}", "time_ms": ms,
           "iterations": int(getattr(h.getInfo(), "simplex_iteration_count", 0) or 0)}
    if st == highspy.HighsModelStatus.kOptimal:
        s = h.getSolution()
        out.update(status="optimal", objective=h.getObjectiveValue(), x=np.array(s.col_value),
                   row_dual=np.array(s.row_dual), col_dual=np.array(s.col_dual))
    elif st == highspy.HighsModelStatus.kInfeasible:
        out["status"] = "infeasible"
    elif st == highspy.HighsModelStatus.kUnbounded:
        out["status"] = "unbounded"
    else:
        out["status"] = "error:" + h.modelStatusToString(st)
    return out


def _simplest_flows(lp, raw, rel_tol=1e-10) -> np.ndarray:
    """Final stage: keep cost at its optimum and minimise total |flow|.

    When neighbouring prices are equal, flows have many optimal values (even circular
    ones). This picks the simplest pattern at the same cost; prices stay from the cost solve.
    """
    fcols = [j for (g, _), j in lp.cols.items() if g == "f"]
    if not fcols:
        return raw["x"]
    n, m, k = len(lp.c), len(lp.row_lo), len(fcols)
    A = lp.A.tocoo()
    ri, ci, v = list(A.row), list(A.col), list(A.data)
    for q, j in enumerate(fcols):                       # t_q >= |f_j|
        ri += [m + 2 * q] * 2 + [m + 2 * q + 1] * 2
        ci += [j, n + q, j, n + q]
        v += [1.0, -1.0, -1.0, -1.0]
    for j in np.nonzero(lp.c)[0]:                       # c'x <= z*
        ri.append(m + 2 * k); ci.append(int(j)); v.append(float(lp.c[j]))
    z = raw["objective"]
    r2 = _solve_highs(np.r_[np.zeros(n), np.ones(k)],
                      sp.csc_matrix((v, (ri, ci)), shape=(m + 2 * k + 1, n + k)),
                      np.r_[lp.row_lo, np.full(2 * k, -INF), -INF],
                      np.r_[lp.row_hi, np.zeros(2 * k), z + rel_tol * max(1.0, abs(z))],
                      np.r_[lp.col_lo, np.zeros(k)], np.r_[lp.col_hi, np.full(k, INF)])
    return r2["x"][:n] if r2["status"] == "optimal" else raw["x"]


def _dual_objective(lp, y) -> float:
    """Here we compute the dual objective; equal to the primal objective = proven optimal."""
    d = lp.c - lp.A.T @ y
    total = sum(yi * (lp.row_lo[i] if yi > 0 else lp.row_hi[i]) for i, yi in enumerate(y) if abs(yi) > 1e-12)
    total += sum(dj * (lp.col_lo[j] if dj > 0 else lp.col_hi[j]) for j, dj in enumerate(d) if abs(dj) > 1e-9)
    return float(total)


# ---------------------------------------------------------------- public entry point
def _dispatch(lp):
    """Minimise lost load before cost so a cheap penalty cannot buy avoidable cuts."""
    if lp.mode == "strict":
        return lp, _solve_highs(lp.c, lp.A, lp.row_lo, lp.row_hi, lp.col_lo, lp.col_hi)

    shortage = np.zeros_like(lp.c)
    for (group, _), j in lp.cols.items():
        if group == "u":
            shortage[j] = 1
    first = _solve_highs(shortage, lp.A, lp.row_lo, lp.row_hi, lp.col_lo, lp.col_hi)
    if first["status"] != "optimal":
        return lp, first

    # Keep the extra equality in the LP for dual verification and flow tie-breaking.
    minimum = max(0.0, first["objective"])
    lp = replace(lp, A=sp.vstack([lp.A, sp.csr_matrix(shortage)], format="csc"),
                 row_lo=np.r_[lp.row_lo, minimum], row_hi=np.r_[lp.row_hi, minimum],
                 row_names=lp.row_names + ["minimum_shortfall"],
                 rows={**lp.rows, ("minimum_shortfall", ()): len(lp.row_lo)})
    raw = _solve_highs(lp.c, lp.A, lp.row_lo, lp.row_hi, lp.col_lo, lp.col_hi)
    if raw["status"] == "optimal":
        # A demand change moves both the balance RHS and the minimum loss
        # used as the cost LP's last RHS. Keep the original dual for its proof.
        raw["loss_dual"] = first["row_dual"]
        raw["loss_bound_dual"] = first["col_dual"]
    raw["time_ms"] += first["time_ms"]
    raw["iterations"] += first["iterations"]
    return lp, raw


def solve(lp) -> dict:
    """Here we solve the LP and return the evidence as a plain dict."""
    lp, raw = _dispatch(lp)
    out = {"status": raw["status"], "network": lp.network, "mode": lp.mode,
           "currency": lp.currency,
           "solver": {"name": raw["solver"], "time_ms": round(raw["time_ms"], 2),
                      "iterations": raw["iterations"]},
           "warnings": list(lp.warnings), "provenance": lp.provenance}
    if raw["status"] != "optimal":
        if raw["status"] == "infeasible":
            out["hint"] = ("No feasible dispatch. Check mandatory output, available capacity, "
                           "ramp limits, line limits and the hours allowed for shortfall.")
        return out

    x = _simplest_flows(lp, raw)
    y, rc = raw["row_dual"], raw["col_dual"]
    price = {}
    for n in lp.nodes:
        for t in lp.hours:
            i = lp.rows[("balance", (n, t))]
            value = float(y[i])
            if lp.mode == "flexible":
                j = lp.cols[("u", (n, t))]
                # Where allowed, u <= demand also moves with the load.
                bound = lp.col_hi[j] > 0
                loss_rate = raw["loss_dual"][i]
                if bound:
                    value += min(0.0, rc[j])
                    loss_rate += min(0.0, raw["loss_bound_dual"][j])
                value += y[-1] * loss_rate
            price[n, t] = float(value)

    # --- generation with a state label per plant-hour
    generation = []
    for g in lp.plants:
        for t in lp.hours:
            j = lp.cols[("p", (g["plant_id"], t))]
            lo, hi = lp.col_lo[j], lp.col_hi[j]
            state = ("unavailable" if hi <= TOL else "at_max" if x[j] >= hi - TOL
                     else "at_min" if x[j] <= lo + TOL else "marginal")
            generation.append({"plant_id": g["plant_id"], "region_code": g["region_code"],
                               "hour": t, "output_mw": round(float(x[j]), 3),
                               "cost_per_mwh": g["cost_per_mwh"],
                               "reduced_cost": round(float(rc[j]), 3), "state": state})

    # --- ramp limits that bind (non-zero dual on the ranged row)
    ramps = []
    for g in lp.plants:
        for t in lp.hours:
            i = lp.rows.get(("ramp", (g["plant_id"], t)))
            if i is not None and abs(y[i]) > TOL:
                ramps.append({"plant_id": g["plant_id"], "hour": t,
                              "side": "up" if y[i] < 0 else "down",
                              "value_per_mw": round(abs(float(y[i])), 3)})

    # --- flows (regional mode): congested = at its limit AND prices at its ends differ
    flows = []
    for ln in lp.lines:
        a, b = ln["from_region"], ln["to_region"]
        for t in lp.hours:
            f = float(x[lp.cols[("f", (ln["line_id"], t))]])
            at_limit = ln["capacity_mw"] > TOL and abs(f) >= ln["capacity_mw"] - 1e-3
            spread = abs(price[(b, t)] - price[(a, t)])
            flows.append({"line_id": ln["line_id"], "hour": t, "flow_mw": round(abs(f), 3),
                          "direction": (f"{a}->{b}" if f >= 0 else f"{b}->{a}") if abs(f) > TOL else "",
                          "capacity_mw": ln["capacity_mw"],
                          "congested": bool(at_limit and spread > 1e-3),
                          "shadow_price": round(spread, 3) if at_limit else 0.0})

    # --- unserved demand (flexible mode): this is the feasibility diagnosis
    unserved = []
    lost_energy = 0.0
    if lp.mode == "flexible":
        for n in lp.nodes:
            for t in lp.hours:
                u = float(x[lp.cols[("u", (n, t))]])
                lost_energy += float(u)
                if u > TOL:
                    unserved.append({"node": n, "hour": t, "unserved_mw": round(float(u), 6)})

    # --- verification: feasible within tolerance and provably optimal?
    Ax = lp.A @ x
    row_viol = float(max(np.max(lp.row_lo - Ax, initial=0), np.max(Ax - lp.row_hi, initial=0), 0))
    col_viol = float(max(np.max(lp.col_lo - x, initial=0), np.max(x - lp.col_hi, initial=0), 0))
    dual_obj = _dual_objective(lp, y)
    primal = float(lp.c @ x)
    gap = abs(primal - dual_obj) / max(1.0, abs(primal))
    flows_changed = any(abs(x[j] - raw["x"][j]) > 1e-3 for (g, _), j in lp.cols.items() if g == "f")

    energy: dict[str, float] = {}
    for r in generation:
        energy[r["plant_id"]] = energy.get(r["plant_id"], 0.0) + r["output_mw"]
    peak = max(price, key=price.get)
    out.update({
        "summary": {"total_cost": round(primal, 2),
                    "energy_mwh_by_plant": {k: round(v, 3) for k, v in energy.items()},
                    "highest_price": {"node": peak[0], "hour": peak[1],
                                      "price_per_mwh": round(price[peak], 3)},
                    "congested_line_hours": sum(f["congested"] for f in flows),
                    "binding_ramp_limits": len(ramps),
                    "unserved_mwh": round(lost_energy, 6)},
        "verification": {"max_row_violation": row_viol, "max_bound_violation": col_viol,
                         "primal_objective": round(primal, 2),
                         "dual_objective": round(dual_obj, 2), "relative_duality_gap": gap,
                         "alternative_flow_patterns": flows_changed,
                         "verified": row_viol < 1e-4 and col_viol < 1e-4 and gap < 1e-7},
        "prices": [{"node": n, "hour": t, "price_per_mwh": round(p, 3)} for (n, t), p in price.items()],
        "generation": generation, "flows": flows, "binding_ramps": ramps, "unserved": unserved,
    })
    return out
