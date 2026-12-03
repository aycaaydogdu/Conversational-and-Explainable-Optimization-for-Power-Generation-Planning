"""Tests for the solver.py additions (demand_response output, infeasible hints).

    python test_solver_extra.py        (or: pytest test_solver_extra.py)

Uses highspy when it is installed. Without it, a stand-in built on SciPy's HiGHS
(linprog) is used so the tests still run; it returns values and duals the same way.
"""
import copy

import numpy as np

import solver
from model import build_model
from scenarios import build_scenario
from test_scenarios_extra import BASE

try:
    import highspy  # noqa: F401
except ImportError:
    from scipy.optimize import linprog

    def _solve_with_scipy(c, A, row_lo, row_hi, col_lo, col_hi):
        A = A.tocsr()
        eq = np.isclose(row_lo, row_hi)
        up = ~eq & np.isfinite(row_hi)
        lo = ~eq & np.isfinite(row_lo)
        import scipy.sparse as sp
        A_ub = sp.vstack([A[up], -A[lo]]).tocsr()
        b_ub = np.r_[row_hi[up], -row_lo[lo]]
        r = linprog(c, A_ub=A_ub if A_ub.shape[0] else None, b_ub=b_ub if A_ub.shape[0] else None,
                    A_eq=A[eq] if eq.any() else None, b_eq=row_lo[eq] if eq.any() else None,
                    bounds=list(zip(col_lo, col_hi)), method="highs")
        out = {"solver": "HiGHS (SciPy stand-in)", "time_ms": 0.0, "iterations": int(r.nit)}
        if r.status == 0:
            y = np.zeros(len(row_lo))
            if eq.any():
                y[eq] = r.eqlin.marginals
            m = r.ineqlin.marginals if A_ub.shape[0] else np.array([])
            y[up] += m[:up.sum()]
            y[lo] -= m[up.sum():]
            out.update(status="optimal", objective=r.fun, x=r.x, row_dual=y,
                       col_dual=r.lower.marginals + r.upper.marginals)
        elif r.status == 2:
            out["status"] = "infeasible"
        elif r.status == 3:
            out["status"] = "unbounded"
        else:
            out["status"] = "error:" + r.message
        return out

    solver._solve_highs = _solve_with_scipy


def test_base_is_optimal_and_verified():
    res = solver.solve(build_model(BASE))
    assert res["status"] == "optimal"
    assert res["verification"]["verified"], res["verification"]
    assert res["demand_response"] == [] and res["summary"]["demand_response_mwh"] == 0


def test_demand_response_is_reported():
    short = build_scenario(BASE, {"type": "plant_outage", "plant_id": "MAR_DGKC"})
    res = solver.solve(build_model(build_scenario(short, {"type": "demand_response",
                                                          "max_percent": 10})))
    assert res["status"] == "optimal" and res["verification"]["verified"]
    dr = res["demand_response"]
    assert dr, "expected demand response to be used"
    assert all(d["reduced_mw"] <= 0.10 * 300 + 1e-6 for d in dr if d["node"] == "MAR")
    s = res["summary"]
    assert abs(s["demand_response_mwh"] - sum(d["reduced_mw"] for d in dr)) < 1e-6
    assert abs(s["demand_response_cost"] - sum(d["reduced_mw"] * 8000 for d in dr)) < 1e-2


def test_demand_response_lowers_unserved_and_cost():
    short = build_scenario(BASE, {"type": "plant_outage", "plant_id": "MAR_DGKC"})
    r0 = solver.solve(build_model(short))
    r1 = solver.solve(build_model(build_scenario(short, {"type": "demand_response",
                                                         "max_percent": 10})))
    assert r1["summary"]["unserved_mwh"] < r0["summary"]["unserved_mwh"]
    assert r1["summary"]["total_cost"] < r0["summary"]["total_cost"]


def test_strict_infeasible_hint():
    pi = build_scenario(BASE, {"type": "demand_change", "percent": 100})
    pi["mode"] = "strict"
    res = solver.solve(build_model(pi))
    assert res["status"] == "infeasible"
    assert "flexible" in res["hint"]


def test_flexible_infeasible_hint_for_forced_output():
    pi = copy.deepcopy(BASE)
    pi["demand_mw_by_region_by_hour"] = {t: {"MAR": 10.0, "EGE": 10.0, "ICA": 10.0} for t in pi["hours"]}
    pi["demand_mw_by_hour"] = {t: 30.0 for t in pi["hours"]}
    res = solver.solve(build_model(pi))           # EGE_LINY must make at least 50 MW
    assert res["status"] == "infeasible"
    assert "minimum outputs" in res["hint"]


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
