"""Shared test setup.

Here we put backend/ on the import path (api.py imports model/solver as plain
modules) and build a planning_input the same way api.py describes it, from the
example CSVs. Plant parameters below are test values only; they do not replace
data/system/plants.csv.
"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

EXAMPLES = ROOT / "data" / "examples"

# test-only plant parameters (P01..P07 follow the region order of demand.csv)
TEST_PLANTS = {
    "P01": ("EGE", 30, 140, 25, 2200), "P02": ("AKD", 30, 120, 25, 2400),
    "P03": ("DOG", 0, 130, 40, 1100), "P04": ("GDO", 0, 110, 40, 1150),
    "P05": ("MAR", 40, 150, 35, 2900), "P06": ("KAR", 0, 90, 40, 1200),
    "P07": ("ICA", 20, 120, 35, 3000),
}

TEST_LINES = [("MAR-EGE", "MAR", "EGE", 30), ("MAR-ICA", "MAR", "ICA", 30),
              ("MAR-KAR", "MAR", "KAR", 30), ("EGE-AKD", "EGE", "AKD", 30),
              ("EGE-ICA", "EGE", "ICA", 30), ("AKD-ICA", "AKD", "ICA", 30),
              ("AKD-GDO", "AKD", "GDO", 30), ("ICA-KAR", "ICA", "KAR", 30),
              ("ICA-DOG", "ICA", "DOG", 40), ("KAR-DOG", "KAR", "DOG", 30),
              ("DOG-GDO", "DOG", "GDO", 30)]


def example_planning_input(with_lines=False):
    by_region, total = {}, {}
    with open(EXAMPLES / "demand.csv", newline="") as f:
        for r in csv.DictReader(f):
            t = int(r["hour"])
            by_region.setdefault(t, {})[r["region_code"]] = float(r["demand_mw"])
    for t, r in by_region.items():
        total[t] = sum(r.values())
    with open(EXAMPLES / "plant_state.csv", newline="") as f:
        state = {r["plant_id"]: r for r in csv.DictReader(f)}
    plants = []
    for pid, (z, pmin, pmax, ramp, cost) in TEST_PLANTS.items():
        plants.append({"plant_id": pid, "region_code": z, "p_min_mw": pmin, "p_max_mw": pmax,
                       "ramp_up_mw_per_h": ramp, "ramp_down_mw_per_h": ramp, "cost_per_mwh": cost,
                       "available": state[pid]["available"] == "1",
                       "initial_output_mw": float(state[pid]["initial_output_mw"])})
    pi = {"hours": sorted(total), "interval_hours": 1, "currency": "TRY",
          "demand_mw_by_hour": total, "demand_mw_by_region_by_hour": by_region,
          "plants": plants, "provenance": {"demand": "data/examples/demand.csv"}}
    if with_lines:
        pi["lines"] = [{"line_id": i, "from_region": a, "to_region": b, "capacity_mw": c}
                       for i, a, b, c in TEST_LINES]
    return pi


@pytest.fixture
def pi_system():
    return example_planning_input(with_lines=False)


@pytest.fixture
def pi_regional():
    return example_planning_input(with_lines=True)


def plant(pid, z, cost, pmax, p0, pmin=0, ramp=1000, available=True):
    return {"plant_id": pid, "region_code": z, "p_min_mw": pmin, "p_max_mw": pmax,
            "ramp_up_mw_per_h": ramp, "ramp_down_mw_per_h": ramp, "cost_per_mwh": cost,
            "available": available, "initial_output_mw": p0}


def tiny(by_region, plants, lines=None, mode="flexible"):
    hours = sorted(by_region)
    pi = {"hours": hours, "interval_hours": 1, "currency": "TRY",
          "demand_mw_by_hour": {t: sum(by_region[t].values()) for t in hours},
          "demand_mw_by_region_by_hour": by_region, "plants": plants, "mode": mode}
    if lines:
        pi["lines"] = lines
    return pi
