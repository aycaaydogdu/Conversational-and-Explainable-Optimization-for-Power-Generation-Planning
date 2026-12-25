"""Tests for tools/real_data: the assumption tables, the case builder and the market comparison.

They run offline on a SYNTHETIC day (tests/fixtures/real_data_synthetic/2099-01-01), so they
check the pipeline, not real market numbers.
"""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "real_data"))
sys.path.insert(0, str(ROOT))

import build_case  # noqa: E402
import compare_market  # noqa: E402
import epias_fetch  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "real_data_synthetic"
DAY = "2099-01-01"


@pytest.fixture()
def built(tmp_path):
    assert build_case.main([DAY, "--raw", str(FIXTURE), "--out", str(tmp_path)]) == 0
    return tmp_path


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- assumption tables
def test_shares_add_up_and_regions_are_known():
    regions = {z for z, _ in build_case.REGIONS}
    shares = build_case.region_demand_shares()
    assert set(shares) == regions and sum(shares.values()) == pytest.approx(1)
    for r in rows(build_case.ASSUME / "fuel_region_shares.csv"):
        assert r["region_code"] in regions


def test_fleet_matches_installed_capacity():
    # available MW = installed MW x sum over tiers of (capacity_share x availability)
    plants = build_case.build_plants()
    cap = {r["fuel"]: float(r["installed_mw"]) for r in rows(build_case.ASSUME / "fleet_capacity.csv")}
    avail = {}
    for t in rows(build_case.ASSUME / "fuel_tiers.csv"):
        avail[t["fuel"]] = avail.get(t["fuel"], 0) + float(t["capacity_share"]) * float(t["availability"])
    for fuel in cap:
        got = sum(p["p_max_mw"] for p in plants if p["fuel"] == fuel)
        assert got == pytest.approx(cap[fuel] * avail[fuel], abs=len(plants))   # rounding per unit
    assert len({p["plant_id"] for p in plants}) == len(plants)


def test_costs_follow_fuel_price_and_efficiency():
    c = build_case.marginal_costs()
    assert c[("lignite", "A")] < c[("gas", "A")] < c[("gas", "B")] < c[("gas", "C")]
    assert c[("import_coal", "A")] < c[("import_coal", "B")]
    # gas A: 14330 TL / 10.64 MWh_th / 0.57
    assert c[("gas", "A")] == pytest.approx(14330 / 10.64 / 0.57)


# ---------------------------------------------------------------- case builder
def test_build_writes_files_the_api_accepts(built):
    from backend import api
    api.SYSTEM_DATA = built / "system"
    regions, plants = api.system_data()
    day = built / "days" / DAY
    totals, by_region = api.demand_by_hour((day / "demand.csv").read_bytes(), regions)
    inputs = api.read_plants((day / "plant_state.csv").read_bytes(), plants)
    assert len(regions) == 7 and len(inputs) == len(plants)
    actual = {int(r["hour"]): float(r["thermal_mw"]) for r in rows(day / "actual_by_fuel.csv")}
    for h in range(24):
        assert totals[h] == pytest.approx(actual[h], abs=0.11)   # thermal residual, 0.1 MW rounding
    assert not (built / "system" / "lines.csv").exists()          # single node, like the demo


def test_initial_output_is_hour_zero_actual_by_fuel(built):
    day = built / "days" / DAY
    state = {r["plant_id"]: float(r["initial_output_mw"]) for r in rows(day / "plant_state.csv")}
    actual0 = rows(day / "actual_by_fuel.csv")[0]
    for fuel in compare_market.FUELS:
        got = sum(v for pid, v in state.items() if compare_market.fuel_of(pid) == fuel)
        assert got == pytest.approx(float(actual0[fuel]), abs=2)


def test_missing_hour_is_refused(tmp_path):
    raw = tmp_path / "raw" / DAY
    raw.mkdir(parents=True)
    for name in ("consumption.csv", "generation.csv", "ptf.csv"):
        lines = (FIXTURE / DAY / name).read_text().splitlines()
        (raw / name).write_text("\n".join(lines[:-1] if name == "ptf.csv" else lines) + "\n")
    with pytest.raises(build_case.CaseError, match="hours 0..23"):
        build_case.main([DAY, "--raw", str(tmp_path / "raw"), "--out", str(tmp_path / "out")])


# ---------------------------------------------------------------- comparison
def test_compare_solves_verified_and_balances(built):
    out = compare_market.compare(built / "system", built / "days" / DAY)
    s, r = out["summary"], out["rows"]
    assert s["lp_status"] == "optimal" and s["verified"] and s["lp_mode"] == "strict"
    assert len(r) == 24 and s["hours_compared_for_price"] == 24
    for row in r:
        lp = sum(row[f"lp_{f}_mw"] for f in compare_market.FUELS)
        assert lp == pytest.approx(row["thermal_demand_mw"], abs=1)
    json.dumps(s)


def test_compare_cli_writes_outputs(built):
    assert compare_market.main([DAY, "--real", str(built)]) == 0
    day = built / "days" / DAY
    assert len(rows(day / "comparison.csv")) == 24
    assert json.loads((day / "comparison.json").read_text())["verified"] is True


# ---------------------------------------------------------------- EPİAŞ download (no network)
def test_fetch_parses_epias_items(tmp_path, monkeypatch):
    items = {
        "/v1/consumption/data/realtime-consumption":
            [{"date": f"2099-01-01T{h:02d}:00:00+03:00", "consumption": 30000 + h} for h in range(24)],
        "/v1/generation/data/realtime-generation":
            [{"date": f"2099-01-01T{h:02d}:00:00+03:00", "naturalGas": 5000, "importCoal": 8000,
              "lignite": 6000, "wind": 4000, "sun": None, "total": 23000} for h in range(24)],
        "/v1/markets/dam/data/mcp":
            [{"date": f"2099-01-01T{h:02d}:00:00+03:00", "price": 2500.5} for h in range(24)],
    }
    monkeypatch.setenv("EPIAS_USERNAME", "u")
    monkeypatch.setenv("EPIAS_PASSWORD", "p")
    monkeypatch.setattr(epias_fetch, "get_tgt", lambda u, p: "TGT-test")
    monkeypatch.setattr(epias_fetch, "post", lambda tgt, path, day: items[path])
    assert epias_fetch.main(["2099-01-01", "--out", str(tmp_path)]) == 0
    gen = rows(tmp_path / "2099-01-01" / "generation.csv")
    assert len(gen) == 24 and float(gen[5]["import_coal"]) == 8000 and float(gen[5]["sun"]) == 0
    assert float(rows(tmp_path / "2099-01-01" / "consumption.csv")[23]["consumption_mw"]) == 30023
    assert float(rows(tmp_path / "2099-01-01" / "ptf.csv")[0]["ptf_try_per_mwh"]) == 2500.5


def test_fetch_needs_credentials(monkeypatch, capsys):
    monkeypatch.delenv("EPIAS_USERNAME", raising=False)
    monkeypatch.delenv("EPIAS_PASSWORD", raising=False)
    assert epias_fetch.main(["2099-01-01"]) == 2


# ---------------------------------------------------------------- calibration steps
def test_calibration_runs_all_steps_and_keeps_tables(tmp_path):
    import calibrate
    before = {p.name: p.read_text() for p in build_case.ASSUME.glob("*.csv")}
    assert calibrate.main([DAY, "--raw", str(FIXTURE), "--out", str(tmp_path)]) == 0
    res = json.loads((tmp_path / "calibration.json").read_text())
    assert [r["step"] for r in res] == [0, 1, 2, 3]
    assert all(r["lp_status"] == "optimal" and r["verified"] for r in res)
    assert res[3]["price_mae"] <= res[2]["price_mae"]          # the fitted step never does worse
    assert {p.name: p.read_text() for p in build_case.ASSUME.glob("*.csv")} == before


# ---------------------------------------------------------------- flexible hydro and price explanation
def test_actual_by_fuel_has_dammed_hydro(built):
    day = rows(built / "days" / DAY / "actual_by_fuel.csv")
    gen = rows(FIXTURE / DAY / "generation.csv")
    assert [float(r["dammed_hydro"]) for r in day] == [float(r["dammed_hydro"]) for r in gen]


def test_flexible_hydro_uses_exactly_the_day_water(built):
    out = compare_market.compare(built / "system", built / "days" / DAY, hydro="flexible")
    s, r = out["summary"], out["rows"]
    assert s["lp_status"] == "optimal" and s["verified"] and s["hydro"] == "flexible"
    assert sum(x["lp_dammed_hydro_mw"] for x in r) == pytest.approx(sum(x["actual_dammed_hydro_mw"] for x in r), abs=1)
    lo, hi = min(x["actual_dammed_hydro_mw"] for x in r), max(x["actual_dammed_hydro_mw"] for x in r)
    assert all(lo - 1 <= x["lp_dammed_hydro_mw"] <= hi * compare_market.HYDRO_HEADROOM + 1 for x in r)
    for x in r:                                   # thermal + hydro still meets the enlarged demand
        lp = sum(x[f"lp_{f}_mw"] for f in compare_market.FUELS) + x["lp_dammed_hydro_mw"]
        assert lp == pytest.approx(x["thermal_demand_mw"], abs=1)
    assert s["water_value_try_per_mwh"] is not None
    assert all(x["price_reason"] for x in r)


def test_fixed_mode_rows_name_the_price_setter(built):
    r = compare_market.compare(built / "system", built / "days" / DAY)["rows"]
    for x in r:
        if x["price_reason"] == "marginal_plant":
            assert x["price_set_by"]


def test_explain_prices_writes_turkish_text(tmp_path):
    import calibrate
    import explain_prices
    assert calibrate.main([DAY, "--raw", str(FIXTURE), "--out", str(tmp_path)]) == 0
    hourly = tmp_path / "calibrated_hourly.csv"
    assert len(rows(hourly)) == 24
    assert explain_prices.main([DAY, "--file", str(hourly)]) == 0
    text = (tmp_path / f"price_explanation_{DAY}.md").read_text(encoding="utf-8")
    assert "fiyatı hangi santral belirledi" in text and text.count("TL/MWh, gerçek PTF") == 24


def test_hydro_report_compares_both_runs(tmp_path):
    import calibrate
    import hydro_report
    assert calibrate.main([DAY, "--raw", str(FIXTURE), "--out", str(tmp_path)]) == 0
    assert calibrate.main([DAY, "--raw", str(FIXTURE), "--out", str(tmp_path / "hydro_flexible"),
                           "--hydro", "flexible"]) == 0
    assert calibrate.HYDRO == "flexible"
    assert hydro_report.main([DAY, "--dir", str(tmp_path)]) == 0
    text = (tmp_path / "hydro_flexible" / "hydro_report.md").read_text(encoding="utf-8")
    assert DAY in text and "Su değeri" in text
    assert (tmp_path / "hydro_flexible" / "hydro_report.png").exists()
    calibrate.main([DAY, "--raw", str(FIXTURE), "--out", str(tmp_path / "again")])
    assert calibrate.HYDRO == "fixed"              # the option does not leak into the next run
