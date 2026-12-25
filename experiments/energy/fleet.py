"""Fleet and demand assumptions adapted from tools/real_data/build_case.py at 2e875a0."""

import csv
from collections import defaultdict
from pathlib import Path

ASSUME = Path(__file__).resolve().parent / "assumptions"
REGIONS = [
    ("EGE", "Ege"),
    ("AKD", "Akdeniz"),
    ("DOG", "Doğu Anadolu"),
    ("GDO", "Güneydoğu Anadolu"),
    ("MAR", "Marmara"),
    ("KAR", "Karadeniz"),
    ("ICA", "İç Anadolu"),
]
# EPİAŞ generation columns that make up each modelled thermal fuel
THERMAL = {
    "gas": ("natural_gas", "lng", "fuel_oil", "naphtha"),
    "import_coal": ("import_coal",),
    "lignite": ("lignite", "black_coal", "asphaltite_coal"),
}
FUEL_CODE = {"gas": "GAS", "import_coal": "ICOAL", "lignite": "LIG"}


class CaseError(ValueError):
    """Raised when the raw day or an assumption table is not usable."""


def read(path: Path) -> list[dict]:
    if not path.exists():
        raise CaseError(f"Missing file: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def marginal_costs(assume=ASSUME) -> dict[tuple[str, str], float]:
    """TRY per MWh of electricity for each (fuel, tier) = fuel price per MWh_th / efficiency."""
    price = {
        r["fuel"]: float(r["price"]) / float(r["mwh_th_per_unit"])
        for r in read(assume / "fuel_prices.csv")
    }
    return {
        (t["fuel"], t["tier"]): price[t["fuel"]] / float(t["efficiency"])
        for t in read(assume / "fuel_tiers.csv")
    }


def build_plants(assume=ASSUME) -> list[dict]:
    """One aggregate unit per region x fuel x tier, using available (not nameplate) MW."""
    cap = {r["fuel"]: float(r["installed_mw"]) for r in read(assume / "fleet_capacity.csv")}
    shares = defaultdict(dict)
    for r in read(assume / "fuel_region_shares.csv"):
        shares[r["fuel"]][r["region_code"]] = float(r["share"])
    for fuel, s in shares.items():
        if abs(sum(s.values()) - 1) > 1e-6:
            raise CaseError(f"fuel_region_shares.csv: {fuel} shares add up to {sum(s.values())}")
    cost = marginal_costs(assume)
    plants = []
    for t in read(assume / "fuel_tiers.csv"):
        fuel = t["fuel"]
        for region, share in shares[fuel].items():
            p_max = round(cap[fuel] * share * float(t["capacity_share"]) * float(t["availability"]))
            if p_max < 1:
                continue
            ramp = max(1, round(p_max * float(t["ramp_frac_per_h"])))
            plants.append(
                {
                    "plant_id": f"{region}_{FUEL_CODE[fuel]}_{t['tier']}",
                    "region_code": region,
                    "fuel": fuel,
                    "p_min_mw": 0,
                    "p_max_mw": p_max,
                    "ramp_up_mw_per_h": ramp,
                    "ramp_down_mw_per_h": ramp,
                    "cost_per_mwh": round(cost[(fuel, t["tier"])], 1),
                }
            )
    return plants


def region_demand_shares(assume=ASSUME) -> dict[str, float]:
    by_region = defaultdict(float)
    for r in read(assume / "edas_consumption_2024.csv"):
        by_region[r["region_code"]] += float(r["total_twh"])
    total = sum(by_region.values())
    return {z: by_region[z] / total for z, _ in REGIONS}


def initial_outputs(row, plants):
    """Use the first record as the initial state, capped by available capacity."""
    initial, warnings = {}, []
    for fuel, columns in THERMAL.items():
        units = [g for g in plants if g["fuel"] == fuel]
        capacity = sum(g["p_max_mw"] for g in units)
        observed = sum(row[c] for c in columns)
        if observed > capacity:
            warnings.append(f"{fuel} hour 0: {observed:.2f} MW capped at {capacity} MW")
        for g in units:
            initial[g["plant_id"]] = round(g["p_max_mw"] * min(1, observed / capacity), 1)
    return initial, warnings
