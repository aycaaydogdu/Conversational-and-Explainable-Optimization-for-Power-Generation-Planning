"""Compute the three experiment metrics from evidence only. No solver or LLM calls."""

from decimal import Decimal


def calculate(kind, evidence):
    def value(key):
        item = evidence[key]
        return None if item is None else Decimal(str(item))

    if kind == "balance":
        thermal = value("required_mw") - value("nonthermal_mw") - value("net_import_mw")
        plan = value("planned_thermal_mw")
        domestic = None if plan is None else value("nonthermal_mw") + plan
        result = dict(
            thermal_required_mw=thermal,
            planned_domestic_mw=domestic,
            unserved_mw=None if plan is None else max(0, thermal - plan),
            planned_minus_recorded_mw=None
            if domestic is None
            else domestic - value("recorded_domestic_mw"),
        )
    elif kind == "daily":
        requirement = value("required_mwh")
        production = value("planned_domestic_mwh")
        served = None if production is None else production + value("net_import_mwh")
        result = dict(
            change_mwh=requirement - value("base_required_mwh"),
            served_mwh=served,
            unserved_mwh=None if served is None else max(0, requirement - served),
        )
    elif kind == "regional":
        gross = Decimal(str(evidence["regional_gross_mw"][evidence["target"]]))
        need = value("system_thermal_required_mw") + gross * value("change_percent") / 100
        result = dict(
            new_thermal_required_mw=need,
            capacity_excess_mw=max(0, need - value("available_thermal_mw")),
        )
    else:
        raise ValueError(f"Unknown calculation {kind}")
    return {k: None if v is None else float(v) for k, v in result.items()}
