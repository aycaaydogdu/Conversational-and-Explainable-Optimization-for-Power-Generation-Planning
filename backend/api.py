"""ENS491 HTTP API. Run from the project root with uvicorn backend.api:app."""

import base64
import csv
import hashlib
import hmac
import io
import json
import math
import os
import secrets
import time
from importlib import import_module
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, TypeAdapter
from starlette.concurrency import run_in_threadpool

from .clarify import OpenAIConfigurationError, OpenAIResponseError, Turn, clarify

app = FastAPI(title="ENS491 Dispatch API")
ROOT = Path(__file__).resolve().parents[1]
SYSTEM_DATA = Path(os.environ.get("ENS491_SYSTEM_DATA", ROOT / "data" / "system"))
EXAMPLES = ROOT / "data" / "examples"
FRONTEND = ROOT / "frontend" / "bitirme_basic_ui.html"
EXAMPLE_FILES = {"demand.csv", "plant_state.csv"}
HOURS = range(24)
MAX_CSV_BYTES = 1_000_000
PLANT_NUMBERS = (
    "p_min_mw", "p_max_mw", "ramp_up_mw_per_h",
    "ramp_down_mw_per_h", "cost_per_mwh",
)

LINE_COLUMNS = ("line_id", "from_region", "to_region", "capacity_mw")

def csv_rows(contents, name, required_columns):
    try:
        stream = io.StringIO(contents.decode("utf-8-sig"), newline="")
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not set(required_columns) <= set(header):
            raise ValueError(f"{name}: required columns: {', '.join(required_columns)}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{name}: invalid column count on line {reader.line_num}")
            yield {key: value.strip() for key, value in row.items()}
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError(f"{name}: expected a valid UTF-8 CSV") from exc


def index_rows(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        if not key or key in result:
            raise ValueError(f"Missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def nonnegative_number(value, field):
    try:
        if isinstance(value, bool):
            raise ValueError
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite nonnegative number") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be a finite nonnegative number")
    return number


def system_data():
    regions = index_rows(csv_rows(
        (SYSTEM_DATA / "regions.csv").read_bytes(), "regions.csv", ("region_code",)
    ), "region_code")
    plants = index_rows(csv_rows(
        (SYSTEM_DATA / "plants.csv").read_bytes(), "plants.csv",
        ("plant_id", "region_code", *PLANT_NUMBERS),
    ), "plant_id")
    if not regions or not plants:
        raise ValueError("The system CSVs must contain regions and plants")
    for plant_id, plant in plants.items():
        if plant["region_code"] not in regions:
            raise ValueError(f"Unknown region for {plant_id}")
        for field in PLANT_NUMBERS:
            plant[field] = nonnegative_number(plant[field], f"{plant_id}.{field}")
        if plant["p_min_mw"] > plant["p_max_mw"]:
            raise ValueError(f"Minimum output exceeds maximum output for {plant_id}")
    return regions, plants


def system_lines(regions):
    """Transmission lines from lines.csv. No file means the single-node model."""
    path = SYSTEM_DATA / "lines.csv"
    if not path.is_file():
        return []
    lines = index_rows(csv_rows(
        path.read_bytes(), "lines.csv", LINE_COLUMNS
    ), "line_id")
    pairs = set()
    for line_id, line in lines.items():
        a, b = line["from_region"], line["to_region"]
        if a not in regions or b not in regions:
            raise ValueError(f"Unknown region on line {line_id}")
        if a == b:
            raise ValueError(f"Line {line_id} connects a region to itself")
        pair = frozenset((a, b))
        if pair in pairs:
            raise ValueError(f"Duplicate line between {a} and {b}")
        pairs.add(pair)
        line["capacity_mw"] = nonnegative_number(line["capacity_mw"], f"{line_id}.capacity_mw")
    return [{field: line[field] for field in LINE_COLUMNS} for line in lines.values()]


def read_demand(contents, regions):
    """Return net totals, net by region and optionally gross load by region."""
    seen = set()
    by_region = {hour: {} for hour in HOURS}
    gross = {hour: {} for hour in HOURS}
    for row in csv_rows(contents, "demand.csv", ("hour", "region_code", "demand_mw")):
        hour = int(row["hour"])
        region = row["region_code"]
        key = (hour, region)
        if hour not in HOURS or region not in regions or key in seen:
            raise ValueError(f"Invalid or duplicate demand entry: hour {hour}, region {region}")
        seen.add(key)
        by_region[hour][region] = nonnegative_number(row["demand_mw"], f"demand at {key}")
        if "gross_demand_mw" in row:
            gross[hour][region] = nonnegative_number(row["gross_demand_mw"], f"gross demand at {key}")
    missing = {(hour, region) for hour in HOURS for region in regions} - seen
    if missing:
        hour, region = min(missing)
        raise ValueError(f"Missing demand for hour {hour}, region {region}")
    totals = {hour: sum(values.values()) for hour, values in by_region.items()}
    if not all(math.isfinite(total) for total in totals.values()):
        raise ValueError("Hourly demand totals must be finite")
    if gross[0] and not all(math.isfinite(sum(row.values())) for row in gross.values()):
        raise ValueError("Gross demand totals must be finite")
    return totals, by_region, gross if gross[0] else None


def demand_by_hour(contents, regions):
    """Preserve the two-value interface used by older callers."""
    totals, by_region, _ = read_demand(contents, regions)
    return totals, by_region


REVIEW_KEY = os.getenv("ENS491_REVIEW_SECRET", secrets.token_hex(32)).encode()
REVIEW_TTL_SECONDS = 900
CURRENCY = os.getenv("ENS491_COST_CURRENCY", "TRY")


class ConfirmRequest(BaseModel):
    review_token: str


def read_plants(contents, plants):
    rows = index_rows(csv_rows(
        contents, "plant_state.csv", ("plant_id", "initial_output_mw", "available")
    ), "plant_id")
    if rows.keys() != plants.keys():
        raise ValueError(
            f"Missing plant IDs: {sorted(plants.keys() - rows.keys())}. "
            f"Unknown plant IDs: {sorted(rows.keys() - plants.keys())}."
        )
    inputs = {}
    for plant_id, row in rows.items():
        if row["available"] not in {"0", "1"}:
            raise ValueError(f"{plant_id}.available must be 0 or 1")
        plant = {field: plants[plant_id][field]
                 for field in ("plant_id", "region_code", *PLANT_NUMBERS)}
        initial = row["initial_output_mw"]
        plant["available"] = row["available"] == "1"
        plant["initial_output_mw"] = validate_output(plant, initial) if initial else None
        inputs[plant_id] = plant
    return inputs


def validate_output(plant, value):
    field = f"{plant['plant_id']}.initial_output_mw"
    output = nonnegative_number(value, field)
    if output > plant["p_max_mw"]:
        raise ValueError(f"{field} exceeds p_max_mw")
    return output


def prepare_review(decision, inputs, regions, totals, by_region, lines=(), gross=None):
    blank = {plant_id for plant_id, plant in inputs.items() if plant["initial_output_mw"] is None}
    supplied = {entry.plant_id: entry.mw for entry in decision.initial_outputs}
    if len(supplied) != len(decision.initial_outputs) or supplied.keys() != blank:
        raise ValueError("Clarification must supply one value for each blank initial output")
    for plant_id, value in supplied.items():
        inputs[plant_id]["initial_output_mw"] = validate_output(inputs[plant_id], value)
    scenario = decision.scenario
    if scenario and scenario.region_code is not None and scenario.region_code not in regions:
        raise ValueError("Unknown scenario region")
    if scenario and scenario.plant_id is not None and scenario.plant_id not in inputs:
        raise ValueError("Unknown scenario plant")
    if scenario and scenario.kind == "what_if":
        for hour in range(scenario.start_hour, scenario.end_hour_exclusive):
            basis = (gross or by_region)[hour]
            changed = sum(basis.values()) if scenario.region_code is None else basis[scenario.region_code]
            revised = totals[hour] + changed * (scenario.demand_change_percent / 100)
            if not math.isfinite(revised):
                raise ValueError("Scenario demand exceeds the numerical range")
    planning_input = {
        "hours": list(HOURS), "interval_hours": 1, "currency": CURRENCY,
        "demand_mw_by_hour": totals, "demand_mw_by_region_by_hour": by_region,
        "plants": list(inputs.values()),
        "provenance": {
            "plants": "plants.csv", "demand": "demand.csv", "availability": "plant_state.csv",
            "initial_output_mw": {
                plant_id: "conversation" if plant_id in blank else "plant_state.csv"
                for plant_id in inputs
            },
        },
    }
    if gross is not None:
        planning_input["gross_demand_mw_by_region_by_hour"] = gross
        planning_input["provenance"]["gross_demand_mw"] = "demand.csv"
    if lines:
        planning_input["lines"] = [dict(line) for line in lines]
        planning_input["provenance"]["lines"] = "lines.csv"
    return {
        "planning_input": planning_input,
        "scenario_request": scenario.model_dump() if scenario else None,
    }


def make_review_token(review):
    payload = json.dumps({"expires_at": int(time.time()) + REVIEW_TTL_SECONDS,
                          "review": review}, allow_nan=False).encode()
    encoded = base64.urlsafe_b64encode(payload).decode()
    signature = hmac.new(REVIEW_KEY, encoded.encode(), hashlib.sha256).hexdigest()
    return f"{encoded}.{signature}"


def load_review_token(token):
    try:
        encoded, signature = token.split(".", 1)
        expected = hmac.new(REVIEW_KEY, encoded.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            raise ValueError("Invalid review signature")
        data = json.loads(base64.urlsafe_b64decode(encoded))
        if time.time() >= data["expires_at"]:
            raise ValueError("Expired review")
        return data["review"]
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(422, "Invalid or expired review. Prepare the dispatch again.") from exc


def downstream_function(module, name):
    path = f"{__package__}.{module}"
    try:
        return getattr(import_module(path), name)
    except ModuleNotFoundError as exc:
        if exc.name != path:
            raise
        raise HTTPException(503, f"Backend integration pending: {module}.{name}") from exc
    except AttributeError as exc:
        raise HTTPException(503, f"Backend integration pending: {module}.{name}") from exc


def to_solver_scenario(scenario):
    """Translate a clarification scenario into solver mode and a change request.

    A baseline with no scenario is strict. what_if and why_not stay strict and
    return a build_scenario request. repair does not change the input values:
    it switches the solved plan to flexible mode and sets the shortfall penalty.
    """
    if not scenario:
        return "strict", None, None
    kind = scenario.get("kind")
    if kind == "repair":
        return "flexible", scenario["shortfall_penalty_per_mwh"], None
    hours = list(range(int(scenario["start_hour"]), int(scenario["end_hour_exclusive"])))
    if kind == "what_if":
        change = {
            "type": "demand_change",
            "percent": scenario["demand_change_percent"],
            "hours": hours,
        }
        if scenario.get("region_code"):
            change["regions"] = [scenario["region_code"]]
        return "strict", None, {"name": "what_if", "changes": [change]}
    if kind == "why_not":
        return "strict", None, {"name": "why_not", "changes": [{
            "type": "force_output",
            "plant_id": scenario["plant_id"],
            "hours": hours,
            "min_mw": scenario["minimum_output_mw"],
        }]}
    raise ValueError(f"Unsupported scenario kind: {kind}")


def evidence_accepted(evidence):
    """An optimal result must be verified. An infeasible result is a valid answer."""
    if not isinstance(evidence, dict):
        return False
    status = evidence.get("status")
    if status == "infeasible":
        return True
    verification = evidence.get("verification")
    return (status == "optimal"
            and isinstance(verification, dict)
            and verification.get("verified") is True)


def compare_results(baseline, alternative):
    """Cost and per-plant energy differences. No narrative: that layer is separate."""
    base = baseline.get("summary") or {}
    alt = alternative.get("summary") or {}
    base_cost, alt_cost = base.get("total_cost"), alt.get("total_cost")
    comparable = base_cost is not None and alt_cost is not None
    base_energy = base.get("energy_mwh_by_plant") or {}
    alt_energy = alt.get("energy_mwh_by_plant") or {}
    return {
        "baseline_total_cost": base_cost,
        "alternative_total_cost": alt_cost,
        "cost_difference": None if base_cost is None or alt_cost is None else round(alt_cost - base_cost, 2),
        "energy_mwh_difference_by_plant": {
            plant_id: round(alt_energy.get(plant_id, 0.0) - base_energy.get(plant_id, 0.0), 3)
            for plant_id in sorted(set(base_energy) | set(alt_energy))
        } if comparable else {},
    }


def execute(review):
    build_model = downstream_function("model", "build_model")
    solve = downstream_function("solver", "solve")
    PlanningInputError = downstream_function("model", "PlanningInputError")
    scenario = review["scenario_request"]
    planning_input = dict(review["planning_input"])
    for field in ("demand_mw_by_hour", "demand_mw_by_region_by_hour"):
        planning_input[field] = {int(hour): value for hour, value in planning_input[field].items()}
    try:
        mode, voll, solver_scenario = to_solver_scenario(scenario)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, f"Scenario request was rejected: {exc}") from exc
    planning_input["mode"] = mode
    if voll is not None:
        planning_input["voll_per_mwh"] = voll
        start, end = scenario["start_hour"], scenario["end_hour_exclusive"]
        if not 0 <= start < end <= 24:
            raise HTTPException(422, "Invalid shortfall interval")
        planning_input["shortfall_hours"] = list(range(start, end))

    rejected = (PlanningInputError,)
    build_scenario = None
    if solver_scenario:
        build_scenario = downstream_function("scenarios", "build_scenario")
        rejected = (PlanningInputError, downstream_function("scenarios", "ScenarioError"))
    try:
        alternative_input = build_scenario(planning_input, solver_scenario) if build_scenario else None
        baseline = solve(build_model(planning_input))
        alternative = solve(build_model(alternative_input)) if alternative_input is not None else None
    except rejected as exc:
        raise HTTPException(422, str(exc)) from exc
    for evidence in (baseline, alternative) if alternative is not None else (baseline,):
        if not evidence_accepted(evidence):
            raise HTTPException(502, "Solver did not return a verified result")
    return {
        "status": "completed", "baseline": baseline, "alternative": alternative,
        "comparison": compare_results(baseline, alternative) if alternative is not None else None,
        "scenario_request": scenario,
    }


async def read_upload(upload):
    contents = await upload.read(MAX_CSV_BYTES + 1)
    if len(contents) > MAX_CSV_BYTES:
        raise HTTPException(413, "Each CSV must be at most 1 MB")
    return contents


@app.post("/dispatch")
async def dispatch(
    demand: UploadFile = File(...),
    plant_state: UploadFile = File(...),
    message: str = Form(..., min_length=1, max_length=4000),
    history: str = Form("[]", max_length=50000),
):
    """Prepare a review or return an OpenAI-generated clarification question."""
    try:
        regions, plants = await run_in_threadpool(system_data)
        lines = await run_in_threadpool(system_lines, regions)
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "System CSV configuration is missing or invalid") from exc

    demand_csv = await read_upload(demand)
    state_csv = await read_upload(plant_state)
    try:
        prior = TypeAdapter(list[Turn]).validate_json(history)
        if not message.strip() or len(prior) > 20 or len(prior) % 2:
            raise ValueError("Provide a message and at most 10 complete prior turn pairs")
        for index, turn in enumerate(prior):
            expected = "user" if index % 2 == 0 else "assistant"
            if turn.role != expected or not turn.content.strip() or len(turn.content) > 4000:
                raise ValueError("History must alternate user messages and assistant questions")
        totals, by_region, gross = read_demand(demand_csv, regions)
        inputs = read_plants(state_csv, plants)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    context = {
        "regions": sorted(regions), "plant_ids": sorted(inputs),
        "initial_outputs_missing_for": sorted(
            plant_id for plant_id, plant in inputs.items() if plant["initial_output_mw"] is None
        ),
        "currency": CURRENCY,
        "network": "regional" if lines else "single_node",
    }

    try:
        decision = await clarify([*prior, Turn(role="user", content=message)], context)
    except OpenAIConfigurationError as exc:
        raise HTTPException(503, str(exc)) from exc
    except OpenAIResponseError as exc:
        raise HTTPException(502, str(exc)) from exc

    if decision.status != "ready":
        return {"status": decision.status, "message": decision.message}

    try:
        review = prepare_review(decision, inputs, regions, totals, by_region, lines, gross)
    except ValueError as exc:
        raise HTTPException(422, f"Planning input was rejected: {exc}") from exc
    return {
        "status": "needs_confirmation", "message": decision.message,
        **review, "review_token": make_review_token(review),
    }


@app.post("/dispatch/solve")
async def solve_dispatch(request: ConfirmRequest):
    """Execute the exact review that the user confirmed."""
    review = load_review_token(request.review_token)
    return await run_in_threadpool(execute, review)


@app.get("/")
def ui():
    """Dispatch console. Same origin as /dispatch so the browser can post the CSVs."""
    if not FRONTEND.is_file():
        raise HTTPException(404, "Dispatch console is missing")
    return FileResponse(FRONTEND, headers={"Cache-Control": "no-cache"})


@app.get("/examples/{filename}")
def example_csv(filename: str):
    """Synthetic demand and plant-state files the console can load."""
    if filename not in EXAMPLE_FILES:
        raise HTTPException(404, "Unknown example file")
    path = EXAMPLES / filename
    if not path.is_file():
        raise HTTPException(404, "Example file is missing")
    return FileResponse(path, media_type="text/csv")
