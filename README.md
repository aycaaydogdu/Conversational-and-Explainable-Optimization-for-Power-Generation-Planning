# Conversational and Explainable Optimization for Power Generation Planning

ENS491 day-ahead economic dispatch. An engineer uploads demand and plant state, describes the request in conversation, confirms the interpreted plan, and receives a verified linear-program solution: cost, generation, prices, binding ramps, and any unmet demand.

The conversation does not invent numbers. OpenAI only turns the transcript into a typed request. HiGHS solves the LP, and every figure in the result comes from that solution.

## Request flow

1. `POST /dispatch` reads `data/system/regions.csv` and `data/system/plants.csv`, plus the uploaded `demand.csv` and `plant_state.csv`.
2. `backend/clarify.py` sends the transcript to the OpenAI Responses API. It either asks one clarifying question or returns a ready review: filled initial outputs and, optionally, one scenario.
3. A ready review is signed into a `review_token` that expires after 15 minutes.
4. `POST /dispatch/solve` loads that exact review, builds the LP in `backend/model.py`, and solves it in `backend/solver.py`.
5. A what-if or why-not request is solved twice: the confirmed baseline, then a copy produced by `backend/scenarios.py`. The response includes the cost and per-plant energy difference. A repair request solves one flexible plan and allows unmet demand at the stated penalty.

A baseline, what-if, or why-not plan is solved in **strict** mode: unmet demand makes the LP infeasible. A repair plan in **flexible** mode first minimizes unmet MWh within the approved hours and then minimizes cost at that minimum. The penalty still enters reported cost. Shortfall outside the approved interval is forbidden. Surplus production or a shortfall outside the interval can make a repair infeasible.

Without transmission lines, the LP treats the system as one node and balances `demand_mw_by_hour`. Regional balances, line flows, and congestion are built only when `planning_input` contains `lines`. The HTTP layer loads `lines.csv` when present in the system data directory.

## Layout

| Path | Role |
|---|---|
| `backend/api.py` | FastAPI app: CSV checks, review token, solve |
| `backend/clarify.py` | Conversation to a typed dispatch request |
| `backend/model.py` | 24-hour LP: generation, balance, ramps, optional lines and unmet demand |
| `backend/solver.py` | HiGHS solve plus prices, flows, ramps, and a verification record |
| `backend/scenarios.py` | Copies the planning input and applies one or more changes |
| `data/system/` | Fixed region and plant data |
| `data/examples/` | Example demand and plant-state uploads |
| `frontend/bitirme_basic_ui.html` | Dispatch console, served at `/`. Calls `/dispatch`, `/dispatch/solve`, and `/examples/` |
| `tests/` | Model, solver, execute, and UI route tests. They do not call OpenAI |

## Setup

Python 3.11 or newer. From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install httpx
```

`clarify.py` calls OpenAI with `httpx`. That package is not listed in `requirements.txt`.

Set these before starting the API if you want `/dispatch` to clarify a conversation:

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4.1"   # any model that supports the Responses API JSON schema
```

Optional:

| Variable | Default | Effect |
|---|---|---|
| `ENS491_SYSTEM_DATA` | `data/system` | Directory that holds `regions.csv` and `plants.csv` |
| `ENS491_COST_CURRENCY` | `TRY` | Currency label stored on the planning input and the result |
| `ENS491_REVIEW_SECRET` | random at process start | HMAC key for review tokens. Set it if tokens must survive a restart |

`/dispatch/solve` does not need an OpenAI key. It only needs a token produced by `/dispatch`.

## Run

From the project root:

```bash
python -m uvicorn backend.api:app --reload
```

The dispatch console is at [http://127.0.0.1:8000/](http://127.0.0.1:8000/). The API serves that page, so the chat, the example CSVs, and solve stay on the same origin. Interactive docs are at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

Open the root URL in the browser. `frontend/bitirme_basic_ui.html` is the page the API returns. Loading that file from disk is only a fallback: the script then posts to `http://127.0.0.1:8000`.

The console loads `data/examples/demand.csv` and `data/examples/plant_state.csv` through `GET /examples/{filename}`. After a confirmed review, cost, generation, prices, and the comparison come from `/dispatch/solve`. A line is drawn only when the evidence contains a flow. The sample network has regional transmission lines.

## Data

`data/system/regions.csv`

```text
region_code,region_name
```

`data/system/plants.csv`

```text
plant_id,region_code,p_min_mw,p_max_mw,ramp_up_mw_per_h,ramp_down_mw_per_h,cost_per_mwh
```

Uploaded `demand.csv` needs one row for every region and every hour from 0 through 23:

```text
hour,region_code,demand_mw
```

The existing three-column format treats `demand_mw` as the full load to scale. For thermal dispatch, include a fourth column `gross_demand_mw` for every row. The solver balances `demand_mw` (residual load), while a demand change adds `gross_demand_mw * percent / 100` to that residual. Non-dispatchable generation and net imports stay fixed. Changes producing negative regional residuals are rejected because the LP has no spill variable.

For the ENS491 energy test pack, extract a single case from `regional.csv` to retain both columns. Use the matching system and plant state.

```sh
awk -F, 'NR == 1 || $1 == "1208_S00"' regional.csv > 1208_S00-demand.csv
```

Uploaded `plant_state.csv` needs every plant in `plants.csv`, and no others:

```text
plant_id,initial_output_mw,available
```

`available` is `0` or `1`. A blank `initial_output_mw` must be filled in the conversation before the review can be confirmed. Each CSV upload is limited to 1 MB.

Example files are in `data/examples/`.

## HTTP API

### `GET /`

Serves `frontend/bitirme_basic_ui.html`. Missing file: 404.

### `GET /examples/{filename}`

Serves `demand.csv` or `plant_state.csv` from `data/examples/`. Any other name: 404.

### `POST /dispatch`

Multipart form:

| Field | Required | Content |
|---|---|---|
| `demand` | yes | `demand.csv` |
| `plant_state` | yes | `plant_state.csv` |
| `message` | yes | Latest user turn, 1–4000 characters |
| `history` | no | JSON list of prior turns, default `[]`. At most 10 user/assistant pairs, alternating, user first |

A clarification or an out-of-scope request returns:

```json
{"status": "needs_clarification", "message": "..."}
```

`status` may also be `"unsupported"`.

A complete request returns `"needs_confirmation"`, a short review message, `planning_input`, `scenario_request` (or `null`), and `review_token`. Send the next user reply, with the previous turns in `history`, until the status is `needs_confirmation`.

### `POST /dispatch/solve`

```json
{"review_token": "<token from /dispatch>"}
```

Completed body:

| Field | Content |
|---|---|
| `status` | `"completed"` |
| `baseline` | Solver evidence for the confirmed plan |
| `alternative` | Evidence for the changed plan, or `null` for a baseline or a repair |
| `comparison` | Cost difference and per-plant energy difference, or `null` when there is no alternative |
| `scenario_request` | The confirmed scenario, or `null` |

An optimal result is accepted only when `verification.verified` is true. An infeasible strict plan is also a valid answer: demand cannot be met under the hard limits.

## Optimizer without the API

```python
from backend.model import build_model
from backend.solver import solve
from backend.scenarios import build_scenario

result = solve(build_model(planning_input))

changed = build_scenario(planning_input, {
    "name": "Evening demand +10%",
    "changes": [{"type": "demand_change", "percent": 10, "hours": [17, 18, 19, 20, 21]}],
})
alternative = solve(build_model(changed))
```

`build_scenario` returns a deep copy. The original input is unchanged.

`planning_input` fields used by `build_model`:

| Field | Meaning |
|---|---|
| `hours` | Consecutive hours, in the API always `0` … `23` |
| `interval_hours` | Must be `1` |
| `currency` | Passed through, default `TRY` |
| `demand_mw_by_hour` | `{hour: MW}`. Hour keys may be int or string |
| `demand_mw_by_region_by_hour` | `{hour: {region_code: MW}}` |
| `plants` | One dict per plant: `plant_id`, `region_code`, `p_min_mw`, `p_max_mw`, `ramp_up_mw_per_h`, `ramp_down_mw_per_h`, `cost_per_mwh`, `available`, `initial_output_mw` |
| `provenance` | Returned unchanged on the result |
| `lines` | Optional. `[{line_id, from_region, to_region, capacity_mw}]`. Present: regional model. Absent: one `SYSTEM` node |
| `mode` | `"flexible"` (default) or `"strict"` |
| `gross_demand_mw_by_region_by_hour` | Optional gross load for percentage changes, same keys as regional demand |
| `shortfall_hours` | Hours where a flexible plan may leave demand unmet. Defaults to all hours for direct LP calls |
| `voll_per_mwh` | Penalty for unmet demand in flexible mode. Default `25000` |

Invalid input raises `PlanningInputError`. An invalid scenario raises `ScenarioError`. Both messages are safe to show to the user.

Scenario change types accepted by `build_scenario`:

| `type` | Fields |
|---|---|
| `demand_change` | `percent`. Optional `hours`, `regions` |
| `plant_outage` | `plant_id` |
| `plant_capacity` | `plant_id`, `p_max_mw` |
| `cost_change` | `plant_id`, and either `percent` or `cost_per_mwh` |
| `ramp_change` | `plant_id`, and `ramp_up_mw_per_h` and/or `ramp_down_mw_per_h` |
| `force_output` | `plant_id`, `hours`, `min_mw` |
| `line_capacity` | `line_id`, `capacity_mw` |

The conversation layer exposes three of these, through `scenario_request.kind`:

| Kind | Meaning | What the solver runs |
|---|---|---|
| `what_if` | Percent demand change on `[start_hour, end_hour_exclusive)`, all regions or one `region_code` | Strict baseline and a `demand_change` alternative |
| `why_not` | Force one plant to at least `minimum_output_mw` on that interval | Strict baseline and a `force_output` alternative |
| `repair` | Allow unmet demand at `shortfall_penalty_per_mwh` | One flexible plan. No alternative |

Only one scenario is confirmed per review. A forced minimum exceeding available capacity makes the alternative infeasible. If either plan is infeasible the comparison returns a null cost difference and an empty energy difference map.

## Solver evidence

`solver.solve` returns a JSON-serializable dict.

| Field | Content |
|---|---|
| `status` | `optimal`, `infeasible`, `unbounded`, or `error:...` |
| `network` | `system` or `regional` |
| `mode` | `flexible` or `strict` |
| `summary` | Total cost, energy by plant, highest price, congested line-hours, binding ramps, unmet MWh |
| `verification` | Row and bound violations, primal and dual objectives, relative duality gap, `verified` |
| `prices` | Price per node and hour. Node is a region code, or `SYSTEM` |
| `generation` | Output, reduced cost, and state (`at_max`, `at_min`, `marginal`, `unavailable`) per plant-hour |
| `flows` | Line flow, direction, congestion, and shadow price. Empty unless `lines` was set |
| `binding_ramps` | Ramp limits with a nonzero dual |
| `unserved` | Unmet demand by node and hour. Flexible mode only |
| `warnings` | Soft input problems, such as an hour whose demand exceeds available capacity |
| `provenance` | Copied from the planning input |

`verified` is true when constraint violations are under `1e-4` and the relative duality gap is under `1e-7`. In a regional model, a final HiGHS pass keeps the optimal cost and minimizes total absolute flow, so equal prices do not produce arbitrary circulating flows.

In flexible mode, the duality gap verifies the cost LP at minimum total shortfall. The reported balance prices include the effect of demand on minimum shortfall from the first solve and on the local shortfall bound. They are local sensitivities. At a change of operating regime, a finite load increase can have a different cost.

## Tests

```bash
pytest
```

`tests/test_model_solver.py` checks the LP and the evidence. `tests/test_execute.py` checks scenario translation and `execute` against `data/examples/`. `tests/test_ui_routes.py` checks that `/` serves the console and that the example CSVs match the upload columns. None of these tests call OpenAI.
