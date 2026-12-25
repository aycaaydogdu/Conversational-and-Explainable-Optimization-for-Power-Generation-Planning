"""Offline validation by default. Only --live calls backend.clarify.clarify."""

import argparse
import asyncio
import csv
import json
import os
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIZES = (35, 350, 1050)
REGIONS = sorted("MAR EGE AKD KAR DOG GDO ICA".split())


def catalog(n):
    # The first 35 IDs follow the repository's thermal fleet. Others are decoys.
    base = sorted(
        [f"{r}_GAS_{t}" for r in REGIONS for t in "ABC"]
        + [f"{r}_ICOAL_{t}" for r in ("MAR", "EGE", "KAR", "AKD") for t in "AB"]
        + [f"{r}_LIG_A" for r in REGIONS if r != "DOG"]
    )
    return sorted(base + [f"{p}_{i:02}" for i in range(1, n // 35) for p in base])


def context(q, n):
    return dict(
        regions=REGIONS,
        plant_ids=catalog(n),
        initial_outputs_missing_for=q["missing"],
        currency="TRY",
        network="single_node",
    )


def input_length(q, n):
    return len(
        json.dumps(dict(context=context(q, n), transcript=q["transcript"]), ensure_ascii=False)
    )


def errors(exp, got):
    diff = []
    if exp["status"] != got["status"]:
        diff.append("status")
    for key in sorted(set(exp["scenario"] or {}) | set(got["scenario"] or {})):
        if (exp["scenario"] or {}).get(key) != (got["scenario"] or {}).get(key):
            diff.append(key)

    def outputs(d):
        return sorted((p["plant_id"], p["mw"]) for p in d["initial_outputs"])

    if outputs(exp) != outputs(got):
        diff.append("initial_outputs")
    return diff


def validate(rows, repo):
    assert len({q["id"] for q in rows}) == len(rows)
    caps = {}
    if repo:
        sys.path.insert(0, str(repo.resolve()))
        from backend.clarify import Clarification, Turn

        with (HERE.parent / "energy/data/systems/35/plants.csv").open(encoding="utf-8-sig") as f:
            caps = {p["plant_id"]: float(p["p_max_mw"]) for p in csv.DictReader(f)}
        assert sorted(caps) == catalog(35), "Check the fleet version"
    for n in SIZES:
        assert len(set(catalog(n))) == n
    for q in rows:
        e = q["expected"]
        turns = q["transcript"]
        assert 1 <= len(turns) <= 21 and len(turns) % 2 == 1
        for i, t in enumerate(turns):
            assert t["role"] == ["user", "assistant"][i % 2] and 0 < len(t["content"]) <= 4000
            if repo:
                Turn.model_validate(t)
        if repo:
            Clarification.model_validate(dict(e, message="Kontrol"))
        assert set(q["missing"]) <= set(catalog(35))
        if e["status"] == "ready":
            assert sorted(x["plant_id"] for x in e["initial_outputs"]) == q["missing"]
        else:
            assert not e["initial_outputs"] and e["scenario"] is None
        if caps:
            for x in e["initial_outputs"]:
                assert 0 <= x["mw"] <= caps[x["plant_id"]]
        sc = e["scenario"]
        if sc:
            assert 0 <= sc["start_hour"] < sc["end_hour_exclusive"] <= 24
            if sc["region_code"]:
                assert sc["region_code"] in REGIONS
            if sc["plant_id"]:
                assert sc["plant_id"] in catalog(35)
                if caps:
                    assert sc["minimum_output_mw"] <= caps[sc["plant_id"]]
        assert not errors(e, e)
    print(len(rows), "dialogues", dict(Counter(q["expected"]["status"] for q in rows)))
    for n in SIZES:
        print(
            n,
            "IDs, mean input characters",
            round(statistics.mean(input_length(q, n) for q in rows)),
        )
    if repo:
        print("Repository schema and fleet checks passed.")


async def live(jobs, out):
    from backend.clarify import Turn, clarify

    if not os.getenv("OPENAI_API_KEY") or not os.getenv("OPENAI_MODEL"):
        raise SystemExit("Set OPENAI_API_KEY and OPENAI_MODEL in the shell.")
    results = []
    print(len(jobs), "API calls planned. Saving to", out)
    with out.open("x", encoding="utf-8") as f:
        for q, n in jobs:
            e = q["expected"]
            rec = dict(
                id=q["id"],
                size=n,
                category=q["category"],
                model=os.environ["OPENAI_MODEL"],
                chars=input_length(q, n),
                expected=e,
            )
            start = time.perf_counter()
            try:
                answer = await clarify(
                    [Turn.model_validate(t) for t in q["transcript"]], context(q, n)
                )
                got = answer.model_dump()
                rec.update(
                    actual=got,
                    errors=errors(e, got),
                    false_ready=e["status"] != "ready" and got["status"] == "ready",
                )
            except Exception as exc:
                rec.update(errors=["api_or_schema"], failure=type(exc).__name__)
            rec["ms"] = round(1000 * (time.perf_counter() - start))
            results.append(rec)
            print(json.dumps(rec, ensure_ascii=False), file=f, flush=True)
            print(q["id"], n, rec["errors"] or "OK", rec["ms"], "ms", flush=True)
            if len(results) >= 3 and all("failure" in a for a in results[-3:]):
                print("Stopping after 3 consecutive errors. Check the API configuration.")
                break
    for n in SIZES:
        batch = [x for x in results if x["size"] == n]
        valid = [x for x in batch if "failure" not in x]
        if not batch:
            continue
        print(
            n,
            "exact / attempted",
            sum(not x["errors"] for x in batch),
            "/",
            len(batch),
            "API or schema errors",
            len(batch) - len(valid),
            "false ready / valid non-ready targets",
            sum(x["false_ready"] for x in valid),
            "/",
            sum(x["expected"]["status"] != "ready" for x in valid),
            "median valid ms",
            statistics.median(x["ms"] for x in valid) if valid else "-",
        )
    if any("failure" in x for x in results):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=HERE / "stress.jsonl",
        help="Use stress.jsonl for 100 dialogues",
    )
    parser.add_argument("--repo", type=Path, help="Project root")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Makes paid API calls, three calls per dialogue unless --size is set",
    )
    parser.add_argument("--size", type=int, choices=SIZES)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--out", type=Path, default=Path("pilot_results.jsonl"))
    args = parser.parse_args()
    rows = [json.loads(s) for s in args.data.read_text(encoding="utf8").splitlines()]
    validate(rows, args.repo)
    if args.ids:
        if set(args.ids) - {q["id"] for q in rows}:
            parser.error("Unknown question ID")
        rows = [q for q in rows if q["id"] in args.ids]
    jobs = [(q, n) for q in rows for n in SIZES if not args.size or n == args.size]
    random.Random(491).shuffle(jobs)
    if not args.live:
        print(len(jobs), "cases selected. No API calls made.")
        return
    if not args.repo:
        parser.error("--live requires --repo")
    if not args.ids or len(jobs) > 5:
        parser.error("Live mode requires --ids and at most five calls per run. Use --size 35.")
    asyncio.run(live(jobs, args.out))


if __name__ == "__main__":
    main()
