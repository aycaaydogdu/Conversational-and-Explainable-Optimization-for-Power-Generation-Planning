"""Score saved model responses. Run after inference, never during generation."""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from .evaluate import HERE, SIZES, catalog, errors

LABELS = ["ready", "needs_clarification", "unsupported"]
FULL_IDS = "Q01 Q03 Q04 Q07 Q11 Q16 Q18 Q25 Q29 Q30 Q35 Q40 Q41 Q42 Q48 Q49 Q52 Q56 Q60 Q63 Q65 Q75 Q84 Q100".split()


def load(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    indexed = {q["id"]: q for q in rows}
    assert len(rows) == len(indexed), path
    return indexed


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summary(qs, pred):
    expected = {k: q["expected"]["status"] for k, q in qs.items()}
    n = len(qs)
    assert set(pred) == set(expected)
    matrix = [
        [sum(expected[k] == a and pred[k]["raw"] == b for k in qs) for b in LABELS] for a in LABELS
    ]
    assert sum(map(sum, matrix)) == n
    tp = [matrix[i][i] for i in range(3)]
    actual_counts = list(map(sum, matrix))
    pred_counts = list(map(sum, zip(*matrix)))
    f1 = [2 * t / (a + p) if a + p else 0 for t, a, p in zip(tp, actual_counts, pred_counts)]
    lat = sorted(q["ms"] for q in pred.values())
    return dict(
        n=n,
        correct=sum(tp),
        accuracy=sum(tp) / n,
        macro_f1=round(sum(f1) / 3, 5),
        false_ready=pred_counts[0] - tp[0],
        non_ready=n - actual_counts[0],
        missed_ready=actual_counts[0] - tp[0],
        confusion=matrix,
        first_ms=next(iter(pred.values()))["ms"],
        median_later_ms=median(list(r["ms"] for r in pred.values())[1:]) if n > 1 else None,
        median_ms=median(lat),
        p95_ms=lat[math.ceil(0.95 * n) - 1],
        input_tokens=sum(x["input_tokens"] for x in pred.values()),
        output_tokens=sum(x["output_tokens"] for x in pred.values()),
        cached_tokens=sum(x["cached_tokens"] for x in pred.values()),
    )


def paired(qs, a, b):
    improved = worse = flips = 0
    for k, q in qs.items():
        truth = q["expected"]["status"]
        x, y = a[k]["raw"], b[k]["raw"]
        improved += x != truth and y == truth
        worse += x == truth and y != truth
        flips += x != y
    n = improved + worse
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(improved, worse) + 1)) / 2**n)
    return dict(
        changed=flips,
        improved=improved,
        worse=worse,
        mcnemar_exact_two_sided_p=round(p, 6),
    )


def detail(q, r):
    from pydantic import ValidationError

    from backend.clarify import Clarification

    out = {
        "id": q["id"],
        "category": q["category"],
        "expected": q["expected"]["status"],
        "predicted": "",
        "result": "",
        "errors": "",
        "validator": "",
        "extra_initial_ids": "",
        "unlisted_ids": "",
        "missing_initial_ids": "",
        "extra_scenario_fields": "",
        "stop": r["stop"],
        "ms": r["ms"],
    }
    try:
        d = json.loads(r["raw"])
    except json.JSONDecodeError:
        out["result"] = "truncated" if r["stop"] == "limit" else "invalid_json"
        return out
    out["predicted"] = d["status"]
    exp = q["expected"]
    sc = d["scenario"] or {}
    target = exp["scenario"] or {}
    submitted = {i["plant_id"] for i in d["initial_outputs"]}
    names = submitted | ({sc["plant_id"]} if sc.get("plant_id") else set())
    out["unlisted_ids"] = "|".join(sorted(names - set(catalog(r["size"]))))
    out["extra_initial_ids"] = "|".join(sorted(submitted - set(q["missing"])))
    out["missing_initial_ids"] = "|".join(sorted(set(q["missing"]) - submitted))
    out["extra_scenario_fields"] = "|".join(
        sorted(k for k, v in sc.items() if v is not None and target.get(k) is None)
    )
    diff = errors(exp, d)
    out["errors"] = "|".join(diff)
    try:
        Clarification.model_validate(d)
        out["result"] = "wrong_fields" if diff else "exact"
    except ValidationError as error:
        out["result"] = "schema_rejected"
        out["validator"] = " | ".join(i["msg"] for i in error.errors())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--results", type=Path, default=HERE / "results")
    args = p.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    out = args.results
    qs = load(HERE / "stress.jsonl")
    assert len(qs) == 100
    groups = {n: load(out / f"status{n}.jsonl") for n in SIZES}
    groups["router"] = load(out / "router35.jsonl")
    for n, records in groups.items():
        assert all(
            x["size"] == (35 if n == "router" else n) and x["stop"] == "eos"
            for x in records.values()
        )
    stats = {str(n): summary(qs, data) for n, data in groups.items()}
    report = {
        "labels": LABELS,
        "status": stats,
        "versus_35": {str(n): paired(qs, groups[35], groups[n]) for n in [350, 1050, "router"]},
    }
    full = load(out / "full35.jsonl")
    assert set(full) == set(FULL_IDS)
    assert all(x["size"] == 35 for x in full.values())
    details = [detail(qs[k], full[k]) for k in FULL_IDS]
    report["full"] = dict(
        n=len(details),
        outcomes=dict(Counter(r["result"] for r in details)),
        nonempty_unrequested_initials=sum(bool(r["extra_initial_ids"]) for r in details),
        unlisted_ids=sum(bool(r["unlisted_ids"]) for r in details),
        extra_scenario_fields=sum(bool(r["extra_scenario_fields"]) for r in details),
        field_errors=dict(Counter(f for r in details for f in r["errors"].split("|") if f)),
    )
    write_csv(out / "full_checks.csv", details)
    table = []
    for k, q in qs.items():
        row = dict(
            id=k,
            category=q["category"],
            turns=len(q["transcript"]),
            expected=q["expected"]["status"],
        )
        for name, group in groups.items():
            row["status_" + str(name)] = group[k]["raw"]
        table.append(row)
    write_csv(out / "decisions.csv", table)
    category_rows = []
    for c in sorted({q["category"] for q in qs.values()}):
        ids = [k for k, q in qs.items() if q["category"] == c]
        for name, records in groups.items():
            count = sum(qs[k]["expected"]["status"] == records[k]["raw"] for k in ids)
            risky = [k for k in ids if qs[k]["expected"]["status"] != "ready"]
            category_rows.append(
                dict(
                    group=c,
                    condition=name,
                    n=len(ids),
                    correct=count,
                    non_ready=len(risky),
                    false_ready=sum(records[k]["raw"] == "ready" for k in risky),
                )
            )
    write_csv(out / "categories.csv", category_rows)
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
