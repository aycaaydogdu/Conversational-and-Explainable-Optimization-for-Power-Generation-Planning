"""Export questions without answers or score a separate JSONL prediction file offline."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

DATA = Path(__file__).parent / "data/questions.jsonl"


def records(path):
    result = {}
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            item = json.loads(line)
            key = item["id"]
            if key in result:
                raise ValueError(f"Duplicate id {key}")
            result[key] = item
    return result


def blind(row):
    fields = ("id", "kind", "profile", "hour", "question", "evidence")
    return {k: row[k] for k in fields if k in row} | {"answer_fields": list(row["expected"])}


def check(expected, actual):
    if not isinstance(actual, dict):
        return ["invalid_format"]
    errors = [f"unexpected.{k}" for k in actual.keys() - expected.keys()]
    for k, y in expected.items():
        x = actual.get(k)
        if k not in actual:
            errors.append(f"missing.{k}")
        elif y is None:
            if x is not None:
                errors.append(f"unknown_value.{k}")
        elif type(x) not in (float, int) or not math.isfinite(x) or abs(x - y) > 0.010000001:
            errors.append(f"wrong.{k}")
    return sorted(errors)


def score(dataset, answers):
    extra = answers.keys() - dataset.keys()
    if extra:
        raise ValueError(f"Unknown ids {sorted(extra)}")
    correct, totals, failures = Counter(), Counter(), Counter()
    details = []
    for key, row in dataset.items():
        kind = row["kind"]
        totals[kind] += 1
        errors = (
            check(row["expected"], answers[key].get("answer")) if key in answers else ["unanswered"]
        )
        correct[kind] += int(not errors)
        failures.update(errors)
        if errors:
            details.append({"id": key, "errors": errors})
    return dict(
        total=len(dataset),
        submitted=len(answers),
        correct=sum(correct.values()),
        by_kind={k: dict(correct=correct[k], total=n) for k, n in totals.items()},
        error_counts=failures,
        mistakes=details,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--export", type=Path)
    action.add_argument("--answers", type=Path)
    args = parser.parse_args()
    dataset = records(args.data)
    if args.export:
        with args.export.open("x", encoding="utf-8") as out:
            for row in dataset.values():
                print(json.dumps(blind(row), ensure_ascii=False), file=out)
    else:
        print(json.dumps(score(dataset, records(args.answers)), indent=2))
