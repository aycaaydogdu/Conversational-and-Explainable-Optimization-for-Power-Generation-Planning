"""Fast offline checks. Run python3 -m pytest experiments/dialogues from the repository root."""

import unittest

from .analyze import FULL_IDS, HERE, load, paired, summary
from .evaluate import SIZES, catalog, errors, validate


class StressTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load(HERE / "stress.jsonl")
        cls.expected = {
            k: dict(
                raw=q["expected"]["status"],
                ms=10,
                input_tokens=90,
                output_tokens=2,
                cached_tokens=50,
            )
            for k, q in cls.cases.items()
        }

    def test_inputs(self):
        self.assertEqual(list(self.cases), [f"Q{i:02}" for i in range(1, 101)])
        self.assertEqual(list(self.cases.values())[:40], list(load(HERE / "cases.jsonl").values()))
        self.assertEqual(len({str(q["transcript"]) for q in self.cases.values()}), 100)
        self.assertEqual(len(set(FULL_IDS) & self.cases.keys()), 24)
        self.assertEqual(max(len(q["transcript"]) for q in self.cases.values()), 21)
        self.assertEqual([len(set(catalog(n))) for n in SIZES], list(SIZES))
        validate(list(self.cases.values()), None)

    def test_scores_and_denominators(self):
        exact = summary(self.cases, self.expected)
        self.assertEqual((exact["correct"], exact["macro_f1"], exact["false_ready"]), (100, 1, 0))
        constant = {k: dict(v, raw="ready") for k, v in self.expected.items()}
        biased = summary(self.cases, constant)
        self.assertEqual(
            (biased["correct"], biased["non_ready"], biased["false_ready"]),
            (52, 48, 48),
        )
        self.assertEqual(paired(self.cases, self.expected, constant)["worse"], 48)
        swapped = dict(
            self.expected,
            Q01=dict(self.expected["Q01"], raw="unsupported"),
            Q29=dict(self.expected["Q29"], raw="unsupported"),
        )
        before = dict(self.expected, Q29=dict(self.expected["Q29"], raw="ready"))
        diff = paired(self.cases, before, swapped)
        self.assertEqual((diff["changed"], diff["worse"]), (2, 1))

    def test_field_scoring(self):
        e = self.cases["Q07"]["expected"]
        wrong = dict(
            e,
            scenario=dict(e["scenario"], end_hour_exclusive=20, demand_change_percent=4),
        )
        self.assertCountEqual(errors(e, wrong), ["end_hour_exclusive", "demand_change_percent"])
        e = self.cases["Q24"]["expected"]
        reverse = dict(e, initial_outputs=e["initial_outputs"][::-1])
        self.assertFalse(errors(e, reverse))

    def test_saved_outputs(self):
        folder = HERE / "results"
        for name in ["status35", "status350", "status1050", "router35"]:
            records = load(folder / (name + ".jsonl"))
            self.assertEqual(set(records), set(self.cases))
            self.assertTrue(
                all(
                    r["stop"] == "eos" and 0 <= r["cached_tokens"] <= r["input_tokens"]
                    for r in records.values()
                )
            )
            self.assertEqual(summary(self.cases, records)["n"], 100)
        full = load(folder / "full35.jsonl")
        self.assertEqual(set(full), set(FULL_IDS))


if __name__ == "__main__":
    unittest.main()
