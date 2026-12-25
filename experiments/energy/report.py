"""Render one offline HTML report from the exported energy tables."""

import csv
import json
import sys
from pathlib import Path

root = Path(__file__).parent
data = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data"
output = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "ENS491-Enerji.html"


def read(name):
    with (data / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


js = json.dumps(
    [read(x) for x in ["summary", "hourly", "observed"]], ensure_ascii=False, separators=(",", ":")
).replace("<", r"\u003c")
output.write_text(
    (root / "panel.html.in").read_text(encoding="utf8").replace("@@DATA@@", js), encoding="utf8"
)
