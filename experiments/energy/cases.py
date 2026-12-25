"""Pack the exports, or materialize a single matched pair of CSVs for the UI."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def state_id(key):
    return key[:4] + ("_S22" if key.endswith("_S22") else "_S00")


def state_name(n):
    return "plant_state.csv" if n == 35 else f"plant_state_{n}.csv"


def compact(root):
    """Store one row per case-hour and each distinct initial state once."""
    sizes = sorted({int(r["n"]) for r in read(root / "scaling.csv")})
    states = {}
    dispatch = []
    for row in read(root / "summary.csv"):
        key = row["case_id"]
        folder = root / "cases" / key
        for n in sizes:
            sid = (state_id(key), n)
            contents = read(folder / state_name(n))
            if states.setdefault(sid, contents) != contents:
                raise ValueError(f"Inconsistent starting state for {key} in fleet {n}")
        if row["status"] == "optimal":
            hours = [dict(case_id=key, hour=h) for h in range(24)]
            for record in read(folder / "dispatch.csv"):
                hours[int(record["hour"])][record["plant_id"]] = record["output_mw"]
            dispatch.extend(hours)
    write(root / "dispatch_mw.csv", dispatch)
    write(
        root / "states.csv",
        [
            dict(state_id=day, units=n, **row)
            for (day, n), records in states.items()
            for row in records
        ],
    )


class Inputs:
    def __init__(self, root=DATA):
        self.root = root
        self.demand = defaultdict(list)
        self.state = defaultdict(list)
        for r in read(root / "regional.csv"):
            key = r.pop("case_id")
            self.demand[key].append(
                {k: r[k] for k in ("hour", "region_code", "demand_mw", "gross_demand_mw")}
            )
        for r in read(root / "states.csv"):
            key = (r.pop("state_id"), int(r.pop("units")))
            self.state[key].append(r)

    def pair(self, key, n=35):
        state = (state_id(key), n)
        if key not in self.demand or state not in self.state:
            raise ValueError(f"Unknown case or fleet: {key}, {n}")
        return self.demand[key], self.state[state]

    def export(self, key, n, out):
        demand, state = self.pair(key, n)
        out.mkdir(parents=True, exist_ok=False)
        write(out / "demand.csv", demand)
        write(out / "plant_state.csv", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id", help="For example 1208_S08")
    parser.add_argument("--units", type=int, choices=(35, 350, 1050), default=35)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    Inputs(args.data).export(args.case_id, args.units, args.out)
    print("Upload demand.csv and plant_state.csv from", args.out)
    print("Use ENS491_SYSTEM_DATA =", (args.data / "systems" / str(args.units)).resolve())
