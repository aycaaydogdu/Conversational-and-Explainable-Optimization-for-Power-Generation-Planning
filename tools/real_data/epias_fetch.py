"""Download one day of real Turkish market data from the EPİAŞ Transparency Platform.

    python tools/real_data/epias_fetch.py 2026-12-01
    (asks for your EPİAŞ e-mail and password; or set EPIAS_USERNAME / EPIAS_PASSWORD)

Writes data/real/raw/<date>/ :
    consumption.csv   hour, consumption_mw            real-time consumption (published ~2 h late)
    generation.csv    hour, natural_gas, lng, import_coal, lignite, ... real-time generation by source
    ptf.csv           hour, ptf_try_per_mwh             day-ahead market clearing price (PTF/MCP)

Services (EPİAŞ electricity-service, see its technical page):
    POST https://giris.epias.com.tr/cas/v1/tickets                         -> TGT (valid 2 h)
    POST /electricity-service/v1/consumption/data/realtime-consumption
    POST /electricity-service/v1/generation/data/realtime-generation
    POST /electricity-service/v1/markets/dam/data/mcp
Every data call carries the header  TGT: <ticket>  and a JSON body
    {"startDate": "2026-12-01T00:00:00+03:00", "endDate": "2026-12-01T23:00:00+03:00"}

Only the standard library is used. Nothing here is needed to run the API or the tests.
"""
from __future__ import annotations

import argparse
import csv
import getpass
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAS_URL = "https://giris.epias.com.tr/cas/v1/tickets"
BASE = "https://seffaflik.epias.com.tr/electricity-service"
SERVICES = {
    "consumption": "/v1/consumption/data/realtime-consumption",
    "generation": "/v1/generation/data/realtime-generation",
    "ptf": "/v1/markets/dam/data/mcp",
}
# EPİAŞ field name -> our column name (realtime-generation items)
GENERATION_FIELDS = {
    "naturalGas": "natural_gas", "lng": "lng", "importCoal": "import_coal", "lignite": "lignite",
    "blackCoal": "black_coal", "asphaltiteCoal": "asphaltite_coal", "fueloil": "fuel_oil",
    "naphta": "naphtha", "dammedHydro": "dammed_hydro", "river": "river", "wind": "wind",
    "sun": "sun", "geothermal": "geothermal", "biomass": "biomass", "wasteheat": "waste_heat",
    "importExport": "import_export", "total": "total",
}


def get_tgt(username: str, password: str) -> str:
    body = urllib.parse.urlencode({"username": username, "password": password}).encode()
    req = urllib.request.Request(CAS_URL, data=body, method="POST", headers={
        "Content-Type": "application/x-www-form-urlencoded", "Accept": "text/plain"})
    with urllib.request.urlopen(req, timeout=30) as r:
        tgt = r.read().decode().strip()
    if not tgt.startswith("TGT-"):
        raise RuntimeError(f"EPİAŞ did not return a TGT: {tgt[:80]}")
    return tgt


def post(tgt: str, path: str, day: dt.date) -> list[dict]:
    payload = {"startDate": f"{day:%Y-%m-%d}T00:00:00+03:00",
               "endDate": f"{day:%Y-%m-%d}T23:00:00+03:00"}
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(), method="POST",
                                 headers={"TGT": tgt, "Content-Type": "application/json",
                                          "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode()).get("items", [])


def hour_of(item: dict) -> int:
    # "2026-12-01T18:00:00+03:00" -> 18
    return dt.datetime.fromisoformat(item["date"]).hour


def write(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("date", help="day to download, YYYY-MM-DD (Turkish time)")
    ap.add_argument("--out", default=str(ROOT / "data" / "real" / "raw"))
    a = ap.parse_args(argv)
    day = dt.date.fromisoformat(a.date)
    user, pw = os.environ.get("EPIAS_USERNAME"), os.environ.get("EPIAS_PASSWORD")
    if not user or not pw:
        if not sys.stdin.isatty():
            print("Set EPIAS_USERNAME and EPIAS_PASSWORD (a free Transparency Platform account).",
                  file=sys.stderr)
            return 2
        # Here we ask in the terminal, so no quoting is needed; the password is not echoed
        user = user or input("EPİAŞ e-posta: ").strip()
        pw = pw or getpass.getpass("EPİAŞ şifre (yazarken görünmez): ")
    try:
        tgt = get_tgt(user, pw)
    except urllib.error.HTTPError as e:
        print(f"EPİAŞ girişi başarısız (HTTP {e.code}). E-posta/şifreyi ve hesabın onaylandığını kontrol edin.",
              file=sys.stderr)
        return 3
    out = Path(a.out) / a.date

    cons = sorted((hour_of(i), float(i["consumption"])) for i in post(tgt, SERVICES["consumption"], day))
    write(out / "consumption.csv", ["hour", "consumption_mw"], [list(r) for r in cons])

    gen = post(tgt, SERVICES["generation"], day)
    cols = list(GENERATION_FIELDS.values())
    rows = [[hour_of(i)] + [float(i.get(k) or 0.0) for k in GENERATION_FIELDS] for i in gen]
    write(out / "generation.csv", ["hour"] + cols, sorted(rows))

    ptf = sorted((hour_of(i), float(i["price"])) for i in post(tgt, SERVICES["ptf"], day))
    write(out / "ptf.csv", ["hour", "ptf_try_per_mwh"], [list(r) for r in ptf])

    for name, n in (("consumption", len(cons)), ("generation", len(rows)), ("ptf", len(ptf))):
        flag = "" if n == 24 else "   <-- expected 24 hours"
        print(f"{name:12s} {n:2d} hours{flag}")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
