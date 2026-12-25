"""Generate labelled numerical examples locally. Never sends a request."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

data = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data"


def read(n):
    with (data / n).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def num(v):
    return float(v) if v else None


all_hours = defaultdict(list)
for row in read("hourly.csv"):
    all_hours[row["case_id"]].append(row)
obs = {(r["date"], r["hour"]): r for r in read("observed.csv")}
summaries = {r["case_id"]: r for r in read("summary.csv")}
regions = defaultdict(dict)
for row in read("regional.csv"):
    regions[row["case_id"], row["hour"]][row["region_code"]] = float(row["gross_demand_mw"])
with (data / "questions.jsonl").open("w", encoding="utf8") as f:
    for s in summaries.values():
        k = s["case_id"]
        hours = all_hours[k]
        if s["status"] != "optimal":
            r = hours[0]
        elif float(s["unserved_mwh"]) > 0:
            r = max(hours, key=lambda t: float(t["unserved_mw"]))
        else:
            r = max(hours, key=lambda t: float(t["thermal_required_mw"]))
        src = obs[s["base_date"], r["hour"]]
        fields = "required_mw nonthermal_mw net_import_mw available_thermal_mw planned_thermal_mw".split()
        evidence = {a: num(r[a]) for a in fields}
        evidence["recorded_domestic_mw"] = num(src["domestic_generation_mw"])
        evidence["plan_status"] = s["status"]
        expected = {
            a: num(r[a]) for a in ["thermal_required_mw", "planned_domestic_mw", "unserved_mw"]
        }
        expected["planned_minus_recorded_mw"] = (
            None
            if s["status"] != "optimal"
            else round(expected["planned_domestic_mw"] - evidence["recorded_domestic_mw"], 3)
        )
        assert (
            abs(
                evidence["required_mw"]
                - evidence["nonthermal_mw"]
                - evidence["net_import_mw"]
                - expected["thermal_required_mw"]
            )
            < 0.001
        )
        if s["status"] == "optimal":
            assert (
                abs(
                    expected["thermal_required_mw"]
                    - evidence["planned_thermal_mw"]
                    - expected["unserved_mw"]
                )
                < 0.004
            )
        q = dict(
            id=k + "-balance",
            case_id=k,
            kind="balance",
            hour=int(r["hour"]),
            profile=s["label"],
            evidence=evidence,
            question="Bu saatte gereken termik gücü, planlanan toplam yurt içi üretimi, üretimin kaynak gündeki yurt içi üretimden farkını (plan eksi kayıt) ve karşılanamayan talebi MW olarak hesapla. Net ithalat işaretlidir. Çözüm yoksa belirlenemeyen sonuçlara null yaz.",
            expected=expected,
        )
        print(json.dumps(q, ensure_ascii=False), file=f)
        base = summaries[k[:4] + "_S00"]
        delta = round(float(s["required_mwh"]) - float(base["required_mwh"]), 3)
        served = num(s["served_mwh"])
        q = dict(
            id=k + "-day",
            case_id=k,
            kind="daily",
            profile=s["label"],
            evidence=dict(
                base_required_mwh=float(base["required_mwh"]),
                required_mwh=float(s["required_mwh"]),
                planned_domestic_mwh=num(s["planned_domestic_mwh"]),
                net_import_mwh=float(s["net_import_mwh"]),
            ),
            question="Günlük talep referansa göre kaç MWh değişti? Net ithalatı işaretiyle kullanarak karşılanan enerjiyi ve açığı hesapla. Üretim bilinmiyorsa bu iki değere null yaz.",
            expected=dict(change_mwh=delta, served_mwh=served, unserved_mwh=num(s["unserved_mwh"])),
        )
        print(json.dumps(q, ensure_ascii=False), file=f)
        by_area = regions[k, r["hour"]]
        region = sorted(by_area)[int(s["profile"][1:]) % len(by_area)]
        pct = [-10, 5, 15, 25][int(s["profile"][1:]) % 4]
        new_need = round(float(r["thermal_required_mw"]) + by_area[region] * pct / 100, 4)
        q = dict(
            id=k + "-area",
            case_id=k,
            kind="regional",
            hour=int(r["hour"]),
            profile=s["label"],
            evidence=dict(
                regional_gross_mw=by_area,
                system_thermal_required_mw=float(r["thermal_required_mw"]),
                available_thermal_mw=float(r["available_thermal_mw"]),
                target=region,
                change_percent=pct,
            ),
            question="Yalnızca belirtilen bölgenin brüt tüketimini verilen yüzdeyle değiştir. Diğer üretim ve dış ticaret sabit. Yeni ulusal termik ihtiyacı ve rampa kısıtları hariç kapasiteyi aşan kısmı MW olarak hesapla.",
            expected=dict(
                new_thermal_required_mw=new_need,
                capacity_excess_mw=round(max(0, new_need - float(r["available_thermal_mw"])), 4),
            ),
        )
        print(json.dumps(q, ensure_ascii=False), file=f)
