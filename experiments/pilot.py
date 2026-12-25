"""Recheck the pilot from a saved JSON. Only --live makes API requests."""

import argparse
import asyncio
import getpass
import json
import os
import sys
import time
from pathlib import Path

from backend.clarify import Clarification, Turn, guard_initials, request_decision

from .dialogues.evaluate import HERE, context, errors
from .energy.calculate import calculate
from .energy.score import DATA, check, records

DIALOGUES = "Q01 Q07 Q11 Q21 Q25 Q84 Q92".split()
NUMBERS = ["1208_S08-balance", "1206_S24-day", "1210_S23-area"]


def evaluate_decision(q, raw):
    history = [Turn(**turn) for turn in q["transcript"]]
    filtered = guard_initials(raw, history, context(q, 35))
    answer = filtered.model_dump(exclude={"message"})
    original = raw.model_dump(exclude={"message"})
    return dict(
        id=q["id"],
        raw=original,
        raw_errors=errors(q["expected"], original),
        after_check=answer,
        errors=errors(q["expected"], answer),
        expected=q["expected"],
    )


def calculate_all():
    dataset = records(DATA)
    results = {}
    for key, q in dataset.items():
        actual = calculate(q["kind"], q["evidence"])
        results[key] = dict(actual=actual, errors=check(q["expected"], actual))
    passed = sum(not v["errors"] for v in results.values())
    print(f"Python enerji hesapları {passed}/{len(results)}")
    if passed != len(results):
        raise ValueError("Energy calculation regression")
    return {key: results[key] for key in NUMBERS}


def replay(path, questions):
    report = json.loads(path.read_text(encoding="utf8"))
    if report["revision"] != "aa9cdbe":
        raise ValueError("Expected the original ENS491-API.py report")
    saved = {r["id"]: r for r in report["results"] if not r.get("technical")}
    out = []
    for key in DIALOGUES:
        raw = saved["35-" + key]["actual"]
        decision = Clarification.model_validate({**raw, "message": "Recorded structured output"})
        out.append(evaluate_decision(questions[key], decision))
    numbers = records(DATA)
    numeric = sum(not check(numbers[k]["expected"], saved[k]["actual"]) for k in NUMBERS)
    print(f"Kayıtlı LLM hesapları {numeric}/{len(NUMBERS)}")
    return out


def show(out):
    for row in out:
        print(
            row["id"],
            row["raw"]["status"],
            "→",
            row["after_check"]["status"],
            ", ".join(row["errors"]) or "OK",
        )
    print("Diyalog · model", sum(not r["raw_errors"] for r in out), "/", len(out))
    print("Diyalog · kontrolden sonra", sum(not r["errors"] for r in out), "/", len(out))


async def live(questions, energy, output):
    model = os.getenv("OPENAI_MODEL") or "gpt-4.1"
    if model.startswith("sk-") or not model.isascii() or len(model) > 100:
        raise SystemExit("Model adı geçersiz.")
    if not sys.stdin.isatty():
        raise SystemExit("Terminal gerekli.")
    print(
        model,
        "· En fazla 7 ücretli istek. Yanıt başına en fazla 1000 çıktı tokenı. Girdi ayrıca ücretlidir.",
    )
    if input("Başlatmak için EVET yaz > ").strip() != "EVET":
        return
    key = os.getenv("OPENAI_API_KEY") or getpass.getpass("OpenAI API anahtarı (gizli) > ").strip()
    if not key:
        raise SystemExit("Anahtar yok.")
    os.environ["OPENAI_API_KEY"] = key
    os.environ["OPENAI_MODEL"] = model
    os.umask(0o077)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(model=model, python_energy=energy, dialogues=[])
    print("Sonuçlar", output)
    try:
        stream = output.open("x", encoding="utf8")
    except FileExistsError:
        raise SystemExit(
            "Dosya zaten var. Tekrar ücretlendirmemek için durdu. Yeni koşuda --out ile farklı bir yol seç."
        )
    with stream:
        for ident in DIALOGUES:
            q = questions[ident]
            history = [Turn(**turn) for turn in q["transcript"]]
            usage = {}
            start = time.monotonic()
            try:
                raw = await request_decision(history, context(q, 35), usage=usage, max_tokens=1000)
                row = evaluate_decision(q, raw)
            except Exception as exc:
                response = getattr(exc.__cause__, "response", None)
                row = dict(
                    id=ident,
                    technical=type(exc).__name__,
                    http_status=getattr(response, "status_code", None),
                )
            row.update(usage=usage, ms=round((time.monotonic() - start) * 1000))
            report["dialogues"].append(row)
            stream.seek(0)
            stream.write(json.dumps(report, ensure_ascii=False, indent=2).replace(key, "[gizli]"))
            stream.truncate()
            stream.flush()
            if row.get("technical"):
                raise SystemExit(
                    f"{ident} · {row['technical']} {row['http_status'] or ''} · Durduruldu."
                )
            print(ident, "tamamlandı", flush=True)
    show(report["dialogues"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--live", action="store_true")
    p.add_argument(
        "--out", type=Path, default=Path.home() / "ENS491-Sonuclar" / "ENS491-pilot-v2.json"
    )
    args = p.parse_args()
    questions = records(HERE / "stress.jsonl")
    energy = calculate_all()
    if args.live:
        asyncio.run(live(questions, energy, args.out))
    elif args.replay:
        print("Kayıtlı yanıtlar. Yeni API çağrısı yok.")
        show(replay(args.replay, questions))


if __name__ == "__main__":
    main()
