"""Compare dammed hydro taken as it ran (fixed) with hydro scheduled by the LP (flexible).

    python tools/real_data/calibrate.py 2026-12-10 --validate 2026-12-06 2026-12-08 2026-12-09
    python tools/real_data/calibrate.py 2026-12-10 --validate 2026-12-06 2026-12-08 2026-12-09 --hydro flexible
    python tools/real_data/hydro_report.py 2026-12-10

Reads <day>/calibrated_hourly.csv and <day>/hydro_flexible/calibrated_hourly.csv and writes
<day>/hydro_flexible/hydro_report.md and hydro_report.png:
  * price error per day, fixed vs flexible hydro
  * how close the LP's own hydro schedule is to what the dams really did (correlation)
  * the water value (TL/MWh) the LP finds for each day
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def by_day(path: Path) -> dict[str, list[dict]]:
    out = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["date"]].append(r)
    for rows in out.values():
        rows.sort(key=lambda r: int(r["hour"]))
    return dict(sorted(out.items()))


def mae_pct(rows: list[dict]) -> float:
    lp = [float(r["lp_price_try_per_mwh"]) for r in rows]
    ptf = [float(r["ptf_try_per_mwh"]) for r in rows]
    return 100 * sum(abs(a - b) for a, b in zip(lp, ptf)) / len(rows) / (sum(ptf) / len(ptf))


def summarise(fixed: dict, flex: dict, cal_day: str) -> list[dict]:
    out = []
    for day in fixed:
        f = flex[day]
        act = [float(r["actual_dammed_hydro_mw"]) for r in f]
        lp = [float(r["lp_dammed_hydro_mw"]) for r in f]
        wv = sorted({round(float(r["lp_price_try_per_mwh"])) for r in f if r["price_reason"] == "energy_limited"})
        out.append({"date": day, "role": "ayar günü" if day == cal_day else "test günü",
                    "mae_fixed": mae_pct(fixed[day]), "mae_flex": mae_pct(f),
                    "hydro_corr": st.correlation(act, lp) if len(set(lp)) > 1 else float("nan"),
                    "evening_actual": sum(act[16:22]) / 1000, "evening_lp": sum(lp[16:22]) / 1000,
                    "water_value": wv[0] if wv else None})
    return out


def report(rows: list[dict]) -> str:
    fmt = lambda x: f"{x:.1f}".replace(".", ",")
    lines = ["# Barajlı hidro: gerçekleşen mi, modelin kararı mı?", "",
             "Sabit: barajlar o gün gerçekte nasıl çalıştıysa öyle alınır. Esnek: günün gerçek su miktarı "
             "(günlük MWh) modele verilir, hangi saatte kullanılacağına LP karar verir. Saatlik üretim, "
             "günün en düşük ve en yüksek gerçek üretimi (× 1,03) arasında kalır.", "",
             "| Gün | Rol | Fiyat hatası, sabit | Fiyat hatası, esnek | Hidro takvimi benzerliği (korelasyon) | Akşam 16–21 suyu, gerçek → model (GWh) | Su değeri (TL/MWh) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        wv = f"{r['water_value']:,}".replace(",", ".") if r["water_value"] else "—"
        corr = f"{r['hydro_corr']:.2f}" if r["hydro_corr"] == r["hydro_corr"] else "—"
        lines.append(f"| {r['date']} | {r['role']} | %{fmt(r['mae_fixed'])} | %{fmt(r['mae_flex'])} | "
                     f"{corr} | {r['evening_actual']:.0f} → {r['evening_lp']:.0f} | {wv} |")
    return "\n".join(lines) + "\n"


def plot(rows: list[dict], flex: dict, show_day: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    f = flex[show_day]
    h = [int(r["hour"]) for r in f]
    ax[0].plot(h, [float(r["actual_dammed_hydro_mw"]) / 1000 for r in f], color="#0b0b0b", lw=2,
               label="Barajların gerçek üretimi")
    ax[0].plot(h, [float(r["lp_dammed_hydro_mw"]) / 1000 for r in f], color="#7a5bd6", lw=2, ls="--",
               label="Modelin kendi kararı")
    corr = next(r["hydro_corr"] for r in rows if r["date"] == show_day)
    ax[0].set_title(f"{show_day}: barajlar suyu ne zaman kullandı? (benzerlik {corr:.2f})", loc="left", fontsize=10)
    ax[0].set_xlabel("Saat"); ax[0].set_ylabel("GW"); ax[0].set_xticks(range(0, 24, 2))
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    x = range(len(rows))
    w = 0.38
    b1 = ax[1].bar([i - w / 2 - 0.01 for i in x], [r["mae_fixed"] for r in rows], w, color="#8a8a8a", label="Hidro sabit")
    b2 = ax[1].bar([i + w / 2 + 0.01 for i in x], [r["mae_flex"] for r in rows], w, color="#7a5bd6", label="Hidro esnek")
    for bars in (b1, b2):
        for b in bars:
            ax[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}".replace(".", ","),
                       ha="center", fontsize=7.5, color="#3a3a3a")
    ax[1].set_xticks(list(x), [r["date"][5:] + ("\n(ayar)" if r["role"] == "ayar günü" else "") for r in rows], fontsize=8)
    ax[1].set_ylabel("% (ortalama PTF'ye göre)")
    ax[1].set_title("Fiyat hatası", loc="left", fontsize=10)
    ax[1].set_ylim(0, max(max(r["mae_fixed"], r["mae_flex"]) for r in rows) * 1.3)
    ax[1].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    for a in ax:
        a.grid(alpha=0.3, axis="y"); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("date", help="the calibration day (folder that holds calibrated_hourly.csv)")
    ap.add_argument("--show", default=None, help="day to draw the hydro schedule for (default: a test day)")
    ap.add_argument("--dir", default=None, help="folder of the fixed run (default data/real/days/<date>)")
    a = ap.parse_args(argv)
    base = Path(a.dir) if a.dir else ROOT / "data" / "real" / "days" / a.date
    fixed = by_day(base / "calibrated_hourly.csv")
    flex = by_day(base / "hydro_flexible" / "calibrated_hourly.csv")
    if set(fixed) != set(flex):
        raise SystemExit(f"the two runs cover different days: {sorted(fixed)} vs {sorted(flex)}")
    rows = summarise(fixed, flex, a.date)
    text = report(rows)
    (base / "hydro_flexible" / "hydro_report.md").write_text(text, encoding="utf-8")
    show = a.show or next((r["date"] for r in rows if r["date"] != a.date), a.date)
    plot(rows, flex, show, base / "hydro_flexible" / "hydro_report.png")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
