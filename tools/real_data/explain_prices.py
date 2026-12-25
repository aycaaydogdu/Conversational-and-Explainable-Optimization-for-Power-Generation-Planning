"""Explain, hour by hour and in Turkish, which plant sets the LP price of a real day.

    python tools/real_data/explain_prices.py 2026-12-10            # the calibration day
    python tools/real_data/explain_prices.py 2026-12-08 --plot     # a validation day

Reads calibrated_hourly.csv, written by calibrate.py (run it first), from
data/real/days/<calibration day>/ (or --file). The plant that sets each price comes from
solver.py's price_setters: the solver's own duals, not a guess.

Writes price_explanation_<date>.md (and .png with --plot) next to calibrated_hourly.csv.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGION = {"EGE": "Ege", "AKD": "Akdeniz", "DOG": "Doğu Anadolu", "GDO": "Güneydoğu Anadolu",
          "MAR": "Marmara", "KAR": "Karadeniz", "ICA": "İç Anadolu", "TR": "Türkiye"}
FUEL = {"GAS": "doğal gaz", "ICOAL": "ithal kömür", "LIG": "linyit", "HYD": "barajlı hidro"}
TIER = {"A": "A (en verimli)", "B": "B (orta verim)", "C": "C (en düşük verim)", "DAM": "toplam"}
REASON = {"marginal_plant": "marjinal santral", "energy_limited": "su değeri (barajlar)",
          "ramp_limited": "rampa sınırı", "unserved": "karşılanamayan talep",
          "demand_response": "talep tarafı katılımı", "network": "iletim kısıtı", "other": "diğer"}
PRICE_CAP = 4500.0      # GÖP azami fiyatı, TL/MWh (EPDK, 2 Nisan 2026)


def plant_name(pid: str) -> str:
    region, fuel, tier = pid.split("_")
    return f"{REGION.get(region, region)} {FUEL.get(fuel, fuel)} {TIER.get(tier, tier)}"


def group_name(ids: list[str]) -> str:
    """Units of the same fuel and tier cost the same; here we name them as one group."""
    groups = []
    for pid in ids:
        _, fuel, tier = pid.split("_")
        g = f"{FUEL.get(fuel, fuel)} {TIER.get(tier, tier)}"
        if g not in groups:
            groups.append(g)
    return " / ".join(groups)


def fuel_of(pid: str) -> str:
    return pid.split("_")[1]


def tl(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def sentence(r: dict) -> str:
    h, lp, ptf = int(r["hour"]), float(r["lp_price_try_per_mwh"]), float(r["ptf_try_per_mwh"])
    ids = r["price_set_by"].split()
    reason = r["price_reason"]
    if reason in ("marginal_plant", "energy_limited") and ids:
        who = group_name(ids)
        why = (f"fiyatı **{who}** santralleri belirledi" if reason == "marginal_plant"
               else f"fiyatı barajlardaki **suyun değeri** belirledi ({who})")
    elif reason == "ramp_limited":
        why = ("hiçbir santral serbestçe artıp azalamıyor; fiyatı **rampa sınırları** belirledi "
               f"({group_name(ids)})")
    else:
        why = f"fiyatı {REASON.get(reason, reason)} belirledi"
    gap = lp - ptf
    note = ""
    if ptf >= PRICE_CAP - 1e-6:
        note = " PTF azami fiyatta (4.500 TL): bu kıtlık saatini maliyet modeli yakalayamıyor."
    elif abs(gap) > 0.25 * ptf:
        note = f" Fark büyük ({'+' if gap > 0 else '−'}{tl(abs(gap))} TL)."
    return f"- **{h:02d}:00** — model {tl(lp)} TL/MWh, gerçek PTF {tl(ptf)} TL/MWh: {why}.{note}"


def explain(rows: list[dict], date: str) -> str:
    setters = Counter()
    for r in rows:
        if r["price_reason"] in ("marginal_plant", "energy_limited") and r["price_set_by"]:
            setters[group_name(r["price_set_by"].split())] += 1
        else:
            setters[REASON.get(r["price_reason"], r["price_reason"])] += 1
    cap_hours = [int(r["hour"]) for r in rows if float(r["ptf_try_per_mwh"]) >= PRICE_CAP - 1e-6]
    mae = sum(abs(float(r["lp_price_try_per_mwh"]) - float(r["ptf_try_per_mwh"])) for r in rows) / len(rows)
    out = [f"# {date}: fiyatı hangi santral belirledi?", "",
           "Kaynak: projenin LP'si, 10 Aralık'ta kalibre edilmiş ayarlarla. Fiyatı belirleyen santral "
           "çözücünün dual değerlerinden okunur (solver.py `price_setters`).", "",
           f"Ortalama saatlik fark: {tl(mae)} TL/MWh.", "", "## Gün boyunca fiyatı belirleyenler", ""]
    out += [f"- {name}: {n} saat" for name, n in setters.most_common()]
    levels = sorted({round(float(r["lp_price_try_per_mwh"])) for r in rows})
    if len(levels) <= 4:
        out += ["", f"Model fiyatı gün boyunca yalnızca {len(levels)} farklı değer aldı "
                f"({', '.join(tl(x) for x in levels)} TL/MWh); bunlar santral gruplarının maliyetleri (rampa saatleri hariç). "
                "Gerçek PTF ise her saat değişiyor. Fark büyük ölçüde bu basamaklı yapıdan geliyor."]
    if cap_hours:
        out += ["", f"PTF {len(cap_hours)} saatte azami fiyattaydı ({', '.join(f'{h:02d}:00' for h in cap_hours)}). "
                "Bu saatlerde fiyatı teklif davranışı ve kıtlık belirler; maliyete dayalı LP bunu göremez."]
    out += ["", "## Saat saat", ""] + [sentence(r) for r in rows]
    return "\n".join(out) + "\n"


def plot(rows: list[dict], path: Path, date: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    color = {"GAS": "#2a78d6", "ICOAL": "#eb6834", "LIG": "#1baf7a", "HYD": "#7a5bd6", "-": "#8a8a8a"}
    label = {"GAS": "Doğal gaz", "ICOAL": "İthal kömür", "LIG": "Linyit", "HYD": "Barajlı hidro",
             "-": "Rampa sınırı / diğer"}
    h = [int(r["hour"]) for r in rows]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.axhline(PRICE_CAP, color="#c9c9c9", lw=1, ls=":")
    ax.text(23.5, PRICE_CAP + 40, "Azami fiyat 4.500", ha="right", va="bottom", fontsize=8, color="#6b6b6b")
    ax.step(h, [float(r["ptf_try_per_mwh"]) for r in rows], where="mid", color="#0b0b0b", lw=2, label="Gerçek PTF")
    ax.step(h, [float(r["lp_price_try_per_mwh"]) for r in rows], where="mid", color="#6b6b6b", lw=1.5,
            ls="--", label="Model fiyatı")
    seen = set()
    for r in rows:
        ids = r["price_set_by"].split()
        f = fuel_of(ids[0]) if r["price_reason"] in ("marginal_plant", "energy_limited") and ids else "-"
        ax.scatter(int(r["hour"]), float(r["lp_price_try_per_mwh"]), s=70, color=color[f], zorder=3,
                   edgecolor="white", linewidth=2, label=None if f in seen else f"Fiyatı belirleyen: {label[f]}")
        seen.add(f)
    levels = {}
    for r in rows:                                    # name each price step once, at the right edge
        ids = r["price_set_by"].split()
        if r["price_reason"] in ("marginal_plant", "energy_limited") and ids:
            levels.setdefault(round(float(r["lp_price_try_per_mwh"])), group_name(ids).split(" (")[0])
    lo_y, hi_y = ax.get_ylim()
    gap, last = 0.05 * (hi_y - lo_y), None
    for y in sorted(levels):                          # keep the labels from overlapping
        ty = y if last is None else max(y, last + gap)
        ax.text(23.8, ty, f"{levels[y]} · {tl(y)}", va="center", fontsize=7.5, color="#3a3a3a")
        last = ty
    ax.set_xlim(-0.6, 28.5)
    ax.set_title(f"{date}: model fiyatı ve fiyatı belirleyen santral", loc="left")
    ax.set_xlabel("Saat"); ax.set_ylabel("TL/MWh"); ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.14))
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("date", help="the day to explain (calibration day or a validation day)")
    ap.add_argument("--file", default=None,
                    help="calibrated_hourly.csv (default: data/real/days/2026-12-10/calibrated_hourly.csv)")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args(argv)
    path = Path(a.file) if a.file else ROOT / "data" / "real" / "days" / "2026-12-10" / "calibrated_hourly.csv"
    if not path.exists():
        raise SystemExit(f"{path} yok: önce calibrate.py çalıştırın")
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["date"] == a.date]
    if len(rows) != 24:
        raise SystemExit(f"{path} içinde {a.date} için 24 saat yok ({len(rows)} satır)")
    rows.sort(key=lambda r: int(r["hour"]))
    text = explain(rows, a.date)
    (path.parent / f"price_explanation_{a.date}.md").write_text(text, encoding="utf-8")
    if a.plot:
        plot(rows, path.parent / f"price_explanation_{a.date}.png", a.date)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
