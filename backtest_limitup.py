#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""دراسة حدث: ماذا يحدث بعد إغلاق السهم عند حد الصعود (+9.5% فأكثر)؟
الفرضية (قبل رؤية النتائج): لا ميزة بعد التكاليف؛ الدخول عند افتتاح اليوم التالي لا يختلف عن متوسط الأسهم السائلة.
المجموعات: A = ارتفاع ≥9.5% والإغلاق عند الأعلى (≥99.8% من أعلى اليوم) وأول يوم في السلسلة.
           B = ارتفاع ≥9.5% والإغلاق بعيد عن الأعلى. C = ارتفاع 7% إلى 9.5% (للمقارنة).
العائد: من افتتاح اليوم التالي إلى إغلاق اليوم k (k=1,3,5,10) بعد خصم 0.06% لكل جهة.
المرجع: متوسط كل أيام الأسهم السائلة (سيولة 20 يومًا ≥ 1 مليون) في الفترة نفسها. الفترات: حتى 2022، 2023+، 2025+.
عدد المقارنات في هذا الملف: 3 مجموعات × 4 آفاق × 3 فترات + 6 تقسيمات فرعية، فالنتائج الحدّية قد تكون صدفة."""
import sys
import numpy as np
import pandas as pd
import tasi_scanner as T
from backtest_levels import COST
from backtest_pb import market_proxy

KS = (1, 3, 5, 10)
MIN_TURN = 1_000_000


def symbol_rows(sym, df, mk):
    o, h, c = df.open.values, df.high.values, df.close.values
    v = df.volume.values.astype(float)
    n = len(df)
    if n < 100:
        return None
    chg = np.full(n, np.nan); chg[1:] = c[1:] / c[:-1] - 1
    turn = (df.close * df.volume).rolling(20).mean().values
    v20 = pd.Series(v).shift(1).rolling(20).mean().values
    rows = {"sym": np.full(n, sym), "date": df.index.values, "chg": chg,
            "athigh": c >= 0.998 * h, "volx": np.where(v20 > 0, v / v20, np.nan),
            "turn": turn, "mk": mk.reindex(df.index, method="ffill").fillna(False).astype(bool).values}
    prev = np.full(n, np.nan); prev[1:] = chg[:-1]
    rows["prevchg"] = prev
    gap = np.full(n, np.nan); gap[:-1] = o[1:] / c[:-1] - 1
    rows["gap"] = gap
    for k in KS:
        fr = np.full(n, np.nan)
        m = n - 1 - k
        if m > 0:
            # دخول افتتاح i+1، خروج إغلاق i+k (k=1 يعني إغلاق اليوم التالي نفسه)
            fr[:m] = (c[k:k + m] * (1 - COST)) / (o[1:1 + m] * (1 + COST)) - 1
        rows[f"fr{k}"] = fr
    return pd.DataFrame(rows)


def stats(g, base, label):
    if len(g) == 0:
        print(f"  {label}: لا أحداث"); return
    parts = []
    for k in KS:
        x = g[f"fr{k}"].dropna()
        b = base[f"fr{k}"].dropna()
        if len(x) == 0: continue
        parts.append(f"{k}ي: n={len(x)} متوسط {x.mean()*100:+.2f}% وسيط {x.median()*100:+.2f}% نجاح {(x>0).mean()*100:.0f}% فرق عن المرجع {(x.mean()-b.mean())*100:+.2f}")
    print(f"  {label}:\n     " + "\n     ".join(parts))


def report(df):
    df = df[(df.turn >= MIN_TURN)].copy()
    df["year"] = pd.to_datetime(df.date).dt.year
    periods = {"كل الفترة": df, "حتى 2022": df[df.year <= 2022], "2023+": df[df.year >= 2023], "2025+": df[df.year >= 2025]}
    for pname, pdf in periods.items():
        print(f"\n######## {pname} (أيام سائلة: {len(pdf)}) ########")
        base = pdf
        for k in KS:
            x = base[f"fr{k}"].dropna()
            print(f"  المرجع {k}ي: متوسط {x.mean()*100:+.3f}% وسيط {x.median()*100:+.3f}% نجاح {(x>0).mean()*100:.0f}%")
        A = pdf[(pdf.chg >= 0.095) & pdf.athigh & (pdf.prevchg < 0.095)]
        B = pdf[(pdf.chg >= 0.095) & ~pdf.athigh]
        C = pdf[(pdf.chg >= 0.07) & (pdf.chg < 0.095)]
        stats(A, base, "A: حد الصعود والإغلاق عند الأعلى")
        stats(B, base, "B: ≥9.5% والإغلاق بعيد عن الأعلى")
        stats(C, base, "C: ارتفاع 7%–9.5% (مقارنة)")
        if pname in ("كل الفترة", "2023+"):
            stats(A[A.volx >= 3], base, "A مع حجم ≥3×")
            stats(A[A.volx < 3], base, "A مع حجم <3×")
            stats(A[A.mk], base, "A والسوق فوق متوسطه")
            stats(A[~A.mk], base, "A والسوق تحت متوسطه")
        if len(A):
            print(f"  فجوة افتتاح اليوم التالي في A: متوسط {A.gap.mean()*100:+.2f}% وسيط {A.gap.median()*100:+.2f}%")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tk = T.load_universe("universe.csv")["ticker"].tolist()
    data = {k: v for k, v in T.fetch_yahoo(tk, period="10y").items() if len(v) >= 300}
    print("أسهم:", len(data))
    mkt, msma = market_proxy(data)
    mk = (mkt > msma)
    parts = [symbol_rows(s, df, mk) for s, df in data.items()]
    df = pd.concat([p for p in parts if p is not None], ignore_index=True)
    df = df.dropna(subset=["chg", "turn"])
    print("صفوف:", len(df))
    report(df)
    print("\nتنبيه: بيانات ياهو، تحيز البقاء (أسهم موجودة اليوم فقط)، وعدد مقارنات كبير؛ اعتبر الفروق الصغيرة ضجيجًا.")


if __name__ == "__main__":
    main()
