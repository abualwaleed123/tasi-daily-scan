#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
مقارنة نموذج الإطار القديم (v1) بالمعدّل (v2) على مستويات منشورة في تغريدات 7 ديسمبر 2026 (17 حالة):
  neg   : نقطة العودة (LOOK AGAIN) لإطار سلبي
  lv    : قمة الشمعة البيعية (البرتقالي العلوي) لإطار إيجابي
  sl    : وقف الإطار (SL) لإطار إيجابي
  negL  : قاع شمعة الاختراق السابقة (أساس الأهداف السلبية)، negR: مداها
يجرّب حد حجم الشمعة (0.01 .. 0.02) ويطبع عدد المطابقات لكل نموذج، ثم تفصيل v2.
نقبل المطابقة إذا طابقت بيانات 7 أو 6 ديسمبر (التغريدات نُشرت خلال اليوم)، وللأسبوعي مع الشمعة الجارية أو بدونها.
"""
import sys

import numpy as np
import pandas as pd

import tasi_scanner as T
import triple_power as TP

# (رمز، إطار، نوع، قيمة)
CASES = [
    ("1202", "D", "neg", 13.55), ("1202", "W", "neg", 15.30),
    ("1202", "D", "negL", 14.81), ("1202", "D", "negR", 0.59), ("1202", "W", "negL", 17.12), ("1202", "W", "negR", 1.78),
    ("1020", "W", "neg", 11.34), ("1020", "W", "negL", 11.69), ("1020", "W", "negR", 0.61),
    ("1020", "D", "lv", 10.83), ("1020", "D", "sl", 10.73),
    ("2230", "W", "neg", 6.79), ("2230", "W", "negL", 7.81), ("2230", "W", "negR", 0.66),
    ("2230", "D", "lv", 6.22), ("2230", "D", "sl", 6.15),
    ("1304", "W", "neg", 33.74), ("1304", "W", "negL", 34.50), ("1304", "W", "negR", 5.60),
    ("1304", "D", "lv", 31.20), ("1304", "D", "sl", 30.90),
    ("2020", "W", "neg", 118.20), ("2020", "W", "negL", 123.90), ("2020", "W", "negR", 7.60),
    ("2020", "D", "lv", 113.50), ("2020", "D", "sl", 113.80),
    ("1324", "W", "neg", 38.74), ("1324", "W", "negL", 41.00), ("1324", "W", "negR", 2.00),
    ("1150", "D", "neg", 21.89), ("1150", "W", "neg", 23.74),
    ("1150", "D", "negL", 21.75), ("1150", "D", "negR", 0.41), ("1150", "W", "negL", 24.86), ("1150", "W", "negR", 1.14),
    ("2370", "D", "neg", 30.00), ("2370", "W", "neg", 30.86),
    ("2370", "D", "negL", 30.16), ("2370", "D", "negR", 0.84), ("2370", "W", "negL", 31.90), ("2370", "W", "negR", 3.88),
    ("4170", "W", "neg", 11.88), ("4170", "D", "lv", 10.30),
    ("7030", "W", "neg", 8.79), ("7030", "D", "lv", 8.64), ("7030", "D", "sl", 8.66),
    ("2281", "D", "lv", 48.78), ("2281", "D", "sl", 49.04), ("2281", "W", "lv", 49.30), ("2281", "W", "sl", 46.42),
    ("2382", "D", "lv", 8.49), ("2382", "D", "sl", 8.21), ("2382", "W", "lv", 8.30), ("2382", "W", "sl", 8.11),
    ("2286", "D", "lv", 3.86), ("2286", "D", "sl", 3.86), ("2286", "W", "lv", 3.84), ("2286", "W", "sl", 3.86),
    ("1140", "D", "lv", 20.09), ("1140", "D", "sl", 20.33), ("1140", "W", "lv", 20.82), ("1140", "W", "sl", 19.88),
    ("8030", "D", "lv", 13.29), ("8030", "D", "sl", 13.45), ("8030", "W", "lv", 13.74), ("8030", "W", "sl", 13.20),
]
# حالات تعرض خطًا عند الامتداد: نتحقق منها بنفس المقارنة (lv/sl)
SIZES = (0.010, 0.0125, 0.015, 0.020)
ASOFS = ("2026-12-07", "2026-12-06")


def weekly_bars(df, live):
    key = df.index + pd.to_timedelta((3 - df.index.weekday) % 7, unit="D")
    g = df.groupby(key)
    bars = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                         "close": g["close"].last(), "end": df.index.to_series().groupby(key).last()}).set_index("end")
    if not live:
        full, _ = TP.resample_complete(df, "W")
        return full
    return bars


def bars_for(df, tf, asof, live):
    d = df[df.index <= pd.Timestamp(asof)]
    if tf == "D":
        return d[["open", "high", "low", "close"]]
    return weekly_bars(d, live)


def got_value(res, kind):
    last = res.iloc[-1]
    if kind == "neg":
        return None if last.pos or pd.isna(last.level) else float(last.level)
    if kind == "lv":
        return float(last.level) if last.pos and not pd.isna(last.level) else None
    if kind == "sl":
        return float(last.stop_cur) if last.pos and not pd.isna(last.stop_cur) else None
    if kind == "negL":
        v = last.get("neg_low", np.nan)
        return None if pd.isna(v) else float(v)
    if kind == "negR":
        v = last.get("neg_range", np.nan)
        return None if pd.isna(v) else float(v)


def close_enough(a, b):
    return a is not None and abs(a - b) <= max(0.011, 0.0006 * b)


def evaluate(data, model, size, alt=False):
    fn = {"v2": TP.levels_v2, "v2k": lambda b, bm, sz: TP.levels_v2(b, bm, sz, keep_lv=True)}.get(model, TP.levels)
    out = {}
    for (t, tf, kind, val) in CASES:
        if t not in data:
            out[(t, tf, kind)] = (val, None, False)
            continue
        best = None
        ok = False
        for asof in ASOFS:
            for live in ((False, True) if tf == "W" else (False,)):
                b = bars_for(data[t], tf, asof, live)
                if len(b) < 12:
                    continue
                res = fn(b, 0.5, size)
                if alt:
                    res = res.copy()
                    res['neg_low'] = res['sell_low']
                    res['neg_range'] = res['sell_range']
                if model == "v1":
                    # النموذج القديم لا يعرف neg_low/neg_range
                    for c_ in ("neg_low", "neg_range", "stop_cur"):
                        if c_ not in res:
                            res[c_] = np.nan
                g = got_value(res, kind)
                if best is None or (g is not None and close_enough(g, val)):
                    best = g
                if close_enough(g, val):
                    ok = True
                    break
            if ok:
                break
        out[(t, tf, kind)] = (val, best, ok)
    return out


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    need = sorted({c[0] for c in CASES})
    data = T.fetch_yahoo(need, period="5y")
    for t in [t for t in need if t not in data]:
        data.update(T.fetch_yahoo([t], period="5y"))
    print("بدون بيانات:", [t for t in need if t not in data])
    for t in need:
        if t in data:
            print(t, data[t].index[-1].date(), round(float(data[t].close.iloc[-1]), 2))

    kinds = ("neg", "lv", "sl", "negL", "negR")
    rows = []
    store = {}
    for model in ("v1", "v2", "v2k"):
        for s in SIZES:
            r = evaluate(data, model, s)
            store[(model, s)] = r
            row = dict(model=model, size=s)
            tot = 0
            for k in kinds:
                items = [v for (t, tf, kk), v in r.items() if kk == k]
                m = sum(1 for v in items if v[2])
                row[k] = f"{m}/{len(items)}"
                tot += m
            row["total"] = tot
            rows.append(row)
    print("\n=== عدد المطابقات (v1 القديم، v2 الجديد) × حد الحجم ===")
    print(pd.DataFrame(rows).to_string(index=False))
    best = max(((m, s) for m in ("v2",) for s in SIZES), key=lambda x: sum(1 for v in store[x].values() if v[2]))
    print("\n=== تفصيل v2 بأفضل حد حجم:", best[1], "===")
    for (t, tf, kk), (val, got, ok) in store[best].items():
        print(f"{t} {tf} {kk}: المنشور {val}  حسابي {None if got is None else round(got, 2)}  {'✓' if ok else '✗'}")
    print("\n=== تفصيل v1 (للمقارنة) بنفس الحد ===")
    for (t, tf, kk), (val, got, ok) in store[("v1", best[1])].items():
        if not ok:
            print(f"{t} {tf} {kk}: المنشور {val}  حسابي {None if got is None else round(got, 2)}  ✗")
    print("\n=== بديل: أساس الأهداف السلبية = قاع ومدى الشمعة البيعية نفسها (بدل شمعة الاختراق) ===")
    for sz in SIZES:
        ra = evaluate(data, "v2", sz, alt=True)
        rb = store[("v2", sz)]
        for k in ("negL", "negR"):
            ia = [v for (t, tf, kk), v in ra.items() if kk == k]
            ib = [v for (t, tf, kk), v in rb.items() if kk == k]
            print(f"size={sz} {k}: بديل {sum(1 for v in ia if v[2])}/{len(ia)}  الحالي {sum(1 for v in ib if v[2])}/{len(ib)}")
    ra = evaluate(data, "v2", best[1], alt=True)
    print("\nتفصيل البديل بحد", best[1])
    for (t, tf, kk), (val, got, ok) in ra.items():
        if kk in ("negL", "negR"):
            print(f"{t} {tf} {kk}: المنشور {val}  البديل {None if got is None else round(got, 2)}  {'✓' if ok else '✗'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
