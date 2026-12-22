#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""اختبار «ضغط بولنجر ثم اختراق» (ادعاء نسبة نجاح 80%). الفرضية قبل النتائج: لا يتفوق على الاختراق العادي لأعلى 20 يومًا بعد 2023،
ونسبة النجاح العالية لا تظهر إلا بهدف قريب ووقف بعيد دون ربح فعلي.
الإشارة: عرض نطاق بولنجر(20،2)/المنتصف في أدنى 10% أو 20% من آخر 120 يومًا خلال آخر 5 أيام، ثم إغلاق اليوم فوق النطاق العلوي (وأمس لا).
الشاهد: إغلاق فوق أعلى 20 يومًا سابقة. الدخول افتتاح التالي، الوقف الأدنى من (أدنى 10 أيام) و(الإغلاق-1.5ATR) بُعد 1-10%،
الخروج: E0 إغلاق تحت SMA20 (أقصى 40 يومًا) أو T هدف ثابت 1.5R (أقصى 40 يومًا). سيولة>=1 مليون، تكلفة 0.06%/جهة، بلا قيد مراكز."""
import sys
import numpy as np
import pandas as pd
import backtest_strategies as B
import tasi_scanner as T
from backtest_levels import COST
from backtest_improve import exit_e0, rr
from backtest_pb import market_proxy

MIN_TURN = 1_000_000


def exit_target(P, i, entry, stop, risk, mult=1.5, max_hold=40):
    o, h, l, c, n = P["o"], P["h"], P["l"], P["c"], P["n"]
    tgt = entry + mult * risk; j = i + 1
    while j < n - 1:
        if l[j] <= stop: return rr(min(stop, o[j]), entry, risk), j
        if h[j] >= tgt: return rr(max(tgt, o[j]) if o[j] >= tgt else tgt, entry, risk), j
        if j - i >= max_hold: return rr(c[j], entry, risk), j
        j += 1
    return None, None


def run_symbol(s, df, mk):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close")); n = len(df); idx = df.index
    cs = df.close; sma20s = cs.rolling(20).mean(); sd = cs.rolling(20).std(ddof=0)
    up = (sma20s + 2 * sd).values; bw = ((4 * sd) / sma20s)
    rank = bw.rolling(120).apply(lambda x: (x[:-1] <= x[-1]).mean() if False else (x <= x[-1]).mean(), raw=True).values
    tr = pd.concat([df.high - df.low, (df.high - cs.shift()).abs(), (df.low - cs.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().values; turn = (df.close * df.volume).rolling(20).mean().values
    low10 = df.low.rolling(10).min().values; hh20 = df.high.shift(1).rolling(20).max().values
    P = dict(o=o, h=h, l=l, c=c, n=n, sma20=sma20s.values)
    sigs = {"ضغط 10%": np.zeros(n, bool), "ضغط 20%": np.zeros(n, bool), "شاهد: اختراق 20 يومًا": np.zeros(n, bool)}
    for i in range(130, n - 2):
        if turn[i] < MIN_TURN or np.isnan(atr[i]) or np.isnan(up[i]) or np.isnan(hh20[i]): continue
        brk = c[i] > up[i] and c[i - 1] <= up[i - 1]
        if brk:
            rk = np.nanmin(rank[i - 5:i])
            sigs["ضغط 10%"][i] = rk <= 0.10; sigs["ضغط 20%"][i] = rk <= 0.20
        sigs["شاهد: اختراق 20 يومًا"][i] = c[i] > hh20[i] and c[i - 1] <= hh20[i - 1]
    rows = []
    for name, m in sigs.items():
        for ex in ("E0", "T1.5"):
            free = 0
            for i in np.flatnonzero(m):
                if i < free: continue
                entry = o[i + 1]; stop = T.round_down(min(low10[i], c[i] - 1.5 * atr[i]))
                if np.isnan(stop) or entry <= stop: continue
                risk = entry - stop
                if risk / entry < 0.01 or risk / entry > 0.10: continue
                r, jx = exit_e0(P, i, entry, stop, risk) if ex == "E0" else exit_target(P, i, entry, stop, risk)
                if r is None: break
                rows.append(dict(sym=s, date=idx[i], r=r, cfg=name, ex=ex, mk=bool(mk[i]))); free = jx + 1
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tk = T.load_universe("universe.csv")["ticker"].tolist()
    data = {k: v for k, v in T.fetch_yahoo(tk, period="10y").items() if len(v) >= 300}
    print("أسهم:", len(data))
    mkt, msma = market_proxy(data); rows = []
    for s, df in data.items():
        ok = (mkt.reindex(df.index, method="ffill") > msma.reindex(df.index, method="ffill")).fillna(False).values
        rows += run_symbol(s, df, ok)
    tr = pd.DataFrame(rows); tr["year"] = pd.to_datetime(tr.date).dt.year
    for ex, exn in (("E0", "خروج SMA20"), ("T1.5", "هدف ثابت 1.5R")):
        for title, sub in (("بلا فلتر سوق", tr), ("السوق فوق متوسطه", tr[tr.mk])):
            print(f"\n===== {exn} | {title} =====")
            for k in ["ضغط 10%", "ضغط 20%", "شاهد: اختراق 20 يومًا"]:
                g = sub[(sub.cfg == k) & (sub.ex == ex)]; line = f"{k:24s}"
                for pn, gg in (("الكل", g), ("حتى2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
                    if len(gg) == 0: line += f" | {pn}: -"; continue
                    st = B.stats(gg.r); line += f" | {pn}: n={st['n']} نجاح={(gg.r>0).mean()*100:.0f}% PF={st['PF']} avgR={st['avgR']}"
                print(line)
    print("\nتنبيه: بلا انزلاق وبلا قيد مراكز، تحيز البقاء، الصفقات متراكبة بين الأسهم، الحكم بفترة 2023+ والفروق الصغيرة ضجيج.")


if __name__ == "__main__":
    main()
