#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""اختباران في ملف واحد (فرضياتهما كُتبت قبل النتائج):
أ) فلتر اتساع السوق: هل يحسّن الدخول فقط حين تكون نسبة الأسهم السائلة فوق SMA50 أعلى من عتبة (40/50/60%)؟
   الفرضية: لا يتفوق بوضوح على فلتر السوق الحالي (متوسط الأسهم فوق SMA50).
ب) متغيرات الخروج: E0 (إغلاق تحت SMA20) مقابل: E1 نقل الوقف للتعادل بعد +1R، E2 وقف متحرك 3×ATR بلا SMA20،
   E3 خروج زمني بعد 20 يومًا، E4 بيع نصف الكمية عند +2R والباقي E0.
   الفرضية: لا تحسّن ثابت عبر الفترات.
الإشارتان: ارتداد في اتجاه صاعد (+فلتر) واختراق بحجم، الدخول افتتاح اليوم التالي، الوقف الأدنى من (أدنى 10 أيام) و(الإغلاق-1.5 ATR)،
بُعد الوقف 1%–10%، أقصى مدة 40 يومًا (60 لـE2)، تكلفة 0.06% لكل جهة. الوحدة R = مخاطرة الصفقة. بلا قيد عدد المراكز (كل الإشارات)."""
import sys
import numpy as np
import pandas as pd
import backtest_strategies as B
import tasi_scanner as T
import triple_power as TP
from backtest_levels import COST
from backtest_pb import rsi14, market_proxy

MIN_TURN = 1_000_000


def breadth_series(data):
    ab = pd.concat([(d.close > d.close.rolling(50).mean()).where(d.close.rolling(50).mean().notna()).astype(float).rename(s)
                    for s, d in data.items()], axis=1)
    return ab.mean(axis=1)


def prep(df, mkt, msma, breadth):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    v = df.volume.values.astype(float)
    n = len(df); idx = df.index; cs = df.close
    sma20 = cs.rolling(20).mean().values; sma50 = cs.rolling(50).mean().values
    tr = pd.concat([df.high - df.low, (df.high - cs.shift()).abs(), (df.low - cs.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().values; rs = rsi14(cs).values
    turn = (df.close * df.volume).rolling(20).mean().values
    low10 = df.low.rolling(10).min().values
    hh20 = df.high.shift(1).rolling(20).max().values
    v20 = pd.Series(v).rolling(20).mean().values
    wb, _ = TP.resample_complete(df, "W"); wc = wb.close; ws = wc.rolling(20).mean()
    wdown = ((wc < ws) & (ws < ws.shift(3))).reindex(idx, method="ffill").fillna(False).astype(bool).values
    mk = (mkt.reindex(idx, method="ffill") > msma.reindex(idx, method="ffill")).fillna(False).values
    br_ = breadth.reindex(idx, method="ffill").values
    pb = np.zeros(n, bool); bo = np.zeros(n, bool)
    for i in range(60, n):
        if np.isnan(atr[i]) or np.isnan(sma50[i - 5]) or np.isnan(rs[i]) or np.isnan(hh20[i]) or v20[i] <= 0: continue
        if wdown[i] or turn[i] < MIN_TURN: continue
        pb[i] = (c[i] > sma20[i] and c[i] > sma50[i] and sma50[i] > sma50[i - 5] and l[i] <= sma20[i] + 0.5 * atr[i] and 40 <= rs[i] <= 60)
        bo[i] = (c[i] > hh20[i] and v[i] >= 1.5 * v20[i] and c[i] > sma50[i])
    return dict(o=o, h=h, l=l, c=c, n=n, idx=idx, sma20=sma20, atr=atr, low10=low10, pb=pb, bo=bo, mk=mk, br=br_)


def rr(ex, entry, risk):
    return (ex * (1 - COST) - entry * (1 + COST)) / risk


def exit_e0(P, i, entry, stop, risk, max_hold=40, be=False, time_stop=None, half2r=False):
    o, h, l, c, n, sma20 = P["o"], P["h"], P["l"], P["c"], P["n"], P["sma20"]
    cur = stop; r1 = None; tgt = entry + 2 * risk
    j = i + 1
    while j < n - 1:
        if l[j] <= cur:
            ex = min(cur, o[j]); jx = j
            r = rr(ex, entry, risk)
            return (0.5 * r1 + 0.5 * r if half2r and r1 is not None else r), jx
        if half2r and r1 is None and h[j] >= tgt:
            r1 = rr(max(tgt, o[j]) if o[j] >= tgt else tgt, entry, risk)
        if be and h[j] >= entry + risk: cur = max(cur, entry)
        if c[j] < sma20[j]:
            ex = o[j + 1]; jx = j + 1
            r = rr(ex, entry, risk)
            return (0.5 * r1 + 0.5 * r if half2r and r1 is not None else r), jx
        lim = time_stop if time_stop else max_hold
        if j - i >= lim:
            r = rr(c[j], entry, risk)
            return (0.5 * r1 + 0.5 * r if half2r and r1 is not None else r), j
        j += 1
    return None, None


def exit_atr(P, i, entry, stop, risk):
    o, h, l, c, n, atr = P["o"], P["h"], P["l"], P["c"], P["n"], P["atr"]
    hh = h[i + 1]; j = i + 1
    while j < n - 1:
        trail = max(stop, hh - 3 * atr[i])
        if l[j] <= trail:
            return rr(min(trail, o[j]), entry, risk), j
        hh = max(hh, h[j])
        if j - i >= 60:
            return rr(c[j], entry, risk), j
        j += 1
    return None, None


def trades_for(sym, P, sigkey, sigmask, exits):
    o, c, n, atr, low10, idx = P["o"], P["c"], P["n"], P["atr"], P["low10"], P["idx"]
    out = []
    for ename in exits:
        free = 0
        for i in np.flatnonzero(sigmask):
            if i < free or i >= n - 2: continue
            entry = o[i + 1]
            stop = T.round_down(min(low10[i], c[i] - 1.5 * atr[i]))
            if np.isnan(stop) or entry <= stop: continue
            risk = entry - stop
            if risk / entry < 0.01 or risk / entry > 0.10: continue
            if ename == "E0 إغلاق تحت SMA20": r, jx = exit_e0(P, i, entry, stop, risk)
            elif ename == "E1 وقف للتعادل بعد +1R": r, jx = exit_e0(P, i, entry, stop, risk, be=True)
            elif ename == "E2 وقف متحرك 3×ATR": r, jx = exit_atr(P, i, entry, stop, risk)
            elif ename == "E3 خروج زمني 20 يومًا": r, jx = exit_e0(P, i, entry, stop, risk, time_stop=20)
            elif ename == "E4 نصف عند +2R": r, jx = exit_e0(P, i, entry, stop, risk, half2r=True)
            if r is None: break
            out.append(dict(sym=sym, date=idx[i], r=r, hold=jx - i, cfg=sigkey, exit=ename))
            free = jx + 1
    return out


def show(tr, key, title):
    tr = tr.copy(); tr["year"] = pd.to_datetime(tr.date).dt.year
    print(f"\n===== {title} =====")
    for k in key:
        g = tr[tr.cfg == k] if "cfg" in tr and k in set(tr.cfg) else tr[tr.exit == k]
        line = f"{k:28s}"
        for sc, gg in (("الكل", g), ("حتى2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
            if len(gg) == 0: line += f" | {sc}: -"; continue
            st = B.stats(gg.r); line += f" | {sc}: n={st['n']} PF={st['PF']} avgR={st['avgR']}"
        print(line)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tk = T.load_universe("universe.csv")["ticker"].tolist()
    data = {k: v for k, v in T.fetch_yahoo(tk, period="10y").items() if len(v) >= 300}
    print("أسهم:", len(data))
    mkt, msma = market_proxy(data)
    breadth = breadth_series(data)
    print("اتساع السوق: متوسط %.0f%% | أدنى %.0f%% | أعلى %.0f%%" % (breadth.mean() * 100, breadth.min() * 100, breadth.max() * 100))
    ths = (0.40, 0.50, 0.60)
    tests_a, tests_b = [], []
    E0 = ["E0 إغلاق تحت SMA20"]
    EALL = ["E0 إغلاق تحت SMA20", "E1 وقف للتعادل بعد +1R", "E2 وقف متحرك 3×ATR", "E3 خروج زمني 20 يومًا", "E4 نصف عند +2R"]
    for s, df in data.items():
        P = prep(df, mkt, msma, breadth)
        base_pb = P["pb"] & P["mk"]
        tests_a += trades_for(s, P, "ارتداد + فلتر السوق الحالي", base_pb, E0)
        tests_a += trades_for(s, P, "اختراق بلا فلتر", P["bo"], E0)
        tests_a += trades_for(s, P, "اختراق + فلتر السوق الحالي", P["bo"] & P["mk"], E0)
        for th in ths:
            b = np.nan_to_num(P["br"], nan=0.0) > th
            tests_a += trades_for(s, P, f"ارتداد + اتساع>{int(th*100)}%", P["pb"] & b, E0)
            tests_a += trades_for(s, P, f"اختراق + اتساع>{int(th*100)}%", P["bo"] & b, E0)
        tests_b += [dict(x, cfg="ارتداد + فلتر السوق") for x in trades_for(s, P, "x", base_pb, EALL)]
        tests_b += [dict(x, cfg="اختراق") for x in trades_for(s, P, "x", P["bo"], EALL)]
    ta = pd.DataFrame(tests_a)
    keys_a = ["ارتداد + فلتر السوق الحالي"] + [f"ارتداد + اتساع>{int(t*100)}%" for t in ths] + \
             ["اختراق بلا فلتر", "اختراق + فلتر السوق الحالي"] + [f"اختراق + اتساع>{int(t*100)}%" for t in ths]
    show(ta, keys_a, "أ) فلتر اتساع السوق (الخروج E0)")
    tb = pd.DataFrame(tests_b)
    for cfg in ("ارتداد + فلتر السوق", "اختراق"):
        sub = tb[tb.cfg == cfg]
        show(sub, EALL, f"ب) متغيرات الخروج على إشارة: {cfg}")
        for e in EALL:
            g = sub[sub.exit == e]
            print(f"   {e}: متوسط مدة الاحتفاظ {g.hold.mean():.1f} يوم، نجاح {(g.r > 0).mean()*100:.0f}%")
    print("\nتنبيه: بلا قيد عدد المراكز وبلا انزلاق، بيانات ياهو وتحيز البقاء. عدد الاختبارات هنا نحو 20 تركيبة × 4 فترات، فاعتبر الفروق الصغيرة ضجيجًا.")


if __name__ == "__main__":
    main()
