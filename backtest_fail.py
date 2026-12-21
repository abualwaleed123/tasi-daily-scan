#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""اختبار حالات صفحة 6 (مدرسة القوة الرقمية الثلاثية): الاختراق/الكسر الحقيقي مقابل الفاشل، من شموع المرجع.
الفرضية (كُتبت قبل النتائج): الحالات الفاشلة 4 (قاع ثم إغلاق فوقه) ليست أفضل من الأساس بعد التكلفة، والحالتان 2 و6 لا تتنبآن بهبوط ثابت.
المرجع: قمة آخر شمعة حمراء (إغلاق<افتتاح) وقاع آخر شمعة خضراء خلال آخر 10 أيام قبل يوم الإشارة.
1 اختراق: إغلاق>القمة وإغلاق أمس<=القمة والافتتاح<=القمة | 2 فاشل علوي: high>القمة وclose<القمة | 3 كسر: إغلاق<القاع
4 فاشل سفلي: low<القاع وclose>القاع | 5 اختراق بفجوة: افتتاح>القمة وإغلاق>القمة | 6 فجوة فاشلة: افتتاح>القمة وإغلاق<القمة.
في كل حالة إغلاق أمس على الجانب المقابل. الدخول افتتاح اليوم التالي، عوائد +1/+5/+10 أيام صافية من 2×0.06%، سيولة>=1 مليون.
الأساس: كل الأيام السائلة. فلتر الاتجاه: close>SMA50 وSMA50 صاعد 5 أيام. ثم اختبار صفقات طويلة بخروج SMA20 للحالات 1 و4 و5."""
import sys
import numpy as np
import pandas as pd
import backtest_strategies as B
import tasi_scanner as T
from backtest_levels import COST
from backtest_improve import exit_e0, rr

MIN_TURN = 1_000_000
CASES = {1: "1 اختراق (إغلاق فوق قمة حمراء)", 2: "2 فاشل علوي (تجاوز وأغلق دونها)", 3: "3 كسر (إغلاق تحت قاع خضراء)",
         4: "4 فاشل سفلي (نزل وأغلق فوقه)", 5: "5 اختراق بفجوة", 6: "6 فجوة دون تأكيد"}
HZ = (1, 5, 10)


def events(df):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    n = len(df); cs = df.close
    sma20 = cs.rolling(20).mean().values; sma50 = cs.rolling(50).mean().values
    tr = pd.concat([df.high - df.low, (df.high - cs.shift()).abs(), (df.low - cs.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().values
    turn = (df.close * df.volume).rolling(20).mean().values
    low10 = df.low.rolling(10).min().values
    red = c < o; grn = c > o
    rows = []
    lastH = np.full(n, np.nan); lastL = np.full(n, np.nan)
    ageH = np.zeros(n); ageL = np.zeros(n)
    h_ref = np.nan; h_age = 99; l_ref = np.nan; l_age = 99
    for i in range(n):
        lastH[i] = h_ref if h_age <= 10 else np.nan
        lastL[i] = l_ref if l_age <= 10 else np.nan
        h_age += 1; l_age += 1
        if red[i]: h_ref, h_age = h[i], 1
        if grn[i]: l_ref, l_age = l[i], 1
    for i in range(60, n - 11):
        if np.isnan(sma50[i - 5]) or turn[i] < MIN_TURN or np.isnan(atr[i]): continue
        H, L = lastH[i], lastL[i]
        up = bool(c[i] > sma50[i] and sma50[i] > sma50[i - 5])
        ent = o[i + 1]
        fw = [c[i + k] / ent - 1 - 2 * COST for k in HZ]
        cs_ = [0]  # baseline
        if not np.isnan(H) and c[i - 1] <= H:
            if c[i] > H and o[i] <= H: cs_.append(1)
            if h[i] > H and c[i] < H and o[i] <= H: cs_.append(2)
            if o[i] > H and c[i] > H: cs_.append(5)
            if o[i] > H and c[i] < H: cs_.append(6)
        if not np.isnan(L) and c[i - 1] >= L:
            if c[i] < L: cs_.append(3)
            if l[i] < L and c[i] > L: cs_.append(4)
        for k in cs_:
            rows.append(dict(i=i, date=df.index[i], case=k, up=up, f1=fw[0], f5=fw[1], f10=fw[2]))
    return pd.DataFrame(rows), dict(o=o, h=h, l=l, c=c, n=n, sma20=sma20, atr=atr, low10=low10, idx=df.index)


def long_trades(sym, ev, P, k, stop_mode):
    out = []; free = 0
    o, c, l, n, atr, low10, idx = P["o"], P["c"], P["l"], P["n"], P["atr"], P["low10"], P["idx"]
    for _, r in ev[(ev.case == k) & ev.up].iterrows():
        i = int(r.i)
        if i < free or i >= n - 2: continue
        entry = o[i + 1]
        stop = T.round_down(l[i] if stop_mode == "wick" else min(low10[i], c[i] - 1.5 * atr[i]))
        if entry <= stop: continue
        risk = entry - stop
        if risk / entry < 0.01 or risk / entry > 0.10: continue
        rv, jx = exit_e0(P, i, entry, stop, risk)
        if rv is None: break
        out.append(dict(sym=sym, date=idx[i], r=rv)); free = jx + 1
    return out


def periods(df):
    y = pd.to_datetime(df.date).dt.year
    return (("الكل", df), ("حتى2022", df[y <= 2022]), ("2023+", df[y >= 2023]), ("2025-26", df[y >= 2025]))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tk = T.load_universe("universe.csv")["ticker"].tolist()
    data = {k: v for k, v in T.fetch_yahoo(tk, period="10y").items() if len(v) >= 300}
    print("أسهم:", len(data))
    evs = []; trs = {(1, "std"): [], (5, "std"): [], (4, "wick"): [], (4, "std"): []}
    for s, df in data.items():
        ev, P = events(df)
        if ev.empty: continue
        ev["sym"] = s; evs.append(ev)
        for (k, m) in trs: trs[(k, m)] += long_trades(s, ev, P, k, m)
    E = pd.concat(evs)
    for upf in (False, True):
        print(f"\n===== دراسة حدث: {'في اتجاه صاعد فقط' if upf else 'كل الحالات'} (عوائد صافية بعد 2×0.06%، الدخول افتتاح اليوم التالي) =====")
        sub = E[E.up] if upf else E
        for k in [0, 1, 2, 3, 4, 5, 6]:
            g = sub[sub.case == k]; name = "الأساس (كل الأيام السائلة)" if k == 0 else CASES[k]
            line = f"{name:36s}"
            for pn, gg in periods(g):
                if len(gg) < 30: line += f" | {pn}: n={len(gg)}"; continue
                line += f" | {pn}: n={len(gg)} 5د متوسط={gg.f5.mean()*100:+.2f}% وسيط={gg.f5.median()*100:+.2f}% نجاح={((gg.f5>0).mean())*100:.0f}%"
            print(line)
    print("\n===== صفقات طويلة بخروج SMA20 (اتجاه صاعد فقط) =====")
    for (k, m), tr in trs.items():
        tr = pd.DataFrame(tr); name = f"حالة {k} وقف {'ذيل يوم الإشارة' if m == 'wick' else 'القياسي'}"
        if tr.empty: print(name, "لا صفقات"); continue
        line = f"{name:34s}"
        for pn, gg in periods(tr):
            if len(gg) == 0: line += f" | {pn}: -"; continue
            st = B.stats(gg.r); line += f" | {pn}: n={st['n']} PF={st['PF']} avgR={st['avgR']}"
        print(line)
    print("\nتنبيه: بلا انزلاق وبلا قيد مراكز، بيانات ياهو وتحيز البقاء، أحداث متراكبة بين الأسهم (ليست مستقلة)، وعدد المقارنات كبير فاعتبر الفروق الصغيرة ضجيجًا.")


if __name__ == "__main__":
    main()
