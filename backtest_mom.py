#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار «استراتيجية الزخم المتأرجح» (صورة 15 ديسمبر): اتجاه صاعد + تماسك ثم اختراق بحجم قوي، والخروج بإيقاف متحرك عند SMA20.
الاتجاه: إغلاق > SMA50 وSMA20 > SMA50 وSMA50 صاعدة (5 أيام).
الاختراق: إغلاق فوق أعلى قمة 20 يومًا سابقة، وحجم اليوم >= 1.5 × متوسط 20 يومًا.
التماسك (B): (أعلى - أدنى آخر 20 يومًا) / الإغلاق <= 12%. جفاف الحجم (C): متوسط حجم 10 أيام قبل الاختراق <= 0.8 × متوسط 50 يومًا. السوق (D): متوسط الأسهم المتساوي فوق SMA50.
الوقف: S1 = SMA50 وقت الإشارة | S2 = أدنى 20 يومًا (دعم التماسك). تُتجاهل الإشارة إن كانت المخاطرة >10% أو <1%.
الخروج: إغلاق تحت SMA20 (افتتاح اليوم التالي) أو الوقف أو 60 يومًا. دخول افتتاح اليوم التالي، تكلفة 0.06% لكل جهة.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_strategies as B
import tasi_scanner as T
from backtest_levels import COST
from backtest_pb import market_proxy


def run_symbol(sym, df, mkt, msma, cfg):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    v = df.volume.values.astype(float)
    n = len(df); idx = df.index; cs = df.close
    sma20 = cs.rolling(20).mean().values; sma50 = cs.rolling(50).mean().values
    hh20 = df.high.shift(1).rolling(20).max().values
    ll20 = df.low.shift(1).rolling(20).min().values
    v20 = pd.Series(v).rolling(20).mean().values
    v10p = pd.Series(v).shift(1).rolling(10).mean().values
    v50 = pd.Series(v).rolling(50).mean().values
    turn = (df.close * df.volume).rolling(20).mean().values
    mk = (mkt.reindex(idx, method="ffill") > msma.reindex(idx, method="ffill")).fillna(False).values
    base = np.zeros(n, bool); cons = np.zeros(n, bool); dry = np.zeros(n, bool)
    for i in range(70, n):
        if np.isnan(hh20[i]) or np.isnan(sma50[i - 5]) or np.isnan(v50[i]) or v20[i] <= 0: continue
        trend = c[i] > sma50[i] and sma20[i] > sma50[i] and sma50[i] > sma50[i - 5]
        brk = c[i] > hh20[i] and v[i] >= 1.5 * v20[i] and turn[i] >= cfg.min_turnover
        base[i] = trend and brk
        cons[i] = (hh20[i] - ll20[i]) / c[i] <= 0.12
        dry[i] = v10p[i] <= 0.8 * v50[i]
    sets = {"A اختراق بحجم": base, "B + تماسك": base & cons, "C + جفاف حجم": base & cons & dry, "D = C + السوق": base & cons & dry & mk}
    out = []
    for name, sig in sets.items():
        for stype in ("S1 SMA50", "S2 دعم التماسك"):
            free = 0
            for i in np.flatnonzero(sig):
                if i < free or i >= n - 2: continue
                entry = o[i + 1]
                stop = T.round_down(sma50[i] if stype.startswith("S1") else ll20[i])
                if np.isnan(stop) or entry <= stop: continue
                risk = entry - stop
                if risk / entry < 0.01 or risk / entry > 0.10: continue
                ex = None; j = i + 1
                while j < n - 1:
                    if l[j] <= stop: ex, jx = min(stop, o[j]), j; break
                    if c[j] < sma20[j]: ex, jx = o[j + 1], j + 1; break
                    if j - i >= 60: ex, jx = c[j], j; break
                    j += 1
                if ex is None: break
                r = (ex * (1 - COST) - entry * (1 + COST)) / risk
                out.append(dict(combo=f"{name} | {stype}", sym=sym, date=idx[i], r=r, hold=jx - i))
                free = jx + 1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--period", default="10y")
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--min-bars", type=int, default=300)
    cfg = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.fetch_yahoo(tickers, period=cfg.period)
    data = {k_: v for k_, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}")
    mkt, msma = market_proxy(data)
    allt = []
    for sym, df in data.items():
        allt += run_symbol(sym, df, mkt, msma, cfg)
    tr = pd.DataFrame(allt); tr["year"] = pd.to_datetime(tr.date).dt.year
    rows = []
    for cname in sorted(tr.combo.unique()):
        g = tr[tr.combo == cname]
        row = dict(combo=cname, hold=round(g.hold.mean(), 1), win=f"{round((g.r > 0).mean() * 100, 1)}%")
        for scope, gg in (("الكل", g), ("حتى2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
            st = B.stats(gg.r)
            row[scope] = f"n={st['n']} PF={st['PF']} avgR={st['avgR']}"
        rows.append(row)
    pd.set_option("display.width", 320); pd.set_option("display.max_colwidth", 60)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
