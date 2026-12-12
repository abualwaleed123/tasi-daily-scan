#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار ربحية إشارات مؤشر "Candle Strength & False Breakout" المنشور (الكود الحرفي) على الأسهم السعودية.
دخول عند افتتاح اليوم التالي لإشارة الشراء، خروج عند افتتاح اليوم التالي لإشارة البيع. تكلفة 0.06% لكل جهة.
المتغيرات:
  CS-A : إشارة إلى إشارة، النتيجة بالنسبة المئوية (بلا وقف)
  CS-F : CS-A + الاتجاه الأسبوعي إيجابي (levels_v5 أسبوعي)
  CS-C : وقف = قاع آخر شمعة خضراء قوية وقت الإشارة (يوميًا أثناء اليوم) + خروج بإشارة البيع، مخاطرة 1-8%، النتيجة بوحدة R
  CS-E : CS-C + الاتجاه الأسبوعي إيجابي
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_strategies as B
import tasi_scanner as T
import triple_power as TP
from backtest_levels import COST
from backtest_levels4 import levels_v5


def cs_signals(df, body_min=0.55):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    n = len(df)
    rng = np.maximum(h - l, 1e-6)
    br = np.abs(c - o) / rng
    bull = (c > o) & (br >= body_min)
    bear = (c < o) & (br >= body_min)
    nan = np.nan
    bullLow = nan; bearHigh = nan; broken = nan
    main = 0; last = 0
    buy = np.zeros(n, bool); sell = np.zeros(n, bool)
    bl = np.full(n, nan)
    for k in range(1, n):
        if bull[k - 1]: bullLow = l[k - 1]
        if bear[k - 1]: bearHigh = h[k - 1]
        buyBreak = (not np.isnan(bearHigh)) and c[k] > bearHigh and c[k - 1] <= bearHigh
        sellBreak = (not np.isnan(bullLow)) and c[k] < bullLow and c[k - 1] >= bullLow
        if buyBreak: broken = bearHigh
        if buyBreak: main = 1
        elif sellBreak: main = -1
        falseBuy = main == 1 and (not np.isnan(broken)) and c[k] < broken and c[k - 1] >= broken
        prev_last = last
        if buyBreak: last = 1
        elif sellBreak or falseBuy: last = -1
        buy[k] = buyBreak and prev_last != 1
        sell[k] = (sellBreak or falseBuy) and prev_last != -1
        bl[k] = bullLow
    return buy, sell, bl


def run_symbol(sym, df, cfg):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    n = len(df); idx = df.index
    buy, sell, bl = cs_signals(df)
    turn = (df.close * df.volume).rolling(20).mean().values
    wb, _ = TP.resample_complete(df, "W")
    wres = levels_v5(wb[["open", "high", "low", "close"]])
    wp = wres["pos"].reindex(idx, method="ffill").fillna(False).astype(bool).values
    trades = []
    sell_idx = np.flatnonzero(sell)
    def next_sell(k):
        j = sell_idx[sell_idx > k]
        return int(j[0]) if len(j) else None
    for weekly in (False, True):
        free = 0
        for k in range(260, n - 2):
            if k < free or not buy[k]: continue
            if np.isnan(turn[k]) or turn[k] < cfg.min_turnover: continue
            if weekly and not wp[k]: continue
            j = next_sell(k)
            if j is None or j + 1 >= n: continue
            entry = o[k + 1]
            ex = o[j + 1]
            pct = (ex * (1 - COST)) / (entry * (1 + COST)) - 1
            trades.append(dict(combo="CS-F" if weekly else "CS-A", sym=sym, date=idx[k], r=pct, hold=j - k))
            free = j + 2
        # R-based with stop
        free = 0
        for k in range(260, n - 2):
            if k < free or not buy[k]: continue
            if np.isnan(turn[k]) or turn[k] < cfg.min_turnover: continue
            if weekly and not wp[k]: continue
            stop = T.round_down(bl[k]) if not np.isnan(bl[k]) else np.nan
            entry = o[k + 1]
            if np.isnan(stop) or entry <= stop: continue
            risk = entry - stop
            if risk / entry < 0.01 or risk / entry > 0.08: continue
            ex = None; m = k + 1; jx = None
            while m < n - 1:
                if l[m] <= stop: ex, jx = min(stop, o[m]), m; break
                if sell[m]: ex, jx = o[m + 1], m + 1; break
                m += 1
            if ex is None: break
            r = (ex * (1 - COST) - entry * (1 + COST)) / risk
            trades.append(dict(combo="CS-E" if weekly else "CS-C", sym=sym, date=idx[k], r=r, hold=jx - k))
            free = jx + 1
    return trades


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
    allt = []
    for sym, df in data.items():
        allt += run_symbol(sym, df, cfg)
    tr = pd.DataFrame(allt)
    tr["year"] = pd.to_datetime(tr.date).dt.year
    rows = []
    for cname in ("CS-A", "CS-F", "CS-C", "CS-E"):
        g = tr[tr.combo == cname]
        row = dict(combo=cname, hold=round(g.hold.mean(), 1) if len(g) else None)
        for scope, gg in (("الكل", g), ("حتى2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
            st = B.stats(gg.r)
            row[scope] = f"n={st['n']} PF={st['PF']} avg={st['avgR']}"
        rows.append(row)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(pd.DataFrame(rows).to_string(index=False))
    for cname in ("CS-A", "CS-C"):
        g = tr[tr.combo == cname]
        print(f"\n{cname}: نسبة الرابحة {round((g.r > 0).mean() * 100, 1)}%  الوسيط {round(g.r.median(), 4)}")
    yr = {}
    for (cn, y), g in tr.groupby(["combo", "year"]):
        yr.setdefault(cn, {})[y] = f"{B.stats(g.r)['PF']}({len(g)})"
    print("\nPF(n) حسب السنة")
    print(pd.DataFrame(yr).T.to_string())


if __name__ == "__main__":
    main()
