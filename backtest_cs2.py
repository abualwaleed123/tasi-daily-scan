#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
هل يمكن تقليل إشارات Candle Strength دون خسارة الجودة؟ اختبار فلاتر على إشارة الشراء.
الأساس CS-C: دخول افتتاح اليوم التالي، وقف = قاع آخر شمعة خضراء قوية، مخاطرة 1-8%، خروج بإشارة البيع أو الوقف، النتيجة R، تكلفة 0.06%.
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


def sigs(df, margin=0.0, false_exit=True, body_min=0.55):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    n = len(df); rng = np.maximum(h - l, 1e-6); br = np.abs(c - o) / rng
    bull = (c > o) & (br >= body_min); bear = (c < o) & (br >= body_min)
    nan = np.nan; bullLow = bearHigh = broken = nan; main = 0; last = 0
    buy = np.zeros(n, bool); sell = np.zeros(n, bool); bl = np.full(n, nan)
    for k in range(1, n):
        if bull[k - 1]: bullLow = l[k - 1]
        if bear[k - 1]: bearHigh = h[k - 1]
        lvl = bearHigh * (1 + margin) if not np.isnan(bearHigh) else nan
        bb = (not np.isnan(lvl)) and c[k] > lvl and c[k - 1] <= lvl
        sb = (not np.isnan(bullLow)) and c[k] < bullLow and c[k - 1] >= bullLow
        if bb: broken = bearHigh; main = 1
        elif sb: main = -1
        fb = false_exit and main == 1 and (not np.isnan(broken)) and c[k] < broken and c[k - 1] >= broken
        prev = last
        if bb: last = 1
        elif sb or fb: last = -1
        buy[k] = bb and prev != 1
        sell[k] = (sb or fb) and prev != -1
        bl[k] = bullLow
    return buy, sell, bl, br, bull


def simulate(df, buy, sell, bl, ok, cooldown, cfg, tag, sym, out):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    n = len(df); idx = df.index; free = 0
    turn = (df.close * df.volume).rolling(20).mean().values
    for k in range(260, n - 2):
        if k < free or not buy[k] or not ok[k]: continue
        if np.isnan(turn[k]) or turn[k] < cfg.min_turnover: continue
        stop = T.round_down(bl[k]) if not np.isnan(bl[k]) else np.nan
        entry = o[k + 1]
        if np.isnan(stop) or entry <= stop: continue
        risk = entry - stop
        if risk / entry < 0.01 or risk / entry > 0.08: continue
        ex = None; m = k + 1
        while m < n - 1:
            if l[m] <= stop: ex, jx = min(stop, o[m]), m; break
            if sell[m]: ex, jx = o[m + 1], m + 1; break
            m += 1
        if ex is None: break
        r = (ex * (1 - COST) - entry * (1 + COST)) / risk
        out.append(dict(combo=tag, sym=sym, date=idx[k], r=r, hold=jx - k))
        free = jx + 1 + cooldown


def run_symbol(sym, df, cfg):
    idx = df.index; n = len(df)
    c = df.close.values
    sma50 = pd.Series(c).rolling(50).mean().values
    wb, _ = TP.resample_complete(df, "W")
    wp = levels_v5(wb[["open", "high", "low", "close"]])["pos"].reindex(idx, method="ffill").fillna(False).astype(bool).values
    out = []
    b0, s0, bl0, br0, bull0 = sigs(df)
    allok = np.ones(n, bool)
    simulate(df, b0, s0, bl0, allok, 0, cfg, "0 الأصل", sym, out)
    simulate(df, b0, s0, bl0, bull0, 0, cfg, "1 شمعة الاختراق خضراء قوية", sym, out)
    simulate(df, b0, s0, bl0, allok, 10, cfg, "2 فاصل 10 جلسات بعد الخروج", sym, out)
    simulate(df, b0, s0, bl0, c > sma50, 0, cfg, "3 فوق SMA50", sym, out)
    b1, s1, bl1, _, bull1 = sigs(df, margin=0.005)
    simulate(df, b1, s1, bl1, allok, 0, cfg, "4 اختراق بهامش 0.5%", sym, out)
    b2, s2, bl2, _, bull2 = sigs(df, false_exit=False)
    simulate(df, b2, s2, bl2, allok, 0, cfg, "5 بلا خروج الاختراق الكاذب", sym, out)
    simulate(df, b1, s1, bl1, bull1 & (c > sma50), 10, cfg, "6 (1+2+3+4)", sym, out)
    simulate(df, b2, s2, bl2, bull2 & wp, 0, cfg, "7 (1+5+أسبوعي)", sym, out)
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
    allt = []
    for sym, df in data.items():
        allt += run_symbol(sym, df, cfg)
    tr = pd.DataFrame(allt); tr["year"] = pd.to_datetime(tr.date).dt.year
    rows = []
    for cname in sorted(tr.combo.unique()):
        g = tr[tr.combo == cname]
        row = dict(combo=cname, hold=round(g.hold.mean(), 1), win=f"{round((g.r > 0).mean() * 100, 1)}%")
        for scope, gg in (("الكل", g), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
            st = B.stats(gg.r)
            row[scope] = f"n={st['n']} PF={st['PF']} avgR={st['avgR']}"
        rows.append(row)
    pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 60)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
