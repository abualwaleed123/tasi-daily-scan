#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار الخطوة اليومية من استراتيجية «راشد» (كسر القاع الفاشل / سحب السيولة):
إشارة يوم t: قاع اليوم < قاع أمس، والإغلاق > قاع أمس. دخول افتتاح t+1، وقف تحت قاع شمعة الإشارة.
الخروج: SW_A هدف = قمة أمس (t-1) أو 5 أيام | SW_B هدف +2R أو 10 أيام | SW_C خروج إغلاق اليوم الخامس.
الفلاتر: بلا، فوق SMA50، فوق SMA200، إغلاق الإشارة في النصف الأعلى من مداها.
المخاطرة 1-8% من الدخول، الوقف أولًا، تكلفة 0.06% لكل جهة، سيولة >= 1 مليون.
"""
import argparse, sys
import numpy as np
import pandas as pd
import backtest_strategies as B
import tasi_scanner as T
from backtest_levels import COST

FILTERS = ("بلا", "SMA50", "SMA200", "إغلاق علوي")
EXITS = ("SW_A", "SW_B", "SW_C")


def run_symbol(sym, df, cfg):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    n = len(df); idx = df.index
    sma50 = df.close.rolling(50).mean().values
    sma200 = df.close.rolling(200).mean().values
    turn = (df.close * df.volume).rolling(20).mean().values
    base = [i for i in range(201, n - 2) if l[i] < l[i - 1] and c[i] > l[i - 1]
            and not np.isnan(turn[i]) and turn[i] >= cfg.min_turnover]
    trades = []
    for fname in FILTERS:
        for ex in EXITS:
            free = 0
            for i in base:
                if i < free: continue
                if fname == "SMA50" and not c[i] > sma50[i]: continue
                if fname == "SMA200" and not c[i] > sma200[i]: continue
                if fname == "إغلاق علوي" and not (h[i] > l[i] and (c[i] - l[i]) / (h[i] - l[i]) >= 0.5): continue
                entry, stop = o[i + 1], T.round_down(l[i])
                if entry <= stop: continue
                risk = entry - stop
                if risk / entry < 0.01 or risk / entry > 0.08: continue
                if ex == "SW_A":
                    tgt, mh = h[i - 1], 5
                    if tgt <= entry: continue
                elif ex == "SW_B":
                    tgt, mh = entry + 2 * risk, 10
                else:
                    tgt, mh = None, 5
                r = None; j = i + 1; jx = None
                while j < n:
                    if l[j] <= stop: e, jx = min(stop, o[j]), j; r = e; break
                    if tgt is not None and h[j] >= tgt: e, jx = max(tgt, o[j]), j; r = e; break
                    if j - (i + 1) + 1 >= mh: e, jx = c[j], j; r = e; break
                    j += 1
                if r is None: break
                rr = (r * (1 - COST) - entry * (1 + COST)) / risk
                trades.append(dict(combo=f"{fname}|{ex}", sym=sym, date=idx[i], r=rr, ret=(r * (1 - COST) / (entry * (1 + COST)) - 1) * 100, days=jx - i))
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
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}")
    allt = []
    for sym, df in data.items():
        allt += run_symbol(sym, df, cfg)
    tr = pd.DataFrame(allt)
    tr["year"] = pd.to_datetime(tr.date).dt.year
    rows = []
    for fname in FILTERS:
        for ex in EXITS:
            cn = f"{fname}|{ex}"
            g = tr[tr.combo == cn]
            row = dict(combo=cn)
            for scope, gg in (("الكل", g), ("حتى2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
                st = B.stats(gg.r)
                row[scope] = f"n={st['n']} PF={st['PF']} avgR={st['avgR']}"
            row["متوسط%"] = round(g.ret.mean(), 2)
            row["أيام"] = round(g.days.mean(), 1)
            rows.append(row)
    pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 60)
    print(pd.DataFrame(rows).to_string(index=False))
    yr = {}
    for (cn, y), g in tr.groupby(["combo", "year"]):
        yr.setdefault(cn, {})[y] = f"{B.stats(g.r)['PF']}({len(g)})"
    print("\nPF(n) حسب السنة")
    print(pd.DataFrame(yr).T.to_string())


if __name__ == "__main__":
    main()
