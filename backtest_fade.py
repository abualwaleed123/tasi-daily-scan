#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار نسخة يومية من "عكس أطراف نطاق القيمة": VWAP متحرك 20 يومًا ونطاقان (±k انحراف معياري للإغلاق).
شراء فقط (لا بيع على المكشوف). الإشارة: قاع الشمعة يخترق النطاق السفلي بظل سفلي طويل ثم يغلق داخله،
وبلا إغلاق خارج النطاقين في آخر 5 أيام (تأكيد التذبذب داخل النطاقين). الدخول افتتاح اليوم التالي،
الوقف تحت قاع الشمعة، الهدف: إغلاق فوق VWAP (خروج افتتاح اليوم التالي) أو 15 يومًا.
القواعد مثبتة قبل رؤية النتائج.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_early as E
import backtest_strategies as B
import tasi_scanner as T


def build_fade(d, cfg):
    c, h, l, o, v = d.close, d.high, d.low, d.open, d.volume
    atr = d.atr
    vw = (c * v).rolling(20).sum() / v.rolling(20).sum()
    sd = c.rolling(20).std()
    turn_ok = d.turn > cfg.min_turnover
    rng = (h - l).replace(0, np.nan)
    lw = (np.minimum(o, c) - l) / rng
    out = {}
    for k in (1.5, 2.0):
        lo = vw - k * sd
        up = vw + k * sd
        inside5 = ((c >= lo) & (c <= up)).shift(1).rolling(5).sum() == 5
        sig = (l < lo) & (c > lo) & (lw >= 0.5) & (c > o) & inside5 & turn_ok
        stop = (l - 0.2 * atr).combine(c - 1.0 * atr, min)
        out[f"رفض النطاق السفلي k={k} (هدف VWAP)"] = (sig, stop, ("above", vw, 15))
        sig2 = sig & (d.close > d.sma200)
        out[f"رفض النطاق السفلي k={k} فوق SMA200"] = (sig2, stop, ("above", vw, 15))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--period", default="10y")
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--max-stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.01)
    ap.add_argument("--min-bars", type=int, default=300)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--out", default="fade_trades.csv")
    cfg = ap.parse_args(argv)
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}")
    tr_all = []
    for sym, df in data.items():
        d = T.prepare(df, cfg)
        for name, (setup, stop_s, ex) in build_fade(d, cfg).items():
            for t in E.simulate(sym, d, setup, stop_s, ex, cfg):
                tr_all.append(dict(strategy=name, **t))
    tr = pd.DataFrame(tr_all)
    if tr.empty:
        print("لا صفقات")
        return 0
    tr["year"] = pd.to_datetime(tr.date).dt.year
    rows = []
    for name, g in tr.groupby("strategy"):
        rows.append(dict(strategy=name, scope="الكل", **B.stats(g.r)))
        rows.append(dict(strategy=name, scope="حتى 2022", **B.stats(g[g.year <= 2022].r)))
        rows.append(dict(strategy=name, scope="2023+", **B.stats(g[g.year >= 2023].r)))
        rows.append(dict(strategy=name, scope="2025-2026", **B.stats(g[g.year >= 2025].r)))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nPF حسب السنة")
    yr = {}
    for (name, y), g in tr.groupby(["strategy", "year"]):
        yr.setdefault(name, {})[y] = B.stats(g.r)["PF"]
    print(pd.DataFrame(yr).T.to_string())
    print("\nمتوسط أيام الاحتفاظ:", tr.groupby("strategy").bars.mean().round(1).to_dict())
    print("أكبر/أصغر R:", tr.groupby("strategy").r.agg(["max", "min"]).round(1).to_dict())
    tr.to_csv(cfg.out, index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
