#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار "بصمة المؤسسات": يوم تجميع = حجم >= 2× متوسط 20 يومًا + إغلاق في أعلى 25% من مدى اليوم + شمعة صاعدة + سيولة كافية.
القواعد مثبتة قبل رؤية النتائج:
  ت1) دخول عند أول إغلاق فوق قمة يوم التجميع خلال 10 أيام، الوقف = قاع يوم التجميع
  ت2) ت1 + السعر فوق SMA50
  ت3) ت1 + متوسط السوق فوق SMA50
  ت4) دخول مباشر بعد يوم التجميع (افتتاح اليوم التالي)، الوقف = قاع يوم التجميع
  الأساس) اختراق 20 يومًا بحجم (للمقارنة على نفس العينة)
الخروج للجميع: إغلاق تحت SMA20 أو الوقف أو 40 شمعة. سقف الوقف والعمولة كما في المحرك.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_early as E
import backtest_strategies as B
import tasi_scanner as T

BASE = "اختراق 20 يوم + حجم (الأساس)"
WAIT = 10


def accum_signals(d, vmult=2.0, top=0.25):
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    v, va = d.volume.values, d.vavg20.values
    turn = (d.turn > 1_000_000).values
    n = len(d)
    rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        pos = np.where(rng > 0, (c - l) / rng, 0.0)
    acc = (v >= vmult * va) & (pos >= 1 - top) & (c > o) & turn & ~np.isnan(va)
    brk = np.zeros(n, bool)
    brk_stop = np.full(n, np.nan)
    pend_h = pend_l = np.nan
    age = 0
    for i in range(n):
        if not np.isnan(pend_h):
            age += 1
            if c[i] < pend_l or age > WAIT:
                pend_h = pend_l = np.nan
            elif c[i] > pend_h:
                brk[i] = True
                brk_stop[i] = pend_l
                pend_h = pend_l = np.nan
        if acc[i]:
            pend_h, pend_l, age = h[i], l[i], 0
    idx = d.index
    return (pd.Series(acc, idx), pd.Series(brk, idx), pd.Series(brk_stop, idx), pd.Series(l, idx))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--period", default="10y")
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--max-stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.01)
    ap.add_argument("--min-bars", type=int, default=300)
    ap.add_argument("--out", default="accum_trades.csv")
    cfg = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}   سقف الوقف: {cfg.max_stop_pct}%")
    closes = pd.DataFrame({k: v["close"] for k, v in data.items()})
    ew = (1 + closes.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
    mk_ok = ew > ew.rolling(50).mean()
    rows = []
    for sym, df in data.items():
        d, strat = B.build(df, cfg)
        bs, bstop, bex = strat[BASE]
        acc, brk, bstp, low = accum_signals(d)
        mk = mk_ok.reindex(d.index).fillna(False)
        up50 = d.close > d.sma50
        ex = ("below", d.sma20, 40)
        cases = {
            BASE: (bs, bstop, bex),
            "ت1 تجميع+اختراق قمته": (brk, bstp, ex),
            "ت2 ت1+فوق SMA50": (brk & up50, bstp, ex),
            "ت3 ت1+سوق فوق SMA50": (brk & mk, bstp, ex),
            "ت4 دخول مباشر بعد التجميع": (acc, low, ex),
        }
        for name, (s, stp, e) in cases.items():
            for t in E.simulate(sym, d, s, stp, e, cfg):
                rows.append(dict(strategy=name, **t))
    tr = pd.DataFrame(rows)
    if tr.empty:
        print("لا صفقات")
        return 0
    tr["year"] = pd.to_datetime(tr.date).dt.year

    def pf(x):
        gp, gl = x[x > 0].sum(), -x[x < 0].sum()
        return round(gp / gl, 2) if gl > 0 else np.nan

    def robust(r):
        r = pd.Series(r)
        if len(r) == 0:
            return dict(n=0, win=np.nan, avgR=np.nan, medR=np.nan, PFcap=np.nan)
        cl = r.clip(-3, 8)
        return dict(n=len(r), win=round((r > 0).mean() * 100, 1), avgR=round(cl.mean(), 3),
                    medR=round(r.median(), 3), PFcap=pf(cl))

    print("\n=== نتائج (R مقصوص -3..+8) ===")
    res = []
    for name, g in tr.groupby("strategy"):
        for lab, sub in (("تدريب≤2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
            res.append(dict(strategy=name, scope=lab, **robust(sub.r)))
    print(pd.DataFrame(res).to_string(index=False))
    print("\n=== PF حسب السنة ===")
    yr = {}
    for (name, y), g in tr.groupby(["strategy", "year"]):
        yr.setdefault(name, {})[y] = pf(g.r.clip(-3, 8))
    print(pd.DataFrame(yr).T.to_string())
    tr.to_csv(cfg.out, index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
