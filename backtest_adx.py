#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار فلتر "نظام التذبذب" (ADX وكفاءة الاتجاه) على استراتيجياتنا الثلاث.
العتبات ثُبّتت قبل رؤية أي نتيجة ولا تُضبط: ADX(14) >= 20، وكفاءة كاوفمان (20 يومًا) >= 0.30.
المقارنة: نفس الصفقات بلا فلتر مقابل مع الفلتر. تقسيم: تدريب حتى 2022، حكم 2023 فما بعد.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_early as E
import backtest_strategies as B
import tasi_scanner as T

ADX_MIN = 20.0
ER_MIN = 0.30
KEEP = ("اختراق 20 يوم + حجم (الأساس)", "اختراق 55 يوم (اتجاه طويل)", "تصحيح داخل اتجاه صاعد")


def adx14(d):
    h, l, c = d.high, d.low, d.close
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    a = 1 / 14
    atr = tr.ewm(alpha=a, adjust=False, min_periods=14).mean()
    pdi = 100 * pdm.ewm(alpha=a, adjust=False, min_periods=14).mean() / atr
    mdi = 100 * mdm.ewm(alpha=a, adjust=False, min_periods=14).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=a, adjust=False, min_periods=14).mean()


def efficiency(c, n=20):
    return (c - c.shift(n)).abs() / c.diff().abs().rolling(n).sum().replace(0, np.nan)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--period", default="10y")
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--max-stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.01)
    ap.add_argument("--min-bars", type=int, default=300)
    ap.add_argument("--out", default="adx_trades.csv")
    cfg = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}   سقف الوقف: {cfg.max_stop_pct}%   ADX>={ADX_MIN}  ER>={ER_MIN}")
    closes = pd.DataFrame({k: v["close"] for k, v in data.items()})
    ew = (1 + closes.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
    reg = pd.DataFrame({"m50": ew > ew.rolling(50).mean()})

    rows = []
    for sym, df in data.items():
        d, strat = B.build(df, cfg)
        a, er = adx14(d), efficiency(d.close)
        variants = {"بلا فلتر": pd.Series(True, index=d.index), "ADX": a >= ADX_MIN, "كفاءة": er >= ER_MIN,
                    "ADX + كفاءة": (a >= ADX_MIN) & (er >= ER_MIN)}
        for name, (setup, stop_s, ex) in strat.items():
            if name not in KEEP:
                continue
            for vname, f in variants.items():
                for t in E.simulate(sym, d, setup & f.fillna(False), stop_s, ex, cfg):
                    rows.append(dict(strategy=name, variant=vname, **t))
    tr = pd.DataFrame(rows)
    if tr.empty:
        print("لا صفقات")
        return 0
    tr["year"] = pd.to_datetime(tr.date).dt.year
    tr["period"] = np.where(tr.year >= 2023, "حكم 2023+", "تدريب حتى 2022")
    tr = tr.join(reg, on="date")
    tr["m50"] = tr.m50.map({True: "فوق SMA50", False: "تحت SMA50"})
    st = B.stats
    out = []
    for (name, v), g in tr.groupby(["strategy", "variant"]):
        out.append(dict(strategy=name, variant=v, scope="الكل", **st(g.r)))
        for per, gp in g.groupby("period"):
            out.append(dict(strategy=name, variant=v, scope=per, **st(gp.r)))
        out.append(dict(strategy=name, variant=v, scope="2025-2026", **st(g[g.year >= 2025].r)))
    print("\n=== المقارنة (n, win%, avgR, PF, totR) ===")
    print(pd.DataFrame(out).to_string(index=False))
    print("\n=== منذ 2023 حسب حالة السوق ===")
    rr = []
    for (name, v, m), g in tr[tr.year >= 2023].groupby(["strategy", "variant", "m50"]):
        rr.append(dict(strategy=name, variant=v, market=m, **st(g.r)))
    print(pd.DataFrame(rr).to_string(index=False))
    print("\n=== PF حسب السنة (ADX + كفاءة مقابل بلا فلتر) ===")
    yr = {}
    for (name, v, y), g in tr[tr.variant.isin(["بلا فلتر", "ADX + كفاءة"])].groupby(["strategy", "variant", "year"]):
        yr.setdefault(f"{name} | {v}", {})[y] = st(g.r)["PF"]
    print(pd.DataFrame(yr).T.to_string())
    tr.to_csv(cfg.out, index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
