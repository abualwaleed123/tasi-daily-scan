#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
هل يفيد المؤشر كفلتر رفض على إشارات الأساس (اختراق 20 يوم + حجم)؟ القواعد مثبتة قبل رؤية النتائج:
  ف1) رفض الصفقة إذا وُجدت نقطة عودة لإطار سلبي (يومي/أسبوعي/شهري) فوق السعر وعلى بعد <= 1R (R = إغلاق - وقف)
  ف2) السوق: متوسط الأسهم المتساوي فوق SMA50 فقط
  ف1+ف2) الاثنان معًا
  محجوبة) الصفقات التي رفضها ف1 (لمعرفة هل هي أسوأ فعلًا)
الخروج للجميع: خروج الأساس (إغلاق تحت SMA20 أو الوقف أو 40 شمعة).
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_early as E
import backtest_strategies as B
import tasi_scanner as T
import triple_power as TP

BASE = "اختراق 20 يوم + حجم (الأساس)"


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
    ap.add_argument("--rmult", type=float, default=1.0)
    ap.add_argument("--out", default="veto_trades.csv")
    cfg = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}   سقف الوقف: {cfg.max_stop_pct}%   عتبة المقاومة: {cfg.rmult}R")
    closes = pd.DataFrame({k: v["close"] for k, v in data.items()})
    ew = (1 + closes.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
    mk_ok = ew > ew.rolling(50).mean()
    rows = []
    for sym, df in data.items():
        d, strat = B.build(df, cfg)
        setup, stop_s, ex = strat[BASE]
        st = TP.triple_state(df)
        c = d.close
        risk = (c - stop_s).clip(lower=0)
        block = pd.Series(False, index=d.index)
        for tag in ("d", "w", "m"):
            lv = st[f"{tag}_level"]
            neg = ~st[f"{tag}_pos"].astype(bool)
            block |= neg & (lv > c) & (lv <= c + cfg.rmult * risk)
        mk = mk_ok.reindex(d.index).fillna(False)
        sets = {
            "الأساس": setup,
            "ف1 رفض تحت المقاومة": setup & ~block,
            "ف2 سوق فوق SMA50": setup & mk,
            "ف1+ف2": setup & ~block & mk,
            "محجوبة بـف1": setup & block,
        }
        for name, s in sets.items():
            for t in E.simulate(sym, d, s, stop_s, ex, cfg):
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
