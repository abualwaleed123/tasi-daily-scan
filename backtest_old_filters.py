#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
هل تحسّن شروط «اختراق المستويات» الاستراتيجية القديمة؟ (اختراق 20 يومًا + حجم + فوق SMA50)
نفس محرك backtest_strategies.py تمامًا (وقف min(قاع 10 أيام, إغلاق-1.5ATR)، خروج إغلاق تحت SMA20 أو 40 شمعة،
تكلفة 0.06%) ونضيف فلاتر على إشارة الدخول فقط (قبل الاختبار):
  W   : الأسبوعي إيجابي (levels_v2 على أسابيع مكتملة)
  D   : اليومي إيجابي في نموذج المستويات
  WD  : الاثنان
  WDR : WD + (هدف +2 اليومي - الإغلاق) / (الإغلاق - الوقف) >= 1.5   (أي: ليس متأخرًا عن أهداف المستوى)
  WR  : W + نفس شرط العائد/المخاطرة (بوجود إطار يومي إيجابي)
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_strategies as B
import tasi_scanner as T
import triple_power as TP

BASE = "اختراق 20 يوم + حجم (الأساس)"
COLS = ["open", "high", "low", "close"]


def filters(df, d, stop_s):
    rd = TP.levels_v2(df[COLS], 0.5, 0.01, keep_lv=True)
    d_pos = pd.Series(rd["pos"].values, index=df.index)
    wb, _ = TP.resample_complete(df, "W")
    rw = TP.levels_v2(wb[COLS], 0.5, 0.01, keep_lv=True)
    w_pos = rw["pos"].reindex(df.index, method="ffill").fillna(False).astype(bool)
    lv = pd.Series(rd["level"].values, index=df.index)
    rg = pd.Series(rd["sell_range"].values, index=df.index)
    risk = df.close - stop_s
    room = ((lv + 2 * rg) - df.close) / risk.replace(0, np.nan)
    r15 = (room >= 1.5) & d_pos
    return {"W": w_pos, "D": d_pos, "WD": w_pos & d_pos, "WDR": w_pos & d_pos & r15, "WR": w_pos & r15}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--period", default="10y")
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--max-stop-pct", type=float, default=12.0)
    ap.add_argument("--slip", type=float, default=0.01)
    ap.add_argument("--min-bars", type=int, default=300)
    ap.add_argument("--out", default="old_filters_trades.csv")
    cfg = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}")
    all_tr = []
    for sym, df in data.items():
        d, strat = B.build(df, cfg)
        setup, stop_s, ex = strat[BASE]
        fl = filters(df, d, stop_s)
        variants = {"أساس (بلا فلتر)": setup}
        names = {"W": "أسبوعي إيجابي", "D": "يومي إيجابي (مستويات)", "WD": "أسبوعي+يومي إيجابيان",
                 "WDR": "أسبوعي+يومي + عائد/مخاطرة>=1.5 لهدف +2", "WR": "أسبوعي + عائد/مخاطرة>=1.5"}
        for k, m in fl.items():
            variants[names[k]] = setup & m
        for name, st in variants.items():
            for t in B.simulate(sym, d, st, stop_s, ex, cfg):
                all_tr.append(dict(variant=name, **t))
    tr = pd.DataFrame(all_tr)
    if tr.empty:
        print("لا صفقات")
        return 0
    tr.to_csv(cfg.out, index=False)
    tr["year"] = pd.to_datetime(tr.date).dt.year
    rows = []
    for name, g in tr.groupby("variant", sort=False):
        for scope, gg in (("الكل", g), ("قبل 2023", g[g.year < 2023]), ("2023+", g[g.year >= 2023]),
                          ("2025-2026", g[g.year >= 2025])):
            rows.append(dict(variant=name, scope=scope, **B.stats(gg.r)))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nPF حسب السنة")
    yr = {}
    for (name, y), g in tr.groupby(["variant", "year"]):
        yr.setdefault(name, {})[y] = B.stats(g.r)["PF"]
    print(pd.DataFrame(yr).T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
