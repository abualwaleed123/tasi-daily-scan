#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار "دخول إعادة الاختبار" (فكرة الأوردر بلوك) على انقلاب القوة الرقمية اليومي. القواعد مثبتة قبل رؤية النتائج:
  انقلاب = أول إغلاق يومي فوق قمة آخر شمعة بيعية معتمدة (د/ triple_power).
  مباشر : دخول افتتاح اليوم التالي للانقلاب، الوقف = قاع الشمعة البيعية.
  ب-أ   : أمر شراء عند قمة الشمعة البيعية (إعادة اختبار القمة) خلال 10 أيام، الوقف = قاع الشمعة البيعية.
  ب-ب   : أمر شراء عند منتصف الشمعة البيعية خلال 10 أيام، الوقف = قاع الشمعة البيعية.
  يُلغى الأمر إن أغلق السعر تحت قاع الشمعة أو انتهت 10 أيام. تعبئة الأمر بالسعر أو بالافتتاح إن فتح تحته.
  إذا لمس قاع اليوم الوقف في يوم التعبئة نفسه نحسبها خسارة بالوقف (تحفظ).
الخروج: إغلاق تحت SMA20 (افتتاح التالي) أو الوقف أو 40 شمعة. عمولة 0.06% للجهة. حد أدنى للمخاطرة 1%.
كل نسخة بنسختين: كل الانقلابات، وتوافق 3/3.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_strategies as B
import tasi_scanner as T
import triple_power as TP

COST = 0.0006
WAIT = 10
MAXB = 40


def run_trade(o, h, l, c, sma, start, entry, stop, n):
    """نبدأ من الشمعة start وقد تمت التعبئة بالسعر entry داخلها. يرجع (R, bars, index_exit)."""
    risk = entry - stop
    if l[start] <= stop:
        px, j = stop, start
    else:
        px, j = None, start + 1
        while j < n:
            if l[j] <= stop:
                px = min(stop, o[j])
                break
            if j + 1 < n and ((not np.isnan(sma[j]) and c[j] < sma[j]) or j - start >= MAXB):
                px, j = o[j + 1], j + 1
                break
            j += 1
        if px is None:
            return None
    r = (px * (1 - COST) - entry * (1 + COST)) / risk
    return r, j - start, j


def simulate(sym, d, setup, lvl, rg, slow, cfg, mode):
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    sma = d.sma20.values
    st = setup.fillna(False).values
    LV, RG, SL = lvl.values, rg.values, slow.values
    n = len(d)
    idx = d.index
    out = []
    i = 260
    while i < n - 2:
        if not st[i] or np.isnan(LV[i]) or np.isnan(SL[i]) or np.isnan(RG[i]):
            i += 1
            continue
        stop = T.round_down(SL[i])
        if mode == "مباشر":
            entry, start = o[i + 1], i + 1
        else:
            P = LV[i] if mode == "ب-أ" else SL[i] + RG[i] / 2
            P = T.round_up(P)
            entry = start = None
            for j in range(i + 1, min(n, i + 1 + WAIT)):
                if c[j] < stop:
                    break
                if l[j] <= P:
                    entry = o[j] if o[j] <= P else P
                    start = j
                    break
        if entry is None or entry <= stop or (entry - stop) / entry < 0.01 or (entry - stop) / entry * 100 > cfg.max_stop_pct:
            i += 1
            continue
        res = run_trade(o, h, l, c, sma, start, entry, stop, n)
        if res is None:
            break
        r, bars, j = res
        out.append(dict(sym=sym, date=idx[i], r=r, bars=bars))
        i = j
    return out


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
    ap.add_argument("--out", default="ob_trades.csv")
    cfg = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}   سقف الوقف: {cfg.max_stop_pct}%")
    rows = []
    for sym, df in data.items():
        d, _ = B.build(df, cfg)
        st = TP.triple_state(df)
        turn_ok = d.turn > cfg.min_turnover
        flip = st.d_flip & turn_ok
        for tag, setup in (("كل الانقلابات", flip), ("توافق 3/3", flip & (st.agree_pos == 3))):
            for mode in ("مباشر", "ب-أ", "ب-ب"):
                for t in simulate(sym, d, setup, st.d_level, st.d_sell_range, st.d_sell_low, cfg, mode):
                    rows.append(dict(set=tag, mode=mode, **t))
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
    for (s, m), g in tr.groupby(["set", "mode"]):
        for lab, sub in (("تدريب≤2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
            res.append(dict(set=s, mode=m, scope=lab, **robust(sub.r)))
    print(pd.DataFrame(res).to_string(index=False))
    print("\n=== PF حسب السنة ===")
    yr = {}
    for (s, m, y), g in tr.groupby(["set", "mode", "year"]):
        yr.setdefault(f"{s}|{m}", {})[y] = pf(g.r.clip(-3, 8))
    print(pd.DataFrame(yr).T.to_string())
    tr.to_csv(cfg.out, index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
