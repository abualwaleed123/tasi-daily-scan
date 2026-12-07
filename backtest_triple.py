#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار تاريخي لنسخة "القوة الرقمية الثلاثية" المستنتجة (triple_power.py) مقابل الأساس (اختراق 20 يوم).
القواعد مثبتة قبل رؤية النتائج، وبدون ضبط معاملات على نتائج الاختبار.
الإشارات:
  ي-انقلاب      : أول إغلاق يومي فوق نقطة العودة اليومية (وقف = قاع يوم الاختراق)
  ي-انقلاب 2/3  : نفسه + إطار آخر على الأقل إيجابي
  ي-انقلاب 3/3  : نفسه + الأسبوعي والشهري إيجابيان
  أ-انقلاب      : أول إغلاق أسبوعي فوق نقطة العودة الأسبوعية (وقف = قاع أسبوع الاختراق)، دخول افتتاح اليوم التالي
  أ-انقلاب+شهري: نفسه + الشهري إيجابي
  الأساس+توافق≥2 / 3/3: اختراق 20 يوم + حجم بشرط توافق الأطر (لمعرفة هل الفلتر يحسّن الأساس)
الخروج للجميع: إغلاق تحت SMA20 أو الوقف أو 40 شمعة. نفس المحرك والعمولة (0.06%) وسقف الوقف.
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


def build_triple(d, cfg):
    st = TP.triple_state(d, model=getattr(cfg, "model", "v1"))
    turn_ok = d.turn > cfg.min_turnover
    out = {}
    exit_spec = ("below", d.sma20, 40)
    dflip = st.d_flip & turn_ok
    out["ي-انقلاب"] = (dflip, d.low, exit_spec)
    out["ي-انقلاب 2/3"] = (dflip & (st.agree_pos >= 2), d.low, exit_spec)
    out["ي-انقلاب 3/3"] = (dflip & (st.agree_pos == 3), d.low, exit_spec)
    wflip = st.w_flip & turn_ok
    out["أ-انقلاب"] = (wflip, st.w_brk_low, exit_spec)
    out["أ-انقلاب+شهري"] = (wflip & st.m_pos, st.w_brk_low, exit_spec)
    if "d_ext" in st:
        dext = st.d_ext & turn_ok
        out["ي-امتداد"] = (dext, d.low, exit_spec)
        out["ي-امتداد 2/3"] = (dext & (st.agree_pos >= 2), d.low, exit_spec)
    return out, st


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
    ap.add_argument("--out", default="triple_trades.csv")
    ap.add_argument("--model", default="v1", choices=["v1", "v2"])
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
    reg = pd.DataFrame({"m50": ew > ew.rolling(50).mean(), "m200": ew > ew.rolling(200).mean()})

    all_tr = []
    for sym, df in data.items():
        d, strat = B.build(df, cfg)
        base_setup, base_stop, base_exit = strat[BASE]
        trip, st = build_triple(d, cfg)
        cand = {BASE: (base_setup, base_stop, base_exit)}
        cand["الأساس+توافق≥2"] = (base_setup & (st.agree_pos >= 2), base_stop, base_exit)
        cand["الأساس+توافق 3/3"] = (base_setup & (st.agree_pos == 3), base_stop, base_exit)
        for k, (setup, stop_s, ex) in trip.items():
            cand[k] = (setup, stop_s, ex)
        for name, (setup, stop_s, ex) in cand.items():
            for t in E.simulate(sym, d, setup, stop_s, ex, cfg):
                all_tr.append(dict(strategy=name, **t))
    tr = pd.DataFrame(all_tr)
    if tr.empty:
        print("لا صفقات")
        return 0
    tr["year"] = pd.to_datetime(tr.date).dt.year
    tr["period"] = np.where(tr.year >= 2023, "حكم 2023+", "تدريب حتى 2022")
    tr = tr.join(reg, on="date")
    tr["m50"] = tr.m50.map({True: "فوق SMA50", False: "تحت SMA50"})
    st_ = B.stats
    rows = []
    for name, g in tr.groupby("strategy"):
        rows.append(dict(strategy=name, scope="الكل", **st_(g.r)))
        for per, gp in g.groupby("period"):
            rows.append(dict(strategy=name, scope=per, **st_(gp.r)))
        rows.append(dict(strategy=name, scope="2025-2026", **st_(g[g.year >= 2025].r)))
    print("\n=== المقارنة (n=عدد الصفقات, win=% الرابحة, avgR, PF, totR) ===")
    print(pd.DataFrame(rows).to_string(index=False))
    def robust(r):
        r = pd.Series(r)
        if len(r) == 0:
            return dict(n=0, medR=np.nan, PFcap=np.nan, PFex=np.nan)
        cl = r.clip(-3, 8)
        def pf(x):
            gp, gl = x[x > 0].sum(), -x[x < 0].sum()
            return round(gp / gl, 2) if gl > 0 else np.nan
        k = max(1, int(len(r) * 0.01))
        ex = r.sort_values().iloc[:-k]
        return dict(n=len(r), medR=round(r.median(), 3), PFcap=pf(cl), PFex=pf(ex))
    print("\n=== مقاييس متينة (R مقصوص عند -3..+8 وPF بدون أعلى 1% من الصفقات) ===")
    rows = []
    for name, g in tr.groupby("strategy"):
        for lab, sub in (("تدريب", g[g.year <= 2022]), ("حكم 2023+", g[g.year >= 2023]), ("2025-2026", g[g.year >= 2025])):
            rows.append(dict(strategy=name, scope=lab, **robust(sub.r)))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== PF حسب السنة ===")
    yr = {}
    for (name, y), g in tr.groupby(["strategy", "year"]):
        yr.setdefault(name, {})[y] = st_(g.r)["PF"]
    print(pd.DataFrame(yr).T.to_string())
    print("\n=== منذ 2023: حسب حالة السوق (متوسط الأسهم مقابل SMA50) ===")
    rows = []
    for (name, m), g in tr[tr.year >= 2023].groupby(["strategy", "m50"]):
        rows.append(dict(strategy=name, market=m, **st_(g.r)))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== منذ 2023: متوسط أيام الاحتفاظ ===")
    print(tr[tr.year >= 2023].groupby("strategy").bars.mean().round(1).to_string())
    print("\n=== أكبر/أصغر R (للتأكد من غياب الشواذ) ===")
    print(tr.groupby("strategy").r.agg(["max", "min"]).round(1).to_string())
    tr.to_csv(cfg.out, index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
