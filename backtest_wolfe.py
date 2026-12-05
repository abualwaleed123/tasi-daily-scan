#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار موجة وولف الصاعدة (5 نقاط). القواعد مثبتة قبل رؤية النتائج:
  قمة/قاع محوري = أعلى/أدنى قيمة بين 3 شموع على كل جانب (يُعرف بعد 3 شموع، فلا نظر للمستقبل).
  النمط من آخر 5 محاور متبادلة: ق1 (قاع) ، ع2 (قمة) ، ق3 (قاع) ، ع4 (قمة) ، ق5 (قاع):
    ق3 < ق1 ،  ع4 < ع2 وع4 >= ق1 ،  ق5 < ق3 ،  ق5 تحت خط (ق1-ق3) الممتد ،
    المدة من ق1 إلى ق5 بين 15 و60 شمعة ،  ارتفاع (أعلى قمة - ق5)/ق5 >= 4%.
  الإشارة: يوم تأكد ق5 (بعد 3 شموع)، الدخول افتتاح اليوم التالي بشرط ألا يزيد عن إغلاق الإشارة بأكثر من 1%.
  الوقف = ق5 مخفوضًا لأقرب تيك. الهدف = خط (ق1-ع4) الممتد عند ق5+10 شمعات، بشرط أن يكون الهدف >= 3% فوق الدخول.
  و1: الخروج عند الهدف أو الوقف أو 20 شمعة (إغلاق).
  و2: الخروج بإغلاق تحت SMA20 أو الوقف أو 40 شمعة (كالأساس)، بلا هدف.
  حد أدنى للمخاطرة 1% وأقصى حسب السقف. عمولة 0.06% للجهة. سيولة >= حد التداول.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_strategies as B
import tasi_scanner as T

COST = 0.0006
K = 3


def find_patterns(d):
    h, l = d.high.values, d.low.values
    n = len(d)
    piv = []  # (i, type, price)
    for i in range(K, n - K):
        wl, wh = l[i - K:i + K + 1], h[i - K:i + K + 1]
        lo = l[i] == wl.min()
        hi = h[i] == wh.max()
        if lo and not hi:
            piv.append((i, "L", l[i]))
        elif hi and not lo:
            piv.append((i, "H", h[i]))
    out, st = [], []
    for i, t, p in piv:
        if st and st[-1][1] == t:
            if (t == "L" and p < st[-1][2]) or (t == "H" and p > st[-1][2]):
                st[-1] = (i, t, p)
            continue
        st.append((i, t, p))
        if t == "L" and len(st) >= 5:
            (i1, _, p1), (i2, _, p2), (i3, _, p3), (i4, _, p4), (i5, _, p5) = st[-5:]
            if st[-5][1] != "L":
                continue
            if not (p3 < p1 and p4 < p2 and p4 >= p1 and p5 < p3):
                continue
            line13 = p1 + (p3 - p1) * (i5 - i1) / (i3 - i1)
            if not p5 < line13:
                continue
            if not 15 <= i5 - i1 <= 60:
                continue
            if (max(p2, p4) - p5) / p5 < 0.04:
                continue
            slope = (p4 - p1) / (i4 - i1)
            out.append(dict(i5=i5, c=i5 + K, stop=p5, tgt_slope=slope, i1=i1, p1=p1))
    return out


def simulate(sym, d, pats, cfg):
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    sma = d.sma20.values
    turn = d.turn.values
    n = len(d)
    idx = d.index
    res1, res2 = [], []
    busy1 = busy2 = -1
    for p in pats:
        sg = p["c"]
        if sg < 260 or sg + 2 >= n or turn[sg] <= cfg.min_turnover:
            continue
        entry = o[sg + 1]
        if entry > c[sg] * 1.01:
            continue
        stop = T.round_down(p["stop"])
        if entry <= stop or (entry - stop) / entry < 0.01 or (entry - stop) / entry * 100 > cfg.max_stop_pct:
            continue
        risk = entry - stop
        tgt = p["p1"] + p["tgt_slope"] * (p["i5"] + 10 - p["i1"])
        # و1
        if sg + 1 > busy1 and tgt >= entry * 1.03:
            px, j = None, sg + 1
            if l[j] <= stop:
                px = stop
            elif h[j] >= tgt:
                px = max(tgt, o[j]) if o[j] > tgt else tgt
            while px is None and j + 1 < n:
                j += 1
                if l[j] <= stop:
                    px = min(stop, o[j])
                elif h[j] >= tgt:
                    px = max(tgt, o[j])
                elif j - (sg + 1) >= 20:
                    px = c[j]
            if px is not None:
                res1.append(dict(sym=sym, date=idx[sg], r=(px * (1 - COST) - entry * (1 + COST)) / risk))
                busy1 = j
        # و2
        if sg + 1 > busy2:
            px, j = None, sg + 1
            if l[j] <= stop:
                px = stop
            while px is None and j < n - 1:
                j += 1
                if l[j] <= stop:
                    px = min(stop, o[j])
                elif (not np.isnan(sma[j]) and c[j] < sma[j]) or j - (sg + 1) >= 40:
                    px = o[j + 1] if j + 1 < n else c[j]
                    j = min(j + 1, n - 1)
            if px is not None:
                res2.append(dict(sym=sym, date=idx[sg], r=(px * (1 - COST) - entry * (1 + COST)) / risk))
                busy2 = j
    return res1, res2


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
    ap.add_argument("--out", default="wolfe_trades.csv")
    cfg = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}   سقف الوقف: {cfg.max_stop_pct}%")
    rows, npat = [], 0
    for sym, df in data.items():
        d, _ = B.build(df, cfg)
        pats = find_patterns(d)
        npat += len(pats)
        r1, r2 = simulate(sym, d, pats, cfg)
        rows += [dict(mode="و1 هدف الخط/وقف/20", **t) for t in r1]
        rows += [dict(mode="و2 خروج SMA20/وقف/40", **t) for t in r2]
    print(f"أنماط مكتشفة (قبل المرشحات): {npat}")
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
    for m, g in tr.groupby("mode"):
        for lab, sub in (("الكل", g), ("تدريب≤2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
            res.append(dict(mode=m, scope=lab, **robust(sub.r)))
    print(pd.DataFrame(res).to_string(index=False))
    print("\n=== PF حسب السنة ===")
    yr = {}
    for (m, y), g in tr.groupby(["mode", "year"]):
        yr.setdefault(m, {})[y] = pf(g.r.clip(-3, 8))
    print(pd.DataFrame(yr).T.to_string())
    tr.to_csv(cfg.out, index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
