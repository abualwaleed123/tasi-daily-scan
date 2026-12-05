#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار خطة الخروج المتدرج للقوة الرقمية: أهداف = نقطة العودة + n × مدى الشمعة البيعية (n=1..3)، والوقف = قاع شمعة الاختراق.
نفس إشارات الدخول في backtest_triple.py. قواعد الخروج مثبتة قبل رؤية النتائج:
  أ) ثلث عند كل هدف، الوقف ثابت
  ب) ثلث عند كل هدف، ويُرفع الوقف إلى سعر الدخول بعد الهدف الأول
  ج) خروج كامل عند الهدف الأول
  د) ثلث عند كل هدف مع وقف ثابت وخروج الباقي إن أغلق تحت SMA20 (بعد الهدف الأول فقط)
  مرجع) خروج الأساس (إغلاق تحت SMA20 أو الوقف أو 40 شمعة)
الوقف يُفحص قبل الهدف في الشمعة نفسها (تحفظ). أقصى مدة 60 شمعة ثم خروج بافتتاح التالية.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_early as E
import backtest_strategies as B
import tasi_scanner as T
import triple_power as TP

COST = 0.0006
MAXB = 60


def sim_scale(sym, d, setup, stop_s, lvl_s, rng_s, cfg, mode):
    n = len(d)
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    sma20 = d.sma20.values
    st = setup.fillna(False).values
    stv, lv, rg = stop_s.values, lvl_s.values, rng_s.values
    idx = d.index
    out = []
    i = 260
    while i < n - 2:
        if not st[i] or np.isnan(stv[i]) or np.isnan(lv[i]) or np.isnan(rg[i]):
            i += 1
            continue
        cap = T.round_up(c[i] * (1 + cfg.slip))
        stop0 = T.round_down(stv[i])
        if stop0 >= cap or (cap - stop0) / cap * 100 > cfg.max_stop_pct or o[i + 1] > cap:
            i += 1
            continue
        entry = o[i + 1]
        if entry <= stop0 or (entry - stop0) / entry < 0.01:
            i += 1
            continue
        tg = [lv[i] + k * rg[i] for k in (1, 2, 3)]
        if tg[0] <= entry:
            i += 1
            continue
        risk = entry - stop0
        stop = stop0
        w = [1 / 3, 1 / 3, 1 / 3] if mode != "C" else [1.0, 0, 0]
        rem = 1.0
        proceeds = 0.0
        hit = [False, False, False]
        last_j = None
        j = i + 1
        pending_be = False
        while j < n:
            if pending_be:
                stop = max(stop, entry)
                pending_be = False
            if l[j] <= stop:
                px = min(stop, o[j])
                proceeds += rem * px * (1 - COST)
                rem = 0
                last_j = j
                break
            for k in range(3):
                if not hit[k] and w[k] > 0 and h[j] >= tg[k]:
                    px = max(tg[k], o[j])
                    proceeds += w[k] * px * (1 - COST)
                    rem -= w[k]
                    hit[k] = True
                    if k == 0 and mode == "B":
                        pending_be = True
            if rem <= 1e-9:
                rem = 0
                last_j = j
                break
            smabreak = mode == "D" and hit[0] and not np.isnan(sma20[j]) and c[j] < sma20[j]
            if j + 1 < n and (j - i >= MAXB or smabreak):
                proceeds += rem * o[j + 1] * (1 - COST)
                rem = 0
                last_j = j + 1
                break
            j += 1
        if rem > 0:
            break
        r = (proceeds - entry * (1 + COST)) / risk
        out.append(dict(sym=sym, date=idx[i], r=r, bars=last_j - i, t1=hit[0], t2=hit[1], t3=hit[2]))
        i = last_j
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
    ap.add_argument("--out", default="scale_trades.csv")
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
        dflip = st.d_flip & turn_ok
        wflip = st.w_flip & turn_ok
        sigs = {
            "ي-انقلاب": (dflip, d.low, st.d_level, st.d_sell_range),
            "ي-انقلاب 2/3": (dflip & (st.agree_pos >= 2), d.low, st.d_level, st.d_sell_range),
            "ي-انقلاب 3/3": (dflip & (st.agree_pos == 3), d.low, st.d_level, st.d_sell_range),
            "أ-انقلاب": (wflip, st.w_brk_low, st.w_level, st.w_sell_range),
            "أ-انقلاب+شهري": (wflip & st.m_pos, st.w_brk_low, st.w_level, st.w_sell_range),
        }
        for name, (setup, stop_s, lvl, rg) in sigs.items():
            for mode in ("A", "B", "C", "D"):
                for t in sim_scale(sym, d, setup, stop_s, lvl, rg, cfg, mode):
                    rows.append(dict(signal=name, exit=mode, **t))
            for t in E.simulate(sym, d, setup, stop_s, ("below", d.sma20, 40), cfg):
                rows.append(dict(signal=name, exit="مرجع", **t, t1=False, t2=False, t3=False))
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

    print("\n=== نتائج (R مقصوص -3..+8) حسب الإشارة والخروج ===")
    res = []
    for (sg, ex), g in tr.groupby(["signal", "exit"]):
        for lab, sub in (("تدريب≤2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
            res.append(dict(signal=sg, exit=ex, scope=lab, **robust(sub.r)))
    print(pd.DataFrame(res).to_string(index=False))
    print("\n=== نسبة بلوغ الأهداف (2023+، كل صفقات الخروج أ) ===")
    s = tr[(tr.exit == "A") & (tr.year >= 2023)].groupby("signal")[["t1", "t2", "t3"]].mean().mul(100).round(1)
    print(s.to_string())
    tr.to_csv(cfg.out, index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
