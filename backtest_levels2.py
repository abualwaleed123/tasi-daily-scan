#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار (بعد الفيديوهات 3 و"الماكد"): اختراق المستويات اليومي مع
  (1) نمط الوقف:  A = قاع شمعة الاختراق (الحالي) | B = قاع آخر شمعة خضراء ذات جسم (ثابت) | C = مثل B لكنه يرتفع مع كل شمعة خضراء جديدة
  (2) فلتر الماكد الأسبوعي (12,26,9 على الأسبوعي المكتمل بلا استشراف): بلا | M+ ماكد فوق الإشارة | M++ فوق الإشارة والهستوجرام يرتفع | M- ماكد تحت الإشارة
  (3) فلتر الأسبوعي (القوة الثلاثية): بلا | pos | neg
القواعد: دخول افتتاح اليوم التالي ليوم الاختراق، هدف +2 (قمة الشمعة البيعية + 2×مداها)، عائد/مخاطرة >=1.5، مخاطرة 1-8%،
خروج: الوقف (يفترض أولًا) أو الهدف أو 30 يومًا. تكلفة 0.06% لكل جهة. الشمعة الخضراء ذات الجسم: إغلاق>افتتاح وجسم/مدى>0.5.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_strategies as B
import tasi_scanner as T
import triple_power as TP
from backtest_levels import BODY, SIZE, MAX_HOLD, COST

STOPS = ("A قاع الاختراق", "B قاع آخر خضراء", "C خضراء متصاعد")
MACDS = ("بلا", "M+", "M++", "M-")
WFS = (None, "pos", "neg")


def run_symbol(sym, df, cfg):
    bars = df[["open", "high", "low", "close"]]
    res_d = TP.levels_v2(bars, BODY, SIZE, keep_lv=True)
    wb, _ = TP.resample_complete(df, "W")
    res_w = TP.levels_v2(wb[["open", "high", "low", "close"]], BODY, SIZE, keep_lv=True)
    w_pos = res_w["pos"].reindex(df.index, method="ffill").fillna(False).astype(bool).values
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    macd = ema(wb.close, 12) - ema(wb.close, 26)
    sig = ema(macd, 9)
    hist = macd - sig
    mpos = (macd > sig).reindex(df.index, method="ffill").fillna(False).astype(bool).values
    mrise = (hist > hist.shift(1)).reindex(df.index, method="ffill").fillna(False).astype(bool).values
    mvalid = macd.notna().reindex(df.index, method="ffill").fillna(False).astype(bool).values
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    n = len(df)
    rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        gb = np.where(rng > 0, (c - o) / rng, 0.0)
    green = (c > o) & (gb > 0.5)
    gl = np.full(n, np.nan)
    cur = np.nan
    for k in range(n):
        if green[k]:
            cur = l[k]
        gl[k] = cur
    turn = (df.close * df.volume).rolling(20).mean().values
    pos, flip = res_d["pos"].values, res_d["flip"].values
    lvl, rgs, stp0 = res_d["level"].values, res_d["sell_range"].values, res_d["stop_cur"].values
    idx = df.index
    sigs = [i for i in range(260, n - 2) if flip[i] and pos[i] and not np.isnan(turn[i]) and turn[i] >= cfg.min_turnover]
    trades = []
    for sname in STOPS:
        for mname in MACDS:
            for wf in WFS:
                free = 0
                for i in sigs:
                    if i < free:
                        continue
                    if wf == "pos" and not w_pos[i]:
                        continue
                    if wf == "neg" and w_pos[i]:
                        continue
                    if not mvalid[i]:
                        continue
                    if mname == "M+" and not mpos[i]:
                        continue
                    if mname == "M++" and not (mpos[i] and mrise[i]):
                        continue
                    if mname == "M-" and mpos[i]:
                        continue
                    sv = stp0[i] if sname.startswith("A") else gl[i]
                    if np.isnan(sv) or np.isnan(lvl[i]) or np.isnan(rgs[i]) or rgs[i] <= 0:
                        continue
                    entry, stop = o[i + 1], T.round_down(sv)
                    if entry <= stop:
                        continue
                    risk = entry - stop
                    if risk / entry < 0.01 or risk / entry > 0.08:
                        continue
                    tgt = lvl[i] + 2 * rgs[i]
                    if tgt <= entry or (tgt - entry) / risk < 1.5:
                        continue
                    rr = (tgt - entry) / risk
                    ex = None
                    j = i + 1
                    st = stop
                    while j < n:
                        if l[j] <= st:
                            ex, jx = min(st, o[j]), j
                            break
                        if h[j] >= tgt:
                            ex, jx = max(tgt, o[j]), j
                            break
                        if j - i >= MAX_HOLD:
                            ex, jx = c[j], j
                            break
                        if sname.startswith("C") and green[j] and T.round_down(l[j]) > st:
                            st = T.round_down(l[j])
                        j += 1
                    if ex is None:
                        break
                    r = (ex * (1 - COST) - entry * (1 + COST)) / risk
                    trades.append(dict(stop=sname, macd=mname, wf=str(wf), sym=sym, date=idx[i], r=r, rr=rr))
                    free = jx + 1
    return trades


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--period", default="10y")
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--min-bars", type=int, default=300)
    ap.add_argument("--out", default="levels2_trades.csv")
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
    tr.to_csv(cfg.out, index=False)
    rows = []
    for (s, m, w), g in tr.groupby(["stop", "macd", "wf"]):
        row = dict(stop=s, macd=m, wf=w)
        for scope, gg in (("الكل", g), ("حتى2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
            st = B.stats(gg.r)
            row[scope] = f"n={st['n']} PF={st['PF']} avgR={st['avgR']}"
        rows.append(row)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
