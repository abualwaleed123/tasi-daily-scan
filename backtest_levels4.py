#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار ربحية قواعد TDP 0.55 الجديدة (9 ديسمبر) على اختراق المستويات اليومي (V4: أسبوعي إيجابي، هدف +2، عائد/مخاطرة>=1.5، مخاطرة 1-8%، دخول افتتاح اليوم التالي، 30 يومًا، تكلفة 0.06%).
القواعد الجديدة (levels_v5): لا حد حجم، آخر شمعة بيعية تحل محل العودة، الإطار يسقط بإغلاق تحت قاع آخر شمعة خضراء ذات جسم (>=0.55).
المتغيرات:
  OLD   : v2k القديم (حد حجم 1%) + وقف شمعة الاختراق  (خط الأساس)
  NEW-A : v5 يوميًا وأسبوعيًا + وقف شمعة الاختراق
  NEW-B : v5 + وقف المدرسة (قاع آخر شمعة خضراء ذات جسم عند الانقلاب)
  NEW-C : v5 يوميًا + أسبوعي قديم + وقف شمعة الاختراق
  NEW-D : v5 بحد حجم 1% + وقف شمعة الاختراق (لعزل أثر الحجم)
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_strategies as B
import tasi_scanner as T
import triple_power as TP
from backtest_levels import BODY, SIZE, MAX_HOLD, COST


def levels_v5(bars, body_min=0.55, size_min=0.0):
    o, h, l, c = bars.open.values, bars.high.values, bars.low.values, bars.close.values
    n = len(bars); rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        body = np.where(rng > 0, (o - c) / rng, 0.0)
        gbody = np.where(rng > 0, (c - o) / rng, 0.0)
    appr = (c < o) & (rng > 0) & (body >= body_min) & (rng >= size_min * c)
    green = (c > o) & (rng > 0) & (gbody >= body_min)
    nan = np.nan
    level = np.full(n, nan); srng = np.full(n, nan); sch = np.full(n, nan)
    pos = np.zeros(n, bool); flip = np.zeros(n, bool)
    p = False; gl = nan; lv = rg = nan; stp = nan
    for k in range(n):
        if green[k]: gl = l[k]
        if p:
            if c[k] < stp:
                p = False; stp = nan
                if appr[k]: lv, rg = h[k], rng[k]
            else:
                if green[k]: stp = l[k]
                if appr[k]: lv, rg = h[k], rng[k]
        else:
            if appr[k]:
                lv, rg = h[k], rng[k]
            elif not np.isnan(lv) and c[k] > lv:
                p = True; flip[k] = True
                stp = gl if not np.isnan(gl) else l[k]
                sch[k] = stp
        level[k] = lv; srng[k] = rg; pos[k] = p
    return pd.DataFrame({"level": level, "sell_range": srng, "sch_stop": sch, "pos": pos, "flip": flip,
                         "brk_low": np.where(flip, l, nan)}, index=bars.index)


def simulate(df, sig_idx, lvl, rgs, stops, cfg_turn, tag, sym, trades):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    n = len(df); idx = df.index
    free = 0
    for i in sig_idx:
        if i < free: continue
        if np.isnan(stops[i]) or np.isnan(lvl[i]) or np.isnan(rgs[i]) or rgs[i] <= 0: continue
        entry, stop = o[i + 1], T.round_down(stops[i])
        if entry <= stop: continue
        risk = entry - stop
        if risk / entry < 0.01 or risk / entry > 0.08: continue
        tgt = lvl[i] + 2 * rgs[i]
        if tgt <= entry or (tgt - entry) / risk < 1.5: continue
        ex = None; j = i + 1
        while j < n:
            if l[j] <= stop: ex, jx = min(stop, o[j]), j; break
            if h[j] >= tgt: ex, jx = max(tgt, o[j]), j; break
            if j - i >= MAX_HOLD: ex, jx = c[j], j; break
            j += 1
        if ex is None: break
        r = (ex * (1 - COST) - entry * (1 + COST)) / risk
        trades.append(dict(combo=tag, sym=sym, date=idx[i], r=r))
        free = jx + 1


def run_symbol(sym, df, cfg):
    bars = df[["open", "high", "low", "close"]]
    idx = df.index
    wb, _ = TP.resample_complete(df, "W")
    wbars = wb[["open", "high", "low", "close"]]
    turn = (df.close * df.volume).rolling(20).mean().values
    n = len(df)
    old_d = TP.levels_v2(bars, BODY, SIZE, keep_lv=True)
    old_w = TP.levels_v2(wbars, BODY, SIZE, keep_lv=True)
    new_d = levels_v5(bars); new_w = levels_v5(wbars)
    new1_d = levels_v5(bars, 0.55, 0.01); new1_w = levels_v5(wbars, 0.55, 0.01)
    wpos = lambda r: r["pos"].reindex(idx, method="ffill").fillna(False).astype(bool).values
    trades = []
    def sigs(res, wp):
        pos, flip = res["pos"].values, res["flip"].values
        return [i for i in range(260, n - 2) if flip[i] and pos[i] and wp[i] and not np.isnan(turn[i]) and turn[i] >= cfg.min_turnover]
    # OLD
    simulate(df, sigs(old_d, wpos(old_w)), old_d["level"].values, old_d["sell_range"].values, old_d["stop_cur"].values, 0, "OLD", sym, trades)
    # NEW-A / B / C
    s = sigs(new_d, wpos(new_w))
    simulate(df, s, new_d["level"].values, new_d["sell_range"].values, new_d["brk_low"].values, 0, "NEW-A", sym, trades)
    simulate(df, s, new_d["level"].values, new_d["sell_range"].values, new_d["sch_stop"].values, 0, "NEW-B", sym, trades)
    s = sigs(new_d, wpos(old_w))
    simulate(df, s, new_d["level"].values, new_d["sell_range"].values, new_d["brk_low"].values, 0, "NEW-C", sym, trades)
    s = sigs(new1_d, wpos(new1_w))
    simulate(df, s, new1_d["level"].values, new1_d["sell_range"].values, new1_d["brk_low"].values, 0, "NEW-D", sym, trades)
    return trades


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--period", default="10y")
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--min-bars", type=int, default=300)
    cfg = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.fetch_yahoo(tickers, period=cfg.period)
    data = {k_: v for k_, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}")
    allt = []
    for sym, df in data.items():
        allt += run_symbol(sym, df, cfg)
    tr = pd.DataFrame(allt)
    tr["year"] = pd.to_datetime(tr.date).dt.year
    rows = []
    for cname in ("OLD", "NEW-A", "NEW-B", "NEW-C", "NEW-D"):
        g = tr[tr.combo == cname]
        row = dict(combo=cname)
        for scope, gg in (("الكل", g), ("حتى2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
            st = B.stats(gg.r)
            row[scope] = f"n={st['n']} PF={st['PF']} avgR={st['avgR']}"
        rows.append(row)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(pd.DataFrame(rows).to_string(index=False))
    yr = {}
    for (cn, y), g in tr.groupby(["combo", "year"]):
        yr.setdefault(cn, {})[y] = f"{B.stats(g.r)['PF']}({len(g)})"
    print("\nPF(n) حسب السنة")
    print(pd.DataFrame(yr).T.to_string())


if __name__ == "__main__":
    main()
