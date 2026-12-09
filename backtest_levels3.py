#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار «خلطة» شرح المدرّس (فيديو 5) كفلاتر على اختراق المستويات اليومي (V4: أسبوعي إيجابي، وقف شمعة الاختراق، هدف +2، عائد/مخاطرة>=1.5، مخاطرة 1-8%).
الفلاتر (كلها بأشرطة مكتملة بلا استشراف):
  MAd : إغلاق > SMA50 يومي     MAw : إغلاق أسبوعي > SMA20 أسبوعي     MAm : إغلاق شهري > SMA10 شهري
  TRIO: الثلاثة معًا
  STw : استوكاستك أسبوعي (14،3،3): %K > %D و %K > 20
  MMm : ماكد شهري (12،26،9): الماكد فوق خط الإشارة
دخول افتتاح اليوم التالي، خروج الوقف (أولًا) أو الهدف أو 30 يومًا، تكلفة 0.06% لكل جهة.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_strategies as B
import tasi_scanner as T
import triple_power as TP
from backtest_levels import BODY, SIZE, MAX_HOLD, COST

COMBOS = {
    "بلا فلتر (V4)": (),
    "MAd": ("MAd",), "MAw": ("MAw",), "MAm": ("MAm",),
    "TRIO": ("MAd", "MAw", "MAm"),
    "STw": ("STw",), "MMm": ("MMm",),
    "STw+MMm": ("STw", "MMm"),
    "TRIO+STw": ("MAd", "MAw", "MAm", "STw"),
    "TRIO+STw+MMm": ("MAd", "MAw", "MAm", "STw", "MMm"),
    "MAw+STw": ("MAw", "STw"),
    "MAw+MAm": ("MAw", "MAm"),
}


def tf_flags(df, rule, n_ma, as_idx):
    bars, _ = TP.resample_complete(df, rule)
    ma = bars.close.rolling(n_ma).mean()
    return (bars.close > ma).reindex(as_idx, method="ffill").fillna(False).astype(bool).values, bars


def run_symbol(sym, df, cfg):
    bars = df[["open", "high", "low", "close"]]
    res_d = TP.levels_v2(bars, BODY, SIZE, keep_lv=True)
    idx = df.index
    wb, _ = TP.resample_complete(df, "W")
    res_w = TP.levels_v2(wb[["open", "high", "low", "close"]], BODY, SIZE, keep_lv=True)
    w_pos = res_w["pos"].reindex(idx, method="ffill").fillna(False).astype(bool).values
    sma50 = df.close.rolling(50).mean()
    f = {}
    f["MAd"] = (df.close > sma50).fillna(False).values
    f["MAw"], _ = tf_flags(df, "W", 20, idx)
    f["MAm"], mb = tf_flags(df, "M", 10, idx)
    # استوكاستك أسبوعي
    hh = wb.high.rolling(14).max(); ll = wb.low.rolling(14).min()
    k = ((wb.close - ll) / (hh - ll) * 100).rolling(3).mean()
    d = k.rolling(3).mean()
    f["STw"] = ((k > d) & (k > 20)).reindex(idx, method="ffill").fillna(False).astype(bool).values
    # ماكد شهري
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    mac = ema(mb.close, 12) - ema(mb.close, 26)
    valid = (pd.Series(np.arange(len(mb)), index=mb.index) >= 35)
    mm = ((mac > ema(mac, 9)) & valid)
    f["MMm"] = mm.reindex(idx, method="ffill").fillna(False).astype(bool).values
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    n = len(df)
    turn = (df.close * df.volume).rolling(20).mean().values
    pos, flip = res_d["pos"].values, res_d["flip"].values
    lvl, rgs, stp0 = res_d["level"].values, res_d["sell_range"].values, res_d["stop_cur"].values
    sigs = [i for i in range(260, n - 2) if flip[i] and pos[i] and w_pos[i] and not np.isnan(turn[i]) and turn[i] >= cfg.min_turnover]
    trades = []
    for cname, need in COMBOS.items():
        free = 0
        for i in sigs:
            if i < free:
                continue
            if any(not f[x][i] for x in need):
                continue
            if np.isnan(stp0[i]) or np.isnan(lvl[i]) or np.isnan(rgs[i]) or rgs[i] <= 0:
                continue
            entry, stop = o[i + 1], T.round_down(stp0[i])
            if entry <= stop:
                continue
            risk = entry - stop
            if risk / entry < 0.01 or risk / entry > 0.08:
                continue
            tgt = lvl[i] + 2 * rgs[i]
            if tgt <= entry or (tgt - entry) / risk < 1.5:
                continue
            ex = None
            j = i + 1
            while j < n:
                if l[j] <= stop:
                    ex, jx = min(stop, o[j]), j; break
                if h[j] >= tgt:
                    ex, jx = max(tgt, o[j]), j; break
                if j - i >= MAX_HOLD:
                    ex, jx = c[j], j; break
                j += 1
            if ex is None:
                break
            r = (ex * (1 - COST) - entry * (1 + COST)) / risk
            trades.append(dict(combo=cname, sym=sym, date=idx[i], r=r))
            free = jx + 1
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
    for cname in COMBOS:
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
