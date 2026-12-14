#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار فلتر «الارتداد في اتجاه صاعد» (المهمة المجدولة) وتعديلاته، مطبقًا على كل الأسهم السائلة.
الأساس: إغلاق فوق SMA20 وSMA50، SMA50 أعلى منها قبل 5 أيام، الأدنى <= SMA20 + 0.5 ATR، RSI 40-60، الأسبوعي غير هابط.
الدخول: افتتاح اليوم التالي. الوقف: الأدنى من (أدنى 10 أيام) و(الإغلاق - 1.5 ATR). الخروج: إغلاق تحت SMA20 (افتتاح اليوم التالي) أو الوقف أو 40 يومًا.
V1 إغلاق أخضر | V2 فوق SMA20 بـ0.3 ATR | V3 السوق (متوسط الأسهم المتساوي) فوق SMA50 | V4 = V1+V2 | V5 = V1+V2+V3
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_strategies as B
import tasi_scanner as T
import triple_power as TP
from backtest_levels import COST


def rsi14(c, n=14):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def market_proxy(data):
    rets = pd.concat([d.close.pct_change().clip(-0.1, 0.1) for d in data.values()], axis=1)
    m = (1 + rets.mean(axis=1).fillna(0)).cumprod()
    return m, m.rolling(50).mean()


def run_symbol(sym, df, mkt, msma, cfg):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    n = len(df); idx = df.index
    cs = df.close
    sma20 = cs.rolling(20).mean().values; sma50 = cs.rolling(50).mean().values
    tr = pd.concat([df.high - df.low, (df.high - cs.shift()).abs(), (df.low - cs.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().values
    rs = rsi14(cs).values
    turn = (df.close * df.volume).rolling(20).mean().values
    low10 = df.low.rolling(10).min().values
    wb, _ = TP.resample_complete(df, "W")
    wc = wb.close; ws = wc.rolling(20).mean()
    wdown = ((wc < ws) & (ws < ws.shift(3))).reindex(idx, method="ffill").fillna(False).astype(bool).values
    mk = (mkt.reindex(idx, method="ffill") > msma.reindex(idx, method="ffill")).fillna(False).values
    base = np.zeros(n, bool)
    for i in range(60, n):
        if np.isnan(atr[i]) or np.isnan(sma50[i - 5]) or np.isnan(rs[i]): continue
        base[i] = (c[i] > sma20[i] and c[i] > sma50[i] and sma50[i] > sma50[i - 5] and l[i] <= sma20[i] + 0.5 * atr[i]
                   and 40 <= rs[i] <= 60 and not wdown[i] and turn[i] >= cfg.min_turnover)
    green = c > o
    far = c >= sma20 + 0.3 * np.nan_to_num(atr)
    variants = {
        "0 الحالي": base,
        "V1 إغلاق أخضر": base & green,
        "V2 فوق SMA20 بـ0.3 ATR": base & far,
        "V3 السوق فوق SMA50": base & mk,
        "V4 = V1+V2": base & green & far,
        "V5 = V1+V2+V3": base & green & far & mk,
    }
    out = []
    for tag, sig in variants.items():
        free = 0
        for i in np.flatnonzero(sig):
            if i < free or i >= n - 2: continue
            entry = o[i + 1]
            stop = T.round_down(min(low10[i], c[i] - 1.5 * atr[i]))
            if np.isnan(stop) or entry <= stop: continue
            risk = entry - stop
            if risk / entry < 0.01 or risk / entry > 0.10: continue
            ex = None; j = i + 1
            while j < n - 1:
                if l[j] <= stop: ex, jx = min(stop, o[j]), j; break
                if c[j] < sma20[j]: ex, jx = o[j + 1], j + 1; break
                if j - i >= 40: ex, jx = c[j], j; break
                j += 1
            if ex is None: break
            r = (ex * (1 - COST) - entry * (1 + COST)) / risk
            out.append(dict(combo=tag, sym=sym, date=idx[i], r=r, hold=jx - i))
            free = jx + 1
    return out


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
    mkt, msma = market_proxy(data)
    allt = []
    for sym, df in data.items():
        allt += run_symbol(sym, df, mkt, msma, cfg)
    tr = pd.DataFrame(allt); tr["year"] = pd.to_datetime(tr.date).dt.year
    rows = []
    for cname in sorted(tr.combo.unique()):
        g = tr[tr.combo == cname]
        row = dict(combo=cname, hold=round(g.hold.mean(), 1), win=f"{round((g.r > 0).mean() * 100, 1)}%")
        for scope, gg in (("الكل", g), ("حتى2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
            st = B.stats(gg.r)
            row[scope] = f"n={st['n']} PF={st['PF']} avgR={st['avgR']}"
        rows.append(row)
    pd.set_option("display.width", 320); pd.set_option("display.max_colwidth", 60)
    print(pd.DataFrame(rows).to_string(index=False))
    yr = {}
    for (cn, y), g in tr.groupby(["combo", "year"]):
        yr.setdefault(cn, {})[y] = f"{B.stats(g.r)['PF']}({len(g)})"
    print("\nPF(n) حسب السنة")
    print(pd.DataFrame(yr).T.to_string())


if __name__ == "__main__":
    main()
