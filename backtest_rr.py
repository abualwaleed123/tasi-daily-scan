#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""هدف ثابت 2:1 مقابل الخروج الحالي (إغلاق تحت SMA20). إشارتان: ارتداد في اتجاه صاعد (+السوق فوق SMA50) واختراق بحجم.
الدخول افتتاح اليوم التالي، الوقف الأدنى من (أدنى 10 أيام) و(الإغلاق-1.5 ATR)، بُعد الوقف بين 1% و10%، أقصى مدة 40 يومًا.
الهدف: دخول + k × المخاطرة (k = 1.5 / 2 / 3). عند ضرب الوقف والهدف في الشمعة نفسها يُحتسب الوقف أولًا. تكلفة 0.06% لكل جهة."""
import sys
import numpy as np
import pandas as pd
import backtest_strategies as B
import tasi_scanner as T
import triple_power as TP
from backtest_levels import COST
from backtest_pb import rsi14, market_proxy

MIN_TURN = 1_000_000


def run_symbol(sym, df, mkt, msma):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    v = df.volume.values.astype(float)
    n = len(df); idx = df.index; cs = df.close
    sma20 = cs.rolling(20).mean().values; sma50 = cs.rolling(50).mean().values
    tr = pd.concat([df.high - df.low, (df.high - cs.shift()).abs(), (df.low - cs.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().values; rs = rsi14(cs).values
    turn = (df.close * df.volume).rolling(20).mean().values
    low10 = df.low.rolling(10).min().values
    hh20 = df.high.shift(1).rolling(20).max().values
    v20 = pd.Series(v).rolling(20).mean().values
    wb, _ = TP.resample_complete(df, "W"); wc = wb.close; ws = wc.rolling(20).mean()
    wdown = ((wc < ws) & (ws < ws.shift(3))).reindex(idx, method="ffill").fillna(False).astype(bool).values
    mk = (mkt.reindex(idx, method="ffill") > msma.reindex(idx, method="ffill")).fillna(False).values
    pb = np.zeros(n, bool); br = np.zeros(n, bool)
    for i in range(60, n):
        if np.isnan(atr[i]) or np.isnan(sma50[i - 5]) or np.isnan(rs[i]) or np.isnan(hh20[i]) or v20[i] <= 0: continue
        if wdown[i] or turn[i] < MIN_TURN: continue
        pb[i] = (c[i] > sma20[i] and c[i] > sma50[i] and sma50[i] > sma50[i - 5] and l[i] <= sma20[i] + 0.5 * atr[i] and 40 <= rs[i] <= 60)
        br[i] = (c[i] > hh20[i] and v[i] >= 1.5 * v20[i] and c[i] > sma50[i])
    sigs = {"ارتداد+السوق": pb & mk, "اختراق بحجم": br}
    exits = {"E0 تحت SMA20": None, "E1 هدف 1.5R": 1.5, "E2 هدف 2R": 2.0, "E3 هدف 3R": 3.0, "E4 هدف 2R أو تحت SMA20": ("both", 2.0)}
    out = []
    for sname, sig in sigs.items():
        for ename, ex_cfg in exits.items():
            free = 0
            for i in np.flatnonzero(sig):
                if i < free or i >= n - 2: continue
                entry = o[i + 1]
                stop = T.round_down(min(low10[i], c[i] - 1.5 * atr[i]))
                if np.isnan(stop) or entry <= stop: continue
                risk = entry - stop
                if risk / entry < 0.01 or risk / entry > 0.10: continue
                k = None if ex_cfg is None else (ex_cfg[1] if isinstance(ex_cfg, tuple) else ex_cfg)
                use_sma = ex_cfg is None or isinstance(ex_cfg, tuple)
                tgt = entry + k * risk if k else None
                ex = None; j = i + 1
                while j < n - 1:
                    if l[j] <= stop: ex, jx = min(stop, o[j]), j; break
                    if tgt is not None and h[j] >= tgt: ex, jx = max(tgt, o[j]) if o[j] >= tgt else tgt, j; break
                    if use_sma and c[j] < sma20[j]: ex, jx = o[j + 1], j + 1; break
                    if j - i >= 40: ex, jx = c[j], j; break
                    j += 1
                if ex is None: break
                r = (ex * (1 - COST) - entry * (1 + COST)) / risk
                out.append(dict(sig=sname, exit=ename, sym=sym, date=idx[i], r=r, hold=jx - i))
                free = jx + 1
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tk = T.load_universe("universe.csv")["ticker"].tolist()
    data = {k: v for k, v in T.fetch_yahoo(tk, period="10y").items() if len(v) >= 300}
    print("أسهم:", len(data))
    mkt, msma = market_proxy(data)
    allt = []
    for s, df in data.items(): allt += run_symbol(s, df, mkt, msma)
    tr = pd.DataFrame(allt); tr["year"] = pd.to_datetime(tr.date).dt.year
    for sname in tr.sig.unique():
        print("\n=====", sname, "=====")
        for ename in sorted(tr.exit.unique()):
            g = tr[(tr.sig == sname) & (tr.exit == ename)]
            line = f"{ename:24s} hold={g.hold.mean():4.1f} win={(g.r>0).mean()*100:4.1f}%"
            for sc, gg in (("الكل", g), ("حتى2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
                st = B.stats(gg.r); line += f" | {sc}: n={st['n']} PF={st['PF']} avgR={st['avgR']}"
            print(line)

if __name__ == "__main__":
    main()
