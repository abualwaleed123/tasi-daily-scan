#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
نسخة تقريبية مفتوحة من استراتيجية "Q-trend + SMC LITE + MFI" (شراء فقط، يومي). القواعد مثبتة قبل النتائج:
- منطقة الطلب: آخر شمعة حمراء بين آخر قاع محوري (n=5) ويوم كسر قمة محورية صاعد؛ صالحة 30 يومًا ما لم يُغلق السعر تحتها.
- اللمس/الرفض: low <= قمة المنطقة و close > قاعها وشمعة خضراء.
- Q-trend تقريبي: Supertrend (ATR 10، معامل 3). MFI(14) <= 20 = تشبع بيعي.
- الدخول افتتاح اليوم التالي، الوقف = قاع المنطقة - 0.2 ATR (بحد أدنى 1 ATR تحت الإغلاق، وسقف 8%)،
  الهدف = 2R، أقصى 20 يومًا ثم الخروج بالإغلاق. إن لمس الوقف والهدف في الشمعة نفسها يُحسب الوقف أولًا.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_strategies as B
import tasi_scanner as T

N = 5


def supertrend(h, l, c, atr, mult=3.0):
    n = len(c)
    hl2 = (h + l) / 2
    up_b = hl2 + mult * atr
    lo_b = hl2 - mult * atr
    fu = np.full(n, np.nan)
    fl = np.full(n, np.nan)
    up = np.zeros(n, bool)
    for i in range(n):
        if np.isnan(atr[i]):
            continue
        if i == 0 or np.isnan(fu[i - 1]):
            fu[i], fl[i], up[i] = up_b[i], lo_b[i], True
            continue
        fu[i] = up_b[i] if (up_b[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lo_b[i] if (lo_b[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if up[i - 1]:
            up[i] = not (c[i] < fl[i])
        else:
            up[i] = c[i] > fu[i]
    return up


def mfi(h, l, c, v, n=14):
    tp = (h + l + c) / 3
    raw = tp * v
    d = np.sign(np.diff(tp, prepend=tp[0]))
    pos = pd.Series(np.where(d > 0, raw, 0.0)).rolling(n).sum().values
    neg = pd.Series(np.where(d < 0, raw, 0.0)).rolling(n).sum().values
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 - 100 / (1 + pos / neg)


def zones(d):
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    n = len(d)
    atr = d.atr.values
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    for i in range(N, n - N):
        ph[i] = h[i] == h[i - N:i + N + 1].max()
        pl[i] = l[i] == l[i - N:i + N + 1].min()
    shs, sls = [], []
    last_broken = None
    out = []  # (break_t, hi, lo)
    for t in range(n):
        j = t - N
        if j >= 0:
            if ph[j]:
                shs.append((j, h[j]))
            if pl[j]:
                sls.append((j, l[j]))
        if shs and sls:
            sh_i, sh_v = shs[-1]
            if last_broken != sh_i and c[t] > sh_v:
                last_broken = sh_i
                sl_i = sls[-1][0]
                rng = [k for k in range(sl_i, t) if c[k] < o[k]]
                if rng:
                    k = rng[-1]
                    out.append((t, h[k], l[k]))
    return out


def signals(d):
    o, h, l, c, v = d.open.values, d.high.values, d.low.values, d.close.values, d.volume.values
    n = len(d)
    up = supertrend(h, l, c, d.atr.values)
    flip = np.zeros(n, bool)
    flip[1:] = up[1:] & ~up[:-1]
    m = pd.Series(mfi(h, l, c, v))
    mmin3 = m.rolling(3).min().values
    mmin8 = m.rolling(8).min().values
    sig = {k: [] for k in ("د: لمس منطقة طلب فقط", "هـ: + Q-trend صاعد", "و: + Q-trend صاعد + MFI<=20", "ز: لمس ثم انقلاب Q-trend صاعد + MFI<=20")}
    for (bt, hi, lo) in zones(d):
        tt = None
        for s in range(bt + 1, min(n, bt + 31)):
            if c[s] < lo:
                break
            if l[s] <= hi and c[s] > lo and c[s] > o[s]:
                tt = s
                break
        if tt is None:
            continue
        sig["د: لمس منطقة طلب فقط"].append((tt, lo))
        if up[tt]:
            sig["هـ: + Q-trend صاعد"].append((tt, lo))
            if mmin3[tt] <= 20:
                sig["و: + Q-trend صاعد + MFI<=20"].append((tt, lo))
        for s in range(tt, min(n, tt + 6)):
            if c[s] < lo:
                break
            if flip[s] and mmin8[s] <= 20:
                sig["ز: لمس ثم انقلاب Q-trend صاعد + MFI<=20"].append((s, lo))
                break
    return sig


def run(sym, d, sigs, cfg, rr=2.0, maxb=20):
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    atr = d.atr.values
    turn = (d.turn > cfg.min_turnover).values
    n = len(d)
    trades = []
    busy = -1
    for (i, lo) in sorted(sigs):
        if i <= busy or i >= n - 2 or not turn[i] or np.isnan(atr[i]):
            continue
        cap = T.round_up(c[i] * (1 + cfg.slip))
        stop = T.round_down(min(lo - 0.2 * atr[i], c[i] - 1.0 * atr[i]))
        if stop >= cap or (cap - stop) / cap * 100 > cfg.max_stop_pct or o[i + 1] > cap:
            continue
        entry = o[i + 1]
        if entry <= stop or (entry - stop) / entry < 0.01:
            continue
        risk = entry - stop
        tgt = entry + rr * risk
        ex = None
        j = i + 1
        while j < n:
            if l[j] <= stop:
                ex = min(stop, o[j]); break
            if h[j] >= tgt:
                ex = max(tgt, o[j]); break
            if j - i >= maxb:
                ex = c[j]; break
            j += 1
        if ex is None:
            break
        r = (ex * (1 - 0.0006) - entry * (1 + 0.0006)) / risk
        trades.append(dict(sym=sym, date=d.index[i], r=r, bars=j - i))
        busy = j
    return trades


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--period", default="10y")
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--max-stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.01)
    ap.add_argument("--min-bars", type=int, default=300)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--out", default="q_trades.csv")
    cfg = ap.parse_args(argv)
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}")
    allt = []
    for sym, df in data.items():
        d = T.prepare(df, cfg)
        for name, s in signals(d).items():
            for t in run(sym, d, s, cfg):
                allt.append(dict(strategy=name, **t))
    tr = pd.DataFrame(allt)
    if tr.empty:
        print("لا صفقات"); return 0
    tr["year"] = pd.to_datetime(tr.date).dt.year
    rows = []
    for name, g in tr.groupby("strategy"):
        for lab, gg in (("الكل", g), ("حتى 2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-2026", g[g.year >= 2025])):
            rows.append(dict(strategy=name, scope=lab, **B.stats(gg.r)))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nPF حسب السنة")
    yr = {}
    for (name, y), g in tr.groupby(["strategy", "year"]):
        yr.setdefault(name, {})[y] = B.stats(g.r)["PF"]
    print(pd.DataFrame(yr).T.to_string())
    print("\nمتوسط أيام الاحتفاظ:", tr.groupby("strategy").bars.mean().round(1).to_dict())
    tr.to_csv(cfg.out, index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
