#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
نسخة مفتوحة يومية من مفاهيم Smart Money (شراء فقط). القواعد مثبتة قبل رؤية النتائج:
- القمم/القيعان المحورية: n=5 (تُؤكَّد بعد 5 أيام).
- كسر الهيكل الصاعد: إغلاق فوق آخر قمة محورية (مرة واحدة لكل قمة).
  CHoCH = الكسر حين لا يكون الهيكل السابق صاعدًا (قمتان وقاعان أعلى). BOS = الكسر داخل هيكل صاعد.
- كتلة الطلب (OB): آخر شمعة حمراء بين آخر قاع محوري ويوم الكسر. إشارة الدخول: خلال 30 يومًا بعد الكسر،
  أول لمس لقمة الكتلة بإغلاق أخضر فوق قاعها.
- الدخول افتتاح اليوم التالي، الوقف تحت القاع المحوري (أو قاع الكتلة) بحد أدنى 1×ATR،
  الخروج: إغلاق تحت SMA20 أو 40 يومًا. بدون ضبط معاملات.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_early as E
import backtest_strategies as B
import tasi_scanner as T

N = 5


def smc_signals(d):
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    n = len(d)
    atr = d.atr.values
    idx = d.index
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    for i in range(N, n - N):
        if h[i] == h[i - N:i + N + 1].max():
            ph[i] = True
        if l[i] == l[i - N:i + N + 1].min():
            pl[i] = True
    choch = np.zeros(n, bool)
    bos = np.zeros(n, bool)
    ob = np.zeros(n, bool)
    st_brk = np.full(n, np.nan)
    st_ob = np.full(n, np.nan)
    shs, sls = [], []  # (index, value)
    last_broken = None
    pend = []  # (break_t, ob_hi, ob_lo, stop)
    for t in range(n):
        j = t - N
        if j >= 0:
            if ph[j]:
                shs.append((j, h[j]))
            if pl[j]:
                sls.append((j, l[j]))
        # كتل طلب معلّقة
        keep = []
        for (bt, hi, lo, stp, done) in pend:
            if t - bt > 30 or c[t] < lo:
                continue
            if t > bt and not done and l[t] <= hi and c[t] > lo and c[t] > o[t]:
                ob[t] = True
                st_ob[t] = stp
                continue
            keep.append((bt, hi, lo, stp, done))
        pend = keep
        if len(shs) >= 2 and len(sls) >= 2:
            sh_i, sh_v = shs[-1]
            if last_broken != sh_i and c[t] > sh_v:
                last_broken = sh_i
                up = shs[-1][1] > shs[-2][1] and sls[-1][1] > sls[-2][1]
                sl_i, sl_v = sls[-1]
                if sl_i < sh_i or True:
                    stp = sl_v - 0.2 * atr[t]
                    if up:
                        bos[t] = True
                    else:
                        choch[t] = True
                    st_brk[t] = stp
                    # كتلة الطلب: آخر شمعة حمراء بين القاع المحوري ويوم الكسر
                    rng = [k for k in range(sl_i, t) if c[k] < o[k]]
                    if rng:
                        k = rng[-1]
                        pend.append((t, h[k], l[k], l[k] - 0.2 * atr[t], False))
    S = lambda a: pd.Series(a, index=idx)
    return S(choch), S(bos), S(ob), S(st_brk), S(st_ob)


def build_smc(d, cfg):
    c = d.close
    atr = d.atr
    turn_ok = d.turn > cfg.min_turnover
    choch, bos, ob, st_brk, st_ob = smc_signals(d)
    fl = lambda s: s.combine(c - 1.0 * atr, min)
    ex = ("below", d.sma20, 40)
    out = {}
    out["CHoCH صاعد (كسر قمة بعد هيكل غير صاعد)"] = (choch & turn_ok, fl(st_brk), ex)
    out["BOS صاعد (كسر قمة داخل هيكل صاعد)"] = (bos & turn_ok, fl(st_brk), ex)
    out["كتلة طلب بعد الكسر (ارتداد)"] = (ob & turn_ok, fl(st_ob), ex)
    out["كتلة طلب + فوق SMA200"] = (ob & turn_ok & (c > d.sma200), fl(st_ob), ex)
    return out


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
    ap.add_argument("--out", default="smc_trades.csv")
    cfg = ap.parse_args(argv)
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}")
    tr_all = []
    for sym, df in data.items():
        d = T.prepare(df, cfg)
        for name, (setup, stop_s, ex) in build_smc(d, cfg).items():
            for t in E.simulate(sym, d, setup, stop_s, ex, cfg):
                tr_all.append(dict(strategy=name, **t))
    tr = pd.DataFrame(tr_all)
    if tr.empty:
        print("لا صفقات")
        return 0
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
