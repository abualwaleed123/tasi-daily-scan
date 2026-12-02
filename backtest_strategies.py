#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
مقارنة عدة استراتيجيات بنفس المحرك (250 سهمًا، 10 سنوات) لمعرفة ما يعمل في 2023 فما بعد.
كل الاستراتيجيات: دخول عند افتتاح اليوم التالي بشرط ألا يفتح فوق إغلاق الإشارة +1%،
وقف أولي، خروج حسب قاعدة الاستراتيجية، عمولة 0.06% للجهتين، بلا انزلاق.
النتيجة بوحدة R (الربح مقسومًا على المخاطرة الأولية). تحيز البقاء قائم (الشركات المدرجة اليوم).
"""
import argparse
import sys

import numpy as np
import pandas as pd

import tasi_scanner as T


def rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def build(df, cfg):
    """يرجع قاموسًا: اسم الاستراتيجية -> (setup, stop_series, exit_spec)."""
    d = T.prepare(df, cfg)
    c, h, l, o, v = d.close, d.high, d.low, d.open, d.volume
    turn_ok = d.turn > cfg.min_turnover
    atr = d.atr
    out = {}

    # 1) اختراق 20 يومًا بحجم (الأساس)
    out["اختراق 20 يوم + حجم (الأساس)"] = (
        d.setup, (c - 1.5 * atr).combine(d.low10, min), ("below", d.sma20, 40))

    # 2) تصحيح داخل اتجاه صاعد ثم استعادة SMA20
    up = (c > d.sma50) & (d.sma50 > d.sma200)
    dd = (c / h.rolling(15).max() - 1).rolling(5).min() <= -0.05
    reclaim = (c > d.sma20) & (c.shift(1) <= d.sma20.shift(1))
    out["تصحيح داخل اتجاه صاعد"] = (
        up & dd & reclaim & turn_ok, (c - 1.5 * atr).combine(l.rolling(5).min(), min), ("below", d.sma50, 40))

    # 3) ضغط (تماسك) قرب القمة
    atrp = atr / c * 100
    rank = atrp.rolling(60).rank(pct=True) * 100
    dry = v.rolling(5).mean() < 0.8 * v.rolling(50).mean()
    near = c >= 0.95 * h.rolling(20).max()
    out["ضغط وتماسك قرب القمة"] = (
        (c > d.sma50) & (rank < 25) & dry & near & turn_ok, (c - 1.5 * atr).combine(d.low10, min), ("below", d.sma20, 40))

    # 4) اختراق 55 يومًا (اتجاه طويل) مع خروج بكسر أدنى 20 يومًا
    dc = (c > h.rolling(55).max().shift(1)) & (c > d.sma200) & turn_ok
    out["اختراق 55 يوم (اتجاه طويل)"] = (
        dc, c - 2.5 * atr, ("below", l.rolling(20).min().shift(1), 80))

    # 5) ارتداد سريع (RSI2 منخفض داخل اتجاه صاعد)
    r2 = rsi(c, 2)
    out["ارتداد RSI2 داخل اتجاه صاعد"] = (
        (r2 < 10) & (c > d.sma200) & turn_ok, c - 3 * atr, ("above", c.rolling(5).mean(), 10))

    # 6) قمة 52 أسبوعًا مع حجم (زخم)
    nh = (c > h.rolling(250).max().shift(1)) & (v > 1.5 * d.vavg20) & turn_ok
    out["قمة 52 أسبوعًا + حجم"] = (nh, (c - 2 * atr).combine(d.low10, min), ("below", d.sma50, 60))
    return d, out


def simulate(sym, d, setup, stop_s, exit_spec, cfg):
    kind, ref, max_bars = exit_spec
    n = len(d)
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    refv = ref.values
    st = setup.fillna(False).values
    stv = stop_s.values
    idx = d.index
    trades = []
    i = 260
    while i < n - 2:
        if not st[i] or np.isnan(stv[i]):
            i += 1
            continue
        cap = T.round_up(c[i] * (1 + cfg.slip))
        stop = T.round_down(stv[i])
        if stop >= cap or (cap - stop) / cap * 100 > cfg.max_stop_pct or o[i + 1] > cap:
            i += 1
            continue
        entry = o[i + 1]
        if entry <= stop:
            i += 1
            continue
        ex_px = ex_j = None
        j = i + 1
        while j < n:
            if l[j] <= stop:
                ex_px, ex_j = min(stop, o[j]), j
                break
            hit = (c[j] < refv[j]) if kind == "below" else (c[j] > refv[j])
            if j + 1 < n and ((not np.isnan(refv[j]) and hit) or j - i >= max_bars):
                ex_px, ex_j = o[j + 1], j + 1
                break
            j += 1
        if ex_px is None:
            break
        r = (ex_px * (1 - 0.0006) - entry * (1 + 0.0006)) / (entry - stop)
        trades.append(dict(sym=sym, date=idx[i], r=r, bars=ex_j - i))
        i = ex_j
    return trades


def stats(r):
    if len(r) == 0:
        return dict(n=0, win=np.nan, avgR=np.nan, PF=np.nan, totR=np.nan)
    gain, loss = r[r > 0].sum(), -r[r < 0].sum()
    return dict(n=len(r), win=round((r > 0).mean() * 100, 1), avgR=round(r.mean(), 3),
                PF=round(gain / loss, 2) if loss > 0 else np.inf, totR=round(r.sum(), 1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--period", default="10y")
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--max-stop-pct", type=float, default=12.0)
    ap.add_argument("--slip", type=float, default=0.01)
    ap.add_argument("--min-bars", type=int, default=300)
    cfg = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}")
    closes = pd.DataFrame({k: v["close"] for k, v in data.items()})
    ew = (1 + closes.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
    reg = pd.DataFrame({"m50": ew > ew.rolling(50).mean(), "m200": ew > ew.rolling(200).mean()})
    all_tr = []
    for sym, df in data.items():
        d, strat = build(df, cfg)
        for name, (setup, stop_s, ex) in strat.items():
            for t in simulate(sym, d, setup, stop_s, ex, cfg):
                all_tr.append(dict(strategy=name, **t))
    tr = pd.DataFrame(all_tr)
    if tr.empty:
        print("لا صفقات")
        return 0
    tr["year"] = pd.to_datetime(tr.date).dt.year
    tr["period"] = np.where(tr.year >= 2023, "2023+", "قبل 2023")
    tr = tr.join(reg, on="date")
    tr["m50"] = tr.m50.map({True: "فوق SMA50", False: "تحت SMA50"})
    tr["m200"] = tr.m200.map({True: "فوق SMA200", False: "تحت SMA200"})
    rows = []
    for name, g in tr.groupby("strategy"):
        rows.append(dict(strategy=name, scope="الكل", **stats(g.r)))
        for per, gp in g.groupby("period"):
            rows.append(dict(strategy=name, scope=per, **stats(gp.r)))
        rows.append(dict(strategy=name, scope="2025-2026", **stats(g[g.year >= 2025].r)))
    print("\n=== المقارنة ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== PF حسب السنة ===")
    yr = {}
    for (name, y), g in tr.groupby(["strategy", "year"]):
        yr.setdefault(name, {})[y] = stats(g.r)["PF"]
    print(pd.DataFrame(yr).T.to_string())
    print("\n=== متوسط R حسب السنة ===")
    yr2 = {}
    for (name, y), g in tr.groupby(["strategy", "year"]):
        yr2.setdefault(name, {})[y] = stats(g.r)["avgR"]
    print(pd.DataFrame(yr2).T.to_string())
    for col, title in (("m50", "حالة السوق (متوسط الأسهم) مقابل SMA50"), ("m200", "حالة السوق مقابل SMA200")):
        print(f"\n=== {title}: كل الاستراتيجيات (الكل) ===")
        rows = []
        for (name, m), g in tr.groupby(["strategy", col]):
            rows.append(dict(strategy=name, market=m, **stats(g.r)))
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"\n=== {title}: منذ 2023 ===")
        rows = []
        for (name, m), g in tr[tr.year >= 2023].groupby(["strategy", col]):
            rows.append(dict(strategy=name, market=m, **stats(g.r)))
        print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== السوق مقابل SMA200 حسب السنة (نسبة الأيام فوق) ===")
    print((reg.m200.groupby(reg.index.year).mean() * 100).round(0).to_string())
    tr.to_csv("strategies_trades.csv", index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
