#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار استراتيجيات الدخول المبكر (قبل الاندفاع) مقابل المرجعيات (اختراق 20 و55 والتصحيح).
القواعد ثُبّتت قبل رؤية النتائج ولا يجري أي ضبط للمعاملات (لتقليل التحيز).
المحرك نفسه: دخول عند افتتاح اليوم التالي بشرط ألا يفتح فوق إغلاق الإشارة +1%، عمولة 0.06%، بلا انزلاق.
النتيجة بوحدة R. التقسيم: تدريب حتى 2022، حكم 2023 فما بعد.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_strategies as B
import tasi_scanner as T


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
        # تجاهل الدخول الذي يفتح ملاصقًا للوقف: مخاطرة أقل من 1% غير منطقية وتفسد وحدة R
        if entry <= stop or (entry - stop) / entry < 0.01:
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


def build_early(d, cfg, mkt):
    """mkt: سلسلة إغلاق المتوسط المتساوي للسوق (بنفس فهرس التواريخ) لقياس القوة النسبية."""
    c, h, l, o, v = d.close, d.high, d.low, d.open, d.volume
    atr = d.atr
    turn_ok = d.turn > cfg.min_turnover
    out = {}
    # تصحيح خلل: كان الوقف قد يلتصق بالسعر (مخاطرة شبه صفرية) فتنفجر قيمة R. نفرض حدًا أدنى 1×ATR
    # لكل الاستراتيجيات المبكرة (وقف أضيق من ذلك تضربه حركة السوق العادية في الواقع أيضًا).
    def floor_stop(s):
        return s.combine(c - 1.0 * atr, min)

    # م1) قاع أعلى + استعادة SMA20 (بداية صعود): قاع آخر 10 أيام أعلى من قاع الـ30 يومًا قبلها،
    #     إغلاق يعبر SMA20 من الأسفل بحجم 1.2x، والسعر لم يتجاوز SMA50 بأكثر من 5% (مبكر).
    L10 = l.rolling(10).min()
    prior = l.shift(10).rolling(30).min()
    hl = L10 > prior * 1.02
    cross = (c > d.sma20) & (c.shift(1) <= d.sma20.shift(1))
    e1 = hl & cross & (v > 1.2 * d.vavg20) & (c < d.sma50 * 1.05) & turn_ok
    out["مبكر 1: قاع أعلى + استعادة SMA20"] = (e1, floor_stop(L10 - 0.2 * atr), ("below", d.sma20, 40))

    # م2) ارتداد من دعم: السعر ضمن 3% من أدنى 60 يومًا (قبل آخر 5 أيام)، لمس الدعم خلال 3 أيام،
    #     شمعة انعكاس صاعدة (إغلاق فوق الافتتاح والإغلاق السابق وفي أعلى 40% من مداها) وحجم فوق المتوسط.
    S = l.shift(5).rolling(60).min()
    touch = l.rolling(3).min() <= S * 1.015
    near_s = c <= S * 1.06
    rng = (h - l).replace(0, np.nan)
    bull = (c > o) & (c > c.shift(1)) & ((c - l) / rng > 0.6)
    e2 = touch & near_s & bull & (v > d.vavg20) & turn_ok
    out["مبكر 2: ارتداد من دعم + شمعة انعكاس"] = (e2, floor_stop(l.rolling(3).min() - 0.2 * atr), ("above", d.sma20, 15))

    # م3) انكماش ثم انفجار: قاعدة هادئة (تذبذب منخفض + حجم جاف) ثم أول يوم بحجم 2x وإغلاق فوق أعلى 10 أيام
    atrp = atr / c * 100
    rank = atrp.shift(1).rolling(120).rank(pct=True) * 100
    dry = v.shift(1).rolling(5).mean() < 0.8 * v.shift(1).rolling(50).mean()
    rangep = (h.rolling(40).max() - l.rolling(40).min()) / c
    pop = (c > h.rolling(10).max().shift(1)) & (c > o) & (v > 2 * d.vavg20) & (c > d.sma20)
    e3 = pop & (rank < 35) & dry & (rangep < 0.30) & turn_ok
    out["مبكر 3: انكماش ثم انفجار"] = (e3, floor_stop(d.low10), ("below", d.sma20, 40))

    # م4) قوة نسبية مبكرة: السهم +5% خلال 20 يومًا بينما السوق سالب، وفوق SMA20 وقرب أعلى 20 يومًا
    r_s = c / c.shift(20) - 1
    r_m = (mkt / mkt.shift(20) - 1).reindex(c.index)
    near20 = c >= 0.97 * h.rolling(20).max()
    e4 = (r_s > 0.05) & (r_m < 0) & (c > d.sma20) & near20 & (v > d.vavg20) & turn_ok
    out["مبكر 4: قوة نسبية والسوق ضعيف"] = (e4, (c - 1.5 * atr).combine(d.low10, min), ("below", d.sma20, 40))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--period", default="10y")
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--max-stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.01)
    ap.add_argument("--min-bars", type=int, default=300)
    ap.add_argument("--out", default="early_trades.csv")
    cfg = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}   سقف الوقف: {cfg.max_stop_pct}%")
    closes = pd.DataFrame({k: v["close"] for k, v in data.items()})
    ew = (1 + closes.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
    reg = pd.DataFrame({"m50": ew > ew.rolling(50).mean(), "m200": ew > ew.rolling(200).mean()})

    keep_ref = ("اختراق 20 يوم + حجم (الأساس)", "اختراق 55 يوم (اتجاه طويل)", "تصحيح داخل اتجاه صاعد")
    all_tr = []
    for sym, df in data.items():
        d, strat = B.build(df, cfg)
        strat = {k: v for k, v in strat.items() if k in keep_ref}
        m = ew.reindex(d.index).ffill()
        strat.update(build_early(d, cfg, m))
        for name, (setup, stop_s, ex) in strat.items():
            for t in simulate(sym, d, setup, stop_s, ex, cfg):
                all_tr.append(dict(strategy=name, **t))
    tr = pd.DataFrame(all_tr)
    if tr.empty:
        print("لا صفقات")
        return 0
    tr["year"] = pd.to_datetime(tr.date).dt.year
    tr["period"] = np.where(tr.year >= 2023, "حكم 2023+", "تدريب حتى 2022")
    tr = tr.join(reg, on="date")
    tr["m50"] = tr.m50.map({True: "فوق SMA50", False: "تحت SMA50"})
    st = B.stats
    rows = []
    for name, g in tr.groupby("strategy"):
        rows.append(dict(strategy=name, scope="الكل", **st(g.r)))
        for per, gp in g.groupby("period"):
            rows.append(dict(strategy=name, scope=per, **st(gp.r)))
        rows.append(dict(strategy=name, scope="2025-2026", **st(g[g.year >= 2025].r)))
    print("\n=== المقارنة (n=عدد الصفقات, win=% الرابحة, avgR, PF, totR) ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== PF حسب السنة ===")
    yr = {}
    for (name, y), g in tr.groupby(["strategy", "year"]):
        yr.setdefault(name, {})[y] = st(g.r)["PF"]
    print(pd.DataFrame(yr).T.to_string())
    print("\n=== منذ 2023: حسب حالة السوق (متوسط الأسهم مقابل SMA50) ===")
    rows = []
    for (name, m), g in tr[tr.year >= 2023].groupby(["strategy", "m50"]):
        rows.append(dict(strategy=name, market=m, **st(g.r)))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== منذ 2023: متوسط أيام الاحتفاظ ===")
    print(tr[tr.year >= 2023].groupby("strategy").bars.mean().round(1).to_string())
    print("\n=== أكبر R في كل استراتيجية (للتأكد من غياب القيم الشاذة) ===")
    print(tr.groupby("strategy").r.agg(["max", "min"]).round(1).to_string())
    tr.to_csv(cfg.out, index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
