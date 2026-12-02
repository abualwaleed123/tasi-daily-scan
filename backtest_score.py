#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار تاريخي لإشارات الاختراق ولدرجة القوة (🟢🟠🔴) على كل أسهم القائمة.
يعيد تشغيل نفس قواعد الماسح يومًا بيوم على التاريخ ويقيس نتيجة كل صفقة بوحدة R،
ثم يقارن النتائج حسب اللون والدرجة وكل عامل على حدة.

الافتراضات: دخول عند افتتاح اليوم التالي بشرط ألا يفتح فوق السعر الأقصى (إغلاق +1%)،
الوقف كما في الماسح، خروج عند إغلاق تحت SMA20 (ينفذ عند افتتاح التالي) أو بعد 40 شمعة،
عمولة 0.06% للجهتين، بلا انزلاق. المؤشر العام بديل: متوسط متساوي الأوزان لكل الأسهم.
تحيز البقاء: القائمة هي الشركات المدرجة اليوم فقط.
"""
import argparse
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

import tasi_scanner as T


def weekly_down_series(df):
    w = df["close"].resample("W-THU").last().dropna()
    wsma = w.rolling(20).mean()
    wd = (w <= wsma).where(wsma.notna())
    return wd.reindex(df.index, method="ffill")


def market_proxy(data):
    closes = pd.DataFrame({k: v["close"] for k, v in data.items()})
    ret = closes.pct_change(fill_method=None)
    idx = (1 + ret.mean(axis=1).fillna(0)).cumprod()
    return idx > idx.rolling(50).mean()


def score_parts(rv, wdown, risk_pct, rr, mkt_above):
    vol = 25 if rv >= 3 else 18 if rv >= 2 else 10 if rv >= 1.5 else 3
    week = 20 if wdown is False else 0
    stop = 20 if risk_pct <= 4 else 14 if risk_pct <= 6 else 8
    room = 15 if (rr is None or rr >= 2) else 9 if rr >= 1 else 2
    fresh = 10
    mk = 5 if mkt_above is None else (10 if mkt_above else 0)
    return vol + week + stop + room + fresh + mk


def simulate(sym, df, mkt_above, cfg):
    d = T.prepare(df, cfg)
    wd = weekly_down_series(df)
    h60 = d.high.rolling(60).max().values
    n = len(d)
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    sma20, atr, low10 = d.sma20.values, d.atr.values, d.low10.values
    s200 = d.sma200.values
    setup = d.setup.values
    vol, vavg = d.volume.values, d.vavg20.values
    idx = d.index
    trades = []
    i = 60
    while i < n - 2:
        if not setup[i] or np.isnan(atr[i]):
            i += 1
            continue
        cap = T.round_up(c[i] * (1 + cfg.slip))
        stop = T.round_down(min(low10[i], c[i] - 1.5 * atr[i]))
        risk_pct = (cap - stop) / cap * 100
        if stop >= cap or risk_pct > cfg.max_stop_pct or o[i + 1] > cap:
            i += 1
            continue
        entry = o[i + 1]
        if entry <= stop:
            i += 1
            continue
        # مقاومة
        cands = []
        if h60[i] > cap * 1.003:
            cands.append(h60[i])
        if not np.isnan(s200[i]) and s200[i] > cap * 1.003:
            cands.append(s200[i])
        rr = None if not cands else (min(cands) - cap) / (cap - stop)
        wdown = None if pd.isna(wd.iloc[i]) else bool(wd.iloc[i])
        ma = None if mkt_above is None or pd.isna(mkt_above.get(idx[i])) else bool(mkt_above.get(idx[i]))
        rv = vol[i] / vavg[i]
        score = score_parts(rv, wdown, risk_pct, rr, ma)
        # محاكاة الصفقة
        exit_px, exit_j = None, None
        j = i + 1
        while j < n:
            if l[j] <= stop:
                exit_px, exit_j = min(stop, o[j]), j
                break
            if j + 1 < n and (c[j] < sma20[j] or j - i >= cfg.max_bars):
                exit_px, exit_j = o[j + 1], j + 1
                break
            j += 1
        if exit_px is None:
            break  # صفقة ما زالت مفتوحة
        risk = entry - stop
        r = (exit_px * (1 - 0.0006) - entry * (1 + 0.0006)) / risk
        trades.append(dict(sym=sym, date=idx[i], score=score, rv=rv, wdown=wdown, risk_pct=risk_pct,
                           rr=rr, mkt=ma, r=r, bars=exit_j - i))
        i = exit_j
    return trades


def stats(g):
    r = g["r"]
    if len(r) == 0:
        return dict(n=0, win=np.nan, avgR=np.nan, medR=np.nan, PF=np.nan, totR=np.nan)
    gain, loss = r[r > 0].sum(), -r[r < 0].sum()
    return dict(n=len(r), win=round((r > 0).mean() * 100, 1), avgR=round(r.mean(), 3),
                medR=round(r.median(), 3), PF=round(gain / loss, 2) if loss > 0 else np.inf,
                totR=round(r.sum(), 1))


def table(df, by, title):
    print(f"\n--- {title} ---")
    rows = []
    for k, g in df.groupby(by, observed=True):
        rows.append(dict(group=k, **stats(g)))
    print(pd.DataFrame(rows).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--period", default="10y")
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--max-stop-pct", type=float, default=8.0)
    ap.add_argument("--slip", type=float, default=0.01)
    ap.add_argument("--max-bars", type=int, default=40)
    ap.add_argument("--out", default="backtest_trades.csv")
    cfg = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= 150}
    print(f"أسهم محمّلة: {len(data)}  | من {min(v.index[0] for v in data.values()).date()} إلى {max(v.index[-1] for v in data.values()).date()}")
    mk = market_proxy(data)

    trades = []
    for sym, df in data.items():
        trades += simulate(sym, df, mk, cfg)
    tr = pd.DataFrame(trades)
    if tr.empty:
        print("لا صفقات.")
        return 0
    tr.to_csv(cfg.out, index=False, encoding="utf-8-sig")
    tr["grade"] = pd.cut(tr.score, [-1, 44, 69, 200], labels=["🔴 ضعيف <45", "🟠 متوسط 45-69", "🟢 قوي 70+"])
    tr["quartile"] = pd.qcut(tr.score, 4, duplicates="drop")
    tr["year"] = pd.to_datetime(tr.date).dt.year
    tr["period"] = np.where(tr.year >= 2023, "2023 فما بعد", "قبل 2023")

    print("\n=== الكل ===")
    print(stats(tr))
    table(tr, "grade", "حسب لون الدرجة")
    table(tr, "quartile", "حسب ربع الدرجة")
    table(tr, "period", "حسب الفترة")
    table(tr[tr.grade == "🟢 قوي 70+"], "period", "الأخضر فقط حسب الفترة")
    table(tr, tr.wdown.map({True: "أسبوعي هابط", False: "أسبوعي صاعد"}).fillna("غير معروف"), "الاتجاه الأسبوعي")
    table(tr, pd.cut(tr.rv, [0, 1.5, 2, 3, 100], labels=["<1.5", "1.5-2", "2-3", "3+"]), "حجم التداول × المتوسط")
    table(tr, pd.cut(tr.risk_pct, [0, 4, 6, 8], labels=["≤4%", "4-6%", "6-8%"]), "بُعد الوقف")
    table(tr, tr.rr.map(lambda x: "لا مقاومة قريبة" if pd.isna(x) else ("<1R" if x < 1 else ("1-2R" if x < 2 else "2R+"))), "المجال قبل المقاومة")
    table(tr, tr.mkt.map({True: "السوق فوق SMA50", False: "السوق تحت SMA50"}).fillna("غير معروف"), "حالة السوق (بديل)")
    print("\nمتوسط مدة الصفقة (شمعات):", round(tr.bars.mean(), 1))

    # ---- تحليل أعمق ----
    table(tr, "year", "حسب السنة")
    tr["combo"] = np.where((tr.wdown == False) & (tr.mkt == True), "أسبوعي صاعد + سوق فوق", "غير ذلك")
    table(tr, ["period", "combo"], "الفترة × (أسبوعي صاعد + سوق فوق)")
    tr["rvb"] = pd.cut(tr.rv, [0, 1.5, 2, 3, 100], labels=["<1.5", "1.5-2", "2-3", "3+"])
    tr["wk"] = tr.wdown.map({True: "هابط", False: "صاعد"}).fillna("؟")
    tr["mk"] = tr.mkt.map({True: "سوق فوق", False: "سوق تحت"}).fillna("؟")
    late = tr[tr.year >= 2023]
    table(late, "wk", "2023+: الاتجاه الأسبوعي")
    table(late, "mk", "2023+: حالة السوق (بديل)")
    table(late, "rvb", "2023+: حجم التداول")
    table(tr, ["wk", "mk"], "الأسبوعي × السوق (الكل)")
    table(late, ["wk", "mk"], "الأسبوعي × السوق (2023+)")
    # تقييم مبسط جديد مبني على العوامل التي ظهر أثرها
    tr["s2"] = (tr.wk == "صاعد").astype(int) * 40 + (tr.mk == "سوق فوق").astype(int) * 40 + tr.rvb.map({"<1.5": 0, "1.5-2": 10, "2-3": 20, "3+": 5}).astype(float)
    tr["g2"] = pd.cut(tr.s2, [-1, 39, 79, 200], labels=["ضعيف", "متوسط", "قوي"])
    table(tr, "g2", "التقييم المبسط الجديد (الكل)")
    table(tr[tr.year >= 2023], "g2", "التقييم المبسط الجديد (2023+)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
