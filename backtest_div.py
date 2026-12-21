#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""اختبار مكونات مؤشر على نمط Nebula: التباعد الصعودي (RSI, MACD hist, OBV, MFI, CCI) وSuperTrend.
الفرضية (قبل النتائج): التباعد لا يتفوق على الشاهد (أي قاع سعري مؤكد بلا تباعد)، وSuperTrend لا يربح بعد 2023.
قاع سعري: أدنى low بين 5 شموع قبل وبعد، يُؤكَّد بعد 5 شموع (بلا نظر للمستقبل). تباعد صعودي: قاع أدنى من القاع السابق (خلال 60 شمعة)
والمؤشر أعلى. k = عدد المؤشرات المتباعدة (1..5). شاهد: قاع مؤكد بلا اشتراط تباعد. SuperTrend(10,3) انقلاب للصعود.
الدخول افتتاح اليوم التالي للتأكيد، الوقف الأدنى من (قاع الإشارة) و(الإغلاق-1.5ATR)، بُعد 1%-10%، الخروج: الوقف أو انقلاب SuperTrend للهبوط (افتتاح التالي) أو 40 يومًا.
سيولة >=1 مليون، تكلفة 0.06% للجهة، بلا قيد مراكز."""
import sys
import numpy as np
import pandas as pd
import backtest_strategies as B
import tasi_scanner as T
from backtest_levels import COST
from backtest_improve import rr
from backtest_pb import rsi14, market_proxy

MIN_TURN = 1_000_000; W = 5


def supertrend(df, n=10, m=3.0):
    h, l, c = df.high.values, df.low.values, df.close.values
    tr = np.maximum(h - l, np.maximum(abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])))
    atr = pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().values
    hl2 = (h + l) / 2; ub = hl2 + m * atr; lb = hl2 - m * atr
    d = np.ones(len(c), int); fu = ub.copy(); fl = lb.copy()
    for i in range(1, len(c)):
        fu[i] = ub[i] if ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1] else fu[i - 1]
        fl[i] = lb[i] if lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1] else fl[i - 1]
        d[i] = 1 if (d[i - 1] == -1 and c[i] > fu[i - 1]) else (-1 if (d[i - 1] == 1 and c[i] < fl[i - 1]) else d[i - 1])
    return d


def inds(df):
    c, h, l, v = df.close, df.high, df.low, df.volume.astype(float)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    obv = (np.sign(c.diff().fillna(0)) * v).cumsum()
    tp = (h + l + c) / 3; mf = tp * v
    pos = mf.where(tp > tp.shift(), 0).rolling(14).sum(); neg = mf.where(tp < tp.shift(), 0).rolling(14).sum()
    mfi = 100 - 100 / (1 + pos / neg.replace(0, np.nan))
    ma = tp.rolling(20).mean(); md = (tp - ma).abs().rolling(20).mean()
    cci = (tp - ma) / (0.015 * md)
    return [rsi14(c).values, hist.values, obv.values, mfi.values, cci.values]


def run_symbol(s, df, mkt_ok):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close")); n = len(df); idx = df.index
    tr = pd.concat([df.high - df.low, (df.high - df.close.shift()).abs(), (df.low - df.close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().values; turn = (df.close * df.volume).rolling(20).mean().values
    sma50 = df.close.rolling(50).mean().values
    st = supertrend(df); I = inds(df)
    piv = [i for i in range(W, n - W) if l[i] == l[i - W:i + W + 1].min() and l[i - 1] > l[i] or False]
    piv = [i for i in range(W, n - W) if l[i] <= l[i - W:i + W + 1].min()]
    sig = {}  # day -> (k, kind)
    for a, p in enumerate(piv):
        day = p + W
        if day >= n - 2 or turn[day] < MIN_TURN or np.isnan(atr[day]): continue
        k = 0
        if a > 0 and p - piv[a - 1] <= 60 and l[p] < l[piv[a - 1]]:
            q = piv[a - 1]
            k = sum(1 for x in I if not (np.isnan(x[p]) or np.isnan(x[q])) and x[p] > x[q])
        sig[day] = (k, "pivot", p)
    rows = []
    def trade(i, p_low, kind, k):
        entry = o[i + 1]
        stop = T.round_down(min(p_low, c[i] - 1.5 * atr[i]))
        if np.isnan(stop) or entry <= stop: return None
        risk = entry - stop
        if risk / entry < 0.01 or risk / entry > 0.10: return None
        j = i + 1
        while j < n - 1:
            if l[j] <= stop: return rr(min(stop, o[j]), entry, risk), j
            if st[j] == -1: return rr(o[j + 1], entry, risk), j + 1
            if j - i >= 40: return rr(c[j], entry, risk), j
            j += 1
        return None
    free = {}
    for kind in ("شاهد: قاع مؤكد", "تباعد k>=1", "تباعد k>=2", "تباعد k>=3", "SuperTrend انقلاب صاعد"):
        free[kind] = 0
    days = sorted(sig)
    for day in days:
        k, _, p = sig[day]
        for kind, ok in (("شاهد: قاع مؤكد", True), ("تباعد k>=1", k >= 1), ("تباعد k>=2", k >= 2), ("تباعد k>=3", k >= 3)):
            if not ok or day < free[kind]: continue
            r = trade(day, l[p], kind, k)
            if r is None: continue
            rows.append(dict(sym=s, date=idx[day], r=r[0], cfg=kind, mk=bool(mkt_ok[day]))); free[kind] = r[1] + 1
    kind = "SuperTrend انقلاب صاعد"
    for i in range(60, n - 2):
        if st[i] == 1 and st[i - 1] == -1 and turn[i] >= MIN_TURN and not np.isnan(atr[i]) and i >= free[kind]:
            r = trade(i, l[max(0, i - 10):i + 1].min(), kind, 0)
            if r is None: continue
            rows.append(dict(sym=s, date=idx[i], r=r[0], cfg=kind, mk=bool(mkt_ok[i]))); free[kind] = r[1] + 1
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tk = T.load_universe("universe.csv")["ticker"].tolist()
    data = {k: v for k, v in T.fetch_yahoo(tk, period="10y").items() if len(v) >= 300}
    print("أسهم:", len(data))
    mkt, msma = market_proxy(data)
    rows = []
    for s, df in data.items():
        ok = (mkt.reindex(df.index, method="ffill") > msma.reindex(df.index, method="ffill")).fillna(False).values
        rows += run_symbol(s, df, ok)
    tr = pd.DataFrame(rows); tr["year"] = pd.to_datetime(tr.date).dt.year
    for title, sub in (("بلا فلتر سوق", tr), ("السوق فوق متوسطه فقط", tr[tr.mk])):
        print(f"\n===== {title} =====")
        for k in ["شاهد: قاع مؤكد", "تباعد k>=1", "تباعد k>=2", "تباعد k>=3", "SuperTrend انقلاب صاعد"]:
            g = sub[sub.cfg == k]; line = f"{k:26s}"
            for pn, gg in (("الكل", g), ("حتى2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]), ("2025-26", g[g.year >= 2025])):
                if len(gg) == 0: line += f" | {pn}: -"; continue
                st = B.stats(gg.r); line += f" | {pn}: n={st['n']} PF={st['PF']} avgR={st['avgR']}"
            print(line)
    print("\nتنبيه: بلا انزلاق وبلا قيد مراكز، تحيز البقاء، عدد المقارنات كبير: اعتبر الفروق الصغيرة ضجيجًا. الحكم بفترة 2023+.")


if __name__ == "__main__":
    main()
