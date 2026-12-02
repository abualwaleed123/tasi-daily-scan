# -*- coding: utf-8 -*-
"""تعريفات الاستراتيجيات الست (مصدر واحد للماسح وللاختبار التاريخي)."""
import numpy as np
import pandas as pd


def rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def build_from_prepared(d, cfg):
    """يرجع قاموسًا: اسم الاستراتيجية -> (setup, stop_series, exit_spec). d = نتيجة prepare()."""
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
    return out
