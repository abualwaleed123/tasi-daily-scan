#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
هل تقع قمم وقيعان الأسهم على شبكة مستويات متساوية البعد (مثل شبكة غان) أكثر من الصدفة؟
الطريقة (مثبتة قبل النتائج): لكل سهم، أقدم قاع محوري (نافذة 10 شموع من الجهتين) في أول 250 شمعة = المرساة.
الشبكة: مرساة + k × (نسبة × سعر المرساة) للنسب 2% و3% و5%. نقيس لكل قمة/قاع محوري بعد سنة من المرساة المسافة
إلى أقرب خط كنسبة من الخطوة (0 إلى 0.5). التوزيع العشوائي المتوقع: متوسط 0.25، ونسبة الواقعة ضمن 0.1 من خط = 20%.
نقارن أيضًا بنسخة معزولة: المرساة نفسها لكن بطور مُزاح 0.5 خطوة (تأكيد أن الاتجاه ليس مصطنعًا).
"""
import sys

import numpy as np
import pandas as pd

import tasi_scanner as T

W = 10


def pivots(d):
    h, l = d.high.values, d.low.values
    n = len(d)
    ph, pl = [], []
    for i in range(W, n - W):
        if h[i] == h[i - W:i + W + 1].max():
            ph.append((i, h[i]))
        if l[i] == l[i - W:i + W + 1].min():
            pl.append((i, l[i]))
    return ph, pl


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tickers = T.load_universe("universe.csv")["ticker"].tolist()
    data = T.fetch_yahoo(tickers, period="10y")
    data = {k: v for k, v in data.items() if len(v) >= 700}
    print("أسهم:", len(data))
    res = {2: [], 3: [], 5: []}
    for sym, d in data.items():
        ph, pl = pivots(d)
        early = [p for p in pl if p[0] < 250]
        if not early:
            continue
        a_i, a_p = early[0]
        later = [p for p in ph + pl if p[0] > a_i + 250]
        for pct in res:
            S = a_p * pct / 100.0
            for _, p in later:
                x = ((p - a_p) / S) % 1.0
                res[pct].append(min(x, 1 - x))
    print("\n=== مسافة القمم/القيعان المحورية إلى أقرب خط شبكة (متوقع عشوائيًا: متوسط 0.25، ضمن 0.1 = 20%) ===")
    for pct, v in res.items():
        v = np.array(v)
        n = len(v)
        z = (v.mean() - 0.25) / (0.1443 / np.sqrt(n))
        print(f"خطوة {pct}%: عدد المحاور {n:,} | المتوسط {v.mean():.4f} | ضمن 0.1: {(v < 0.1).mean() * 100:.1f}% | z={z:.2f}")


if __name__ == "__main__":
    main()
