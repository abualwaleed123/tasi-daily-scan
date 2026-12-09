#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""اختبار الحد الأدنى لمدى الشمعة المعتمدة (% من الإغلاق) عند حد جسم 0.55 على الحالات المنشورة."""
import sys
import pandas as pd
import tasi_scanner as T
import validate_v2 as V
from validate_body import evaluate_body

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    need = sorted({c[0] for c in V.CASES})
    data = T.fetch_yahoo(need, period="5y")
    for t in [t for t in need if t not in data]:
        data.update(T.fetch_yahoo([t], period="5y"))
    kinds = ("neg", "lv", "sl", "negL", "negR")
    rows = []; store = {}
    for sz in (0.0, 0.003, 0.005, 0.0075, 0.010, 0.015):
        r = evaluate_body(data, 0.55, sz); store[sz] = r
        row = dict(size=sz); tot = 0
        for k in kinds:
            it = [v for (t, tf, kk), v in r.items() if kk == k]
            m = sum(1 for v in it if v[2]); row[k] = f"{m}/{len(it)}"; tot += m
        row["total"] = tot; rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    a = store[0.0]; b = store[0.010]
    print("\n=== فروق حد الحجم 0 مقابل 1% ===")
    for k in a:
        if a[k][2] != b[k][2]:
            f = lambda x: None if x is None else round(x, 2)
            print(k, "المنشور", a[k][0], "| 0:", f(a[k][1]), a[k][2], "| 1%:", f(b[k][1]), b[k][2])

if __name__ == "__main__":
    main()
