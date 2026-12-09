#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""اختبار حد جسم الشمعة (body/range) على الحالات المنشورة: الفيديو 3 يقول «ثلاثة أرباع جسم» أي 0.75."""
import sys
import pandas as pd
import tasi_scanner as T
import triple_power as TP
import validate_v2 as V

def evaluate_body(data, bm, size):
    fn = lambda b, _bm, sz: TP.levels_v2(b, bm, sz, keep_lv=True)
    out = {}
    for (t, tf, kind, val) in V.CASES:
        if t not in data:
            out[(t, tf, kind)] = (val, None, False); continue
        best = None; ok = False
        for asof in V.ASOFS:
            for live in ((False, True) if tf == "W" else (False,)):
                b = V.bars_for(data[t], tf, asof, live)
                if len(b) < 12: continue
                g = V.got_value(fn(b, bm, size), kind)
                if best is None or (g is not None and V.close_enough(g, val)): best = g
                if V.close_enough(g, val): ok = True; break
            if ok: break
        out[(t, tf, kind)] = (val, best, ok)
    return out

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    need = sorted({c[0] for c in V.CASES})
    data = T.fetch_yahoo(need, period="5y")
    for t in [t for t in need if t not in data]:
        data.update(T.fetch_yahoo([t], period="5y"))
    kinds = ("neg", "lv", "sl", "negL", "negR")
    rows = []; store = {}
    for bm in (0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        for sz in (0.010, 0.015):
            r = evaluate_body(data, bm, sz); store[(bm, sz)] = r
            row = dict(body=bm, size=sz); tot = 0
            for k in kinds:
                it = [v for (t, tf, kk), v in r.items() if kk == k]
                m = sum(1 for v in it if v[2]); row[k] = f"{m}/{len(it)}"; tot += m
            row["total"] = tot; rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    a = store[(0.50, 0.010)]; b = store[(0.75, 0.010)]
    print("\n=== فروق 0.50 مقابل 0.75 (حد حجم 1%) ===")
    for k in a:
        if a[k][2] != b[k][2]:
            print(k, "المنشور", a[k][0], "| 0.50:", None if a[k][1] is None else round(a[k][1], 2), a[k][2],
                  "| 0.75:", None if b[k][1] is None else round(b[k][1], 2), b[k][2])

if __name__ == "__main__":
    main()
