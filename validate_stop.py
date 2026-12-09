#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""فرضية الفيديو 3: الوقف = قاع (أو افتتاح) آخر شمعة شرائية ذات جسم (أخضر) بدل قاع شمعة الاختراق."""
import sys
import numpy as np
import pandas as pd
import tasi_scanner as T
import triple_power as TP
import validate_v2 as V

def cands(b, res, bm):
    o, h, l, c = b.open.values, b.high.values, b.low.values, b.close.values
    rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        body = np.where(rng > 0, (c - o) / rng, 0.0)
    green = (c > o) & (body > bm)
    idx = np.where(green)[0]
    out = {}
    out["brk_low"] = float(res.stop_cur.iloc[-1]) if not pd.isna(res.stop_cur.iloc[-1]) else None
    if len(idx):
        k = idx[-1]
        out["gL"] = float(l[k]); out["gO"] = float(o[k])
        # آخر شمعة خضراء ذات جسم ما عدا الأخيرة (إن كانت الأخيرة هي نفسها شمعة الاختراق)
        if len(idx) > 1:
            k2 = idx[-2]; out["g2L"] = float(l[k2]); out["g2O"] = float(o[k2])
    return out

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sl_cases = [(t, tf, val) for (t, tf, kind, val) in V.CASES if kind == "sl"]
    need = sorted({t for t, _, _ in sl_cases})
    data = T.fetch_yahoo(need, period="5y")
    for t in [t for t in need if t not in data]:
        data.update(T.fetch_yahoo([t], period="5y"))
    tot = {}
    for bm in (0.5, 0.75):
        print(f"\n=== حد جسم الشمعة الخضراء {bm} ===")
        for (t, tf, val) in sl_cases:
            if t not in data: continue
            row = {}
            for asof in V.ASOFS:
                for live in ((False, True) if tf == "W" else (False,)):
                    b = V.bars_for(data[t], tf, asof, live)
                    if len(b) < 12: continue
                    res = TP.levels_v2(b, 0.5, 0.01, keep_lv=True)
                    for k, v in cands(b, res, bm).items():
                        if v is None: continue
                        if V.close_enough(v, val): row[k] = v
                        row.setdefault("_" + k, v)
            hits = [k for k in row if not k.startswith("_")]
            for k in hits: tot[(bm, k)] = tot.get((bm, k), 0) + 1
            print(t, tf, "المنشور", val, "| مطابق:", hits or "-", "| آخر قيم:", {k[1:]: round(v, 2) for k, v in row.items() if k.startswith("_")})
    print("\nمجموع المطابقات من", len(sl_cases), ":", tot)

if __name__ == "__main__":
    main()
