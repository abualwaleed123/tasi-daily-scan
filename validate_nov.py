#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""حالات جديدة من شرح 1 نوفمبر (فيديو 5): الراجحي 1120 يومي: قمة آخر بيعية 59.80، أسبوعي 61.45، وتاسي أسبوعي 10215."""
import sys
import pandas as pd
import tasi_scanner as T
import triple_power as TP
import validate_v2 as V
from validate_v3 import levels_v3

CASES = [("1120", "D", 59.80), ("1120", "W", 61.45), ("^TASI", "W", 10215.0), ("^TASI", "D", None)]
ASOFS = ["2026-10-28", "2026-10-29", "2026-10-30", "2026-11-01"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    data = T.fetch_yahoo(["1120"], period="5y")
    import yfinance as yf
    ix = yf.download("^TASI.SR", period="5y", interval="1d", auto_adjust=False, progress=False)
    if isinstance(ix.columns, pd.MultiIndex):
        ix.columns = ix.columns.get_level_values(0)
    ix = T._clean(ix)
    if len(ix) > 0:
        data["^TASI"] = ix
    for t, d in data.items():
        print(t, d.index[-1].date(), len(d))
    models = {"v2": lambda b: TP.levels_v2(b, 0.5, 0.01, keep_lv=True),
              "v3 0.55": lambda b: levels_v3(b, 0.55, 0.01, "last", ge=True)}
    d1120 = data["1120"].loc["2026-10-12":"2026-11-05", ["open", "high", "low", "close"]]
    print("BARS1120"); print(d1120.round(2).to_string())
    CASES_ = [c for c in CASES if c[0] != "^TASI"]
    for (t, tf, val) in CASES_[:0]:
        if t not in data:
            print(t, "لا بيانات"); continue
        for asof in ASOFS:
            for live in ((False, True) if tf == "W" else (False,)):
                b = V.bars_for(data[t], tf, asof, live)
                if len(b) < 12: continue
                row = []
                for name, fn in models.items():
                    r = fn(b).iloc[-1]
                    row.append(f"{name}: pos={bool(r.pos)} level={None if pd.isna(r.level) else round(float(r.level), 2)} stop={None if pd.isna(r.stop_cur) else round(float(r.stop_cur), 2)}")
                print(t, tf, "المنشور", val, "| asof", asof, "live" if live else "مكتمل", "| آخر شمعة", b.index[-1].date(), "|", " || ".join(row))

if __name__ == "__main__":
    main()
