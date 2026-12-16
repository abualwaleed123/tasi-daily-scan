#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""زخم مقطعي شهري على الأسهم السعودية السائلة: شراء أقوى N سهمًا بعائد L شهرًا (مع تخطي آخر شهر أو لا)،
إعادة توازن نهاية كل شهر، دخول/خروج افتتاح اليوم التالي، رسوم+انزلاق لكل جهة على التغير في الأوزان.
مقارنة بمتوسط متساوٍ لنفس الأسهم السائلة. تقسيم: حتى 2022 | 2023+ | 2025-26."""
import sys
import numpy as np
import pandas as pd
import tasi_scanner as T

MIN_TURN = 3_000_000
def stats(r):
    r = r.dropna()
    if len(r) < 6: return "n/a"
    cum = (1 + r).prod() - 1
    ann = (1 + r).prod() ** (12 / len(r)) - 1
    sh = r.mean() / r.std() * np.sqrt(12) if r.std() > 0 else 0
    eq = (1 + r).cumprod(); dd = (eq / eq.cummax() - 1).min()
    return f"m={len(r)} ann={ann*100:5.1f}% cum={cum*100:6.1f}% Sh={sh:4.2f} DD={dd*100:5.1f}%"

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tk = T.load_universe("universe.csv")["ticker"].tolist()
    data = T.fetch_yahoo(tk, period="10y")
    data = {k: v for k, v in data.items() if len(v) >= 300}
    print("أسهم:", len(data))
    C = pd.DataFrame({k: v.close for k, v in data.items()}).sort_index()
    O = pd.DataFrame({k: v.open for k, v in data.items()}).reindex(C.index)
    V = pd.DataFrame({k: v.volume for k, v in data.items()}).reindex(C.index)
    TURN = (C * V).rolling(20).mean()
    px_mkt = (1 + C.pct_change().clip(-0.1, 0.1).mean(axis=1).fillna(0)).cumprod()
    mk_ok = px_mkt > px_mkt.rolling(100).mean()
    idx = C.index
    me = pd.Series(range(len(idx)), index=idx).groupby([idx.year, idx.month]).max().values  # last trading idx of each month
    exe = [i + 1 for i in me if i + 1 < len(idx)]
    sig_i = me[:len(exe)]
    rows = []
    def run(L, skip, N, cost, filt):
        w_prev = pd.Series(0.0, index=C.columns)
        out = {}; bench = {}
        for k in range(len(exe) - 1):
            i = sig_i[k]; e0 = exe[k]; e1 = exe[k + 1]
            if i - skip - L * 21 < 0: continue
            mom = C.iloc[i - skip] / C.iloc[i - skip - L * 21] - 1
            elig = (TURN.iloc[i] >= MIN_TURN) & mom.notna() & O.iloc[e0].notna() & O.iloc[e1].notna()
            if elig.sum() < 2 * N: continue
            r = O.iloc[e1] / O.iloc[e0] - 1
            top = mom[elig].nlargest(N).index
            w = pd.Series(0.0, index=C.columns)
            if (not filt) or mk_ok.iloc[i]:
                w[top] = 1.0 / N
            tc = cost * (w - w_prev).abs().sum()
            out[idx[e0]] = (w * r.fillna(0)).sum() - tc
            bench[idx[e0]] = r[elig].mean()
            w_prev = w
        return pd.Series(out), pd.Series(bench)
    cfgs = [(L, s, N, f) for L in (3, 6, 9, 12) for s in (0, 1) for N in (10, 20) for f in (False, True)]
    if len(sys.argv) > 1: cfgs = [(L, 1, N, False) for L in (6, 9) for N in (4, 5, 6, 8, 10)]
    for cost, label in ((0.0015, "تكلفة 0.15% لكل جهة"),):
        print("\n===", label, "===")
        for (L, s, N, f) in cfgs:
            r, b = run(L, s, N, cost, f)
            if len(r) == 0: continue
            line = f"L={L:2d} skip={s} N={N:2d} filt={int(f)}"
            for nm, lo, hi in (("حتى2022", 1900, 2022), ("2023+", 2023, 2100), ("2025-26", 2025, 2100)):
                m = (r.index.year >= lo) & (r.index.year <= hi)
                line += f" | {nm}: {stats(r[m])}"
            rows.append(line)
            print(line)
        # benchmark once
        r, b = run(6, 1, 10, 0, False)
        print("المعيار (متساوي كل السائل):")
        for nm, lo, hi in (("حتى2022", 1900, 2022), ("2023+", 2023, 2100), ("2025-26", 2025, 2100)):
            m = (b.index.year >= lo) & (b.index.year <= hi)
            print("  ", nm, stats(b[m]))

if __name__ == "__main__":
    main()
