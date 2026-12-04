#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
خريطة نقاط العودة (معلومة فقط): لكل سهم، نقطة العودة اليومية والأسبوعية والشهرية (قمة آخر شمعة بيعية معتمدة مكتملة)
وحالته في كل إطار والتوافق. إعادة بناء مستنتجة وليست القاعدة الرسمية، وقد أظهر الاختبار التاريخي أنها لا تعطي أفضلية
كمرشّح دخول منذ 2023، فتُستخدم للاطلاع على سياق الأطر الكبرى لا كإشارة.
"""
import argparse
import sys

import pandas as pd

import tasi_scanner as T
import triple_power as TP


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--names-ar", default="names_ar.csv")
    ap.add_argument("--period", default="5y")
    ap.add_argument("--out", default="data/return_map.csv")
    ap.add_argument("--near-w", type=float, default=5.0)
    ap.add_argument("--near-m", type=float, default=3.0)
    cfg = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    uni = T.load_universe(cfg.universe)
    tickers = uni["ticker"].tolist()
    data = T.fetch_yahoo(tickers, period=cfg.period)
    exp = T.expected_session()
    n = T.patch_with_tv(data, exp)
    print(f"أسهم: {len(data)}   مُحدَّث من TradingView: {n}   آخر جلسة متوقعة: {exp}")
    names = dict(zip(uni.ticker, uni.company))
    try:
        ar = pd.read_csv(cfg.names_ar, dtype=str).dropna()
        names.update(dict(zip(ar.ticker, ar.name_ar)))
    except Exception:
        pass
    rows = []
    for sym, df in data.items():
        if len(df) < 300:
            continue
        try:
            r = TP.current_levels(df)
        except Exception as e:  # noqa
            print("تخطي", sym, e, file=sys.stderr)
            continue
        r["ticker"] = sym
        r["name"] = names.get(sym, "")
        rows.append(r)
    m = pd.DataFrame(rows)
    cols = ["ticker", "name", "close", "agree_pos", "d_pos", "d_level", "d_dist_pct", "w_pos", "w_level",
            "w_dist_pct", "m_pos", "m_level", "m_dist_pct"]
    m = m[cols].round(2)
    m.to_csv(cfg.out, index=False, encoding="utf-8-sig")
    print(f"\nالتوافق (عدد الأطر الإيجابية): {m.agree_pos.value_counts().sort_index().to_dict()}")
    show = lambda d: d.to_string(index=False)
    w = m[(~m.w_pos) & (m.w_dist_pct > 0) & (m.w_dist_pct <= cfg.near_w)].sort_values("w_dist_pct")
    print(f"\n=== أسبوعيًا سلبي وأقرب من {cfg.near_w}% إلى نقطة العودة ({len(w)} سهمًا) ===")
    print(show(w[["ticker", "name", "close", "w_level", "w_dist_pct", "m_pos", "d_pos"]].head(40)))
    mo = m[(~m.m_pos) & (m.m_dist_pct > 0) & (m.m_dist_pct <= cfg.near_m)].sort_values("m_dist_pct")
    print(f"\n=== شهريًا سلبي وأقرب من {cfg.near_m}% إلى نقطة العودة ({len(mo)} سهمًا) ===")
    print(show(mo[["ticker", "name", "close", "m_level", "m_dist_pct", "w_pos", "d_pos"]].head(40)))
    t3 = m[m.agree_pos == 3]
    print(f"\n=== توافق إيجابي 3/3 حاليًا ({len(t3)} سهمًا) ===")
    print(show(t3[["ticker", "name", "close", "d_level", "w_level", "m_level"]].head(60)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
