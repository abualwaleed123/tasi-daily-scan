#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""جدول متابعة أسهم صندوق التوزيعات: حالة القوة الرقمية للأطر الثلاثة + المتوسطات (معلومة فقط)."""
import sys

import pandas as pd
import yfinance as yf

import triple_power as TP

HOLD = {
    "1120.SR": "الراجحي", "7010.SR": "STC", "2222.SR": "أرامكو", "2170.SR": "اللجين",
    "ADNOCDIST.AE": "أدنوك للتوزيع", "ALEFEDT.AE": "ألف للتعليم", "EMAAR.DU": "إعمار",
}


def fetch(t):
    d = yf.download(t, period="5y", interval="1d", auto_adjust=False, progress=False, threads=False)
    if d is None or len(d) == 0:
        return None
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    d.index = pd.to_datetime(d.index).tz_localize(None)
    return d


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    rows = []
    for t, n in HOLD.items():
        d = fetch(t)
        if d is None or len(d) < 150:
            print(f"{t} {n}: لا بيانات كافية")
            continue
        tp = TP.current_levels(d)
        c = d.close
        sma50, sma200 = c.rolling(50).mean().iloc[-1], c.rolling(200).mean().iloc[-1]
        hi52 = d.high.tail(252).max()
        r = dict(sym=t, name=n, date=str(d.index[-1].date()), close=round(float(c.iloc[-1]), 2), agree=tp["agree_pos"],
                 d="✅" if tp["d_pos"] else "❌", w="✅" if tp["w_pos"] else "❌", m="✅" if tp["m_pos"] else "❌",
                 d_lv=round(tp["d_level"], 2) if tp["d_level"] else None,
                 w_lv=round(tp["w_level"], 2) if tp["w_level"] else None,
                 m_lv=round(tp["m_level"], 2) if tp["m_level"] else None,
                 w_stop=round(tp["w_stop"], 2) if tp["w_stop"] else None,
                 vs50="فوق" if c.iloc[-1] > sma50 else "تحت", vs200="فوق" if c.iloc[-1] > sma200 else "تحت",
                 from_high=round((c.iloc[-1] / hi52 - 1) * 100, 1))
        rows.append(r)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))
    Path = __import__("pathlib").Path
    Path("data").mkdir(exist_ok=True)
    out.to_csv("data/fund_watch.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
