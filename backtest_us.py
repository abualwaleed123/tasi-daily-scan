#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
نفس اختبار الأساس (اختراق 20 يومًا بحجم) وانضغاط بولينجر على أسهم S&P 500 للمقارنة مع السعودي.
تعديلات السوق فقط: الرموز بلا .SR، تيك 0.01، حد السيولة بالدولار (5 مليون يوميًا). باقي القواعد كما هي.
"""
import io
import sys

import pandas as pd
import requests

import backtest_bb as BB
import tasi_scanner as T


def sp500():
    r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    df = pd.read_html(io.StringIO(r.text))[0]
    df["ticker"] = df["Symbol"].astype(str).str.replace(".", "-", regex=False)
    df["company"] = df["Security"]
    return df[["ticker", "company"]]


def fetch_us(tickers, period="10y", chunk=60):
    import time
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        raw = None
        for attempt in range(3):
            try:
                raw = yf.download(part, period=period, interval="1d", group_by="ticker",
                                  auto_adjust=False, threads=True, progress=False)
                if raw is not None and len(raw) > 0:
                    break
            except Exception as e:  # noqa
                print(f"  محاولة {attempt + 1} فشلت: {e}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
        if raw is None or len(raw) == 0:
            continue
        for t in part:
            try:
                d = T._clean(raw[t])
                if len(d) > 0:
                    out[t] = d
            except Exception:
                pass
        print(f"  تم تحميل {min(i + chunk, len(tickers))}/{len(tickers)}", file=sys.stderr)
    return out


def main():
    T.tick_size = lambda p: 0.01
    T.fetch_yahoo = lambda tickers, period="10y", chunk=60: fetch_us(tickers, period, chunk)
    uni = sp500()
    uni.to_csv("universe_us.csv", index=False)
    print(f"قائمة S&P 500: {len(uni)}")
    argv = sys.argv[1:] + ["--universe", "universe_us.csv", "--min-turnover", "5000000"]
    return BB.main(argv)


if __name__ == "__main__":
    sys.exit(main())
