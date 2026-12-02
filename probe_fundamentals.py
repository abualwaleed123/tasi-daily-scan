# -*- coding: utf-8 -*-
"""فحص أعمدة البيانات المالية المتاحة في ماسح TradingView للسوق السعودي (قراءة فقط)."""
import requests

URL = "https://scanner.tradingview.com/ksa/scan"
TICKERS = ["TADAWUL:7203", "TADAWUL:2010", "TADAWUL:3040", "TADAWUL:4030", "TADAWUL:2284", "TADAWUL:1120"]
CANDS = ["return_on_equity", "return_on_assets", "debt_to_equity", "net_margin", "gross_margin", "operating_margin",
         "price_earnings_ttm", "price_book_fq", "earnings_per_share_diluted_ttm", "earnings_per_share_diluted_yoy_growth_ttm",
         "total_revenue_yoy_growth_ttm", "free_cash_flow_ttm", "current_ratio", "dividend_yield_recent", "market_cap_basic",
         "total_debt", "net_income", "sector", "industry", "Perf.3M", "Perf.6M", "Perf.Y"]
ok = []
for c in CANDS:
    try:
        r = requests.post(URL, json={"symbols": {"tickers": TICKERS}, "columns": ["name", c]},
                          headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        if r.status_code != 200:
            print(f"{c}: HTTP {r.status_code} {r.text[:80]}")
            continue
        vals = [row["d"][1] for row in r.json().get("data", [])]
        print(f"{c}: {vals}")
        ok.append(c)
    except Exception as ex:
        print(f"{c}: ERR {ex}")
print("OK:", ok)
