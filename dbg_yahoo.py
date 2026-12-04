import sys
sys.path.insert(0, ".")
import pandas as pd
import tasi_scanner as T
d = T.fetch_yahoo(["4262", "2020"], period="1y")
for k, v in d.items():
    print(k)
    print(v.loc["2026-11-10":"2026-11-20"].to_string())
