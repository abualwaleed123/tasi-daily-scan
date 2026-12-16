import sys
import pandas as pd
import tasi_scanner as T
sys.stdout.reconfigure(encoding="utf-8")
tk = T.load_universe("universe.csv")["ticker"].tolist()
data = {k: v for k, v in T.fetch_yahoo(tk, period="2y").items() if len(v) >= 200}
C = pd.DataFrame({k: v.close for k, v in data.items()}).sort_index()
C = C[C.notna().mean(axis=1) > 0.8]
V = pd.DataFrame({k: v.volume for k, v in data.items()}).reindex(C.index)
C = C.ffill()
TURN = (C * V).rolling(20).mean()
i = len(C) - 1
skip, L = 21, 126
mom = C.iloc[i - skip] / C.iloc[i - skip - L] - 1
ok = (TURN.iloc[i] >= 3_000_000) & mom.notna()
top = mom[ok].nlargest(8)
try:
    nm = pd.read_csv("names_ar.csv"); nm = dict(zip(nm.iloc[:, 0].astype(str), nm.iloc[:, 1]))
except Exception: nm = {}
print("آخر تاريخ:", C.index[i].date(), "| أسهم مؤهلة:", int(ok.sum()), "| عدد الأعمدة:", C.shape[1], flush=True)
for t, m in top.items():
    p = C[t].iloc[i]; q = int(6000 // p)
    print(f"LIST {t} | {nm.get(t.replace('.SR',''), '')} | سعر {p:.2f} | عائد6أشهر(بدون آخر شهر) {m*100:5.1f}% | تداول {TURN[t].iloc[i]/1e6:5.1f}م | كمية~6000: {q} سهم = {q*p:,.0f}")
