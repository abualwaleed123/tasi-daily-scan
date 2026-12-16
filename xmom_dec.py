import sys
import pandas as pd
import tasi_scanner as T
sys.stdout.reconfigure(encoding="utf-8")
tk = T.load_universe("universe.csv")["ticker"].tolist()
data = {k: v for k, v in T.fetch_yahoo(tk, period="2y").items() if len(v) >= 200}
C = pd.DataFrame({k: v.close for k, v in data.items()}).sort_index()
C = C[C.notna().mean(axis=1) > 0.8]
O = pd.DataFrame({k: v.open for k, v in data.items()}).reindex(C.index)
V = pd.DataFrame({k: v.volume for k, v in data.items()}).reindex(C.index)
C = C.ffill(); TURN = (C * V).rolling(20).mean()
nm = pd.read_csv("names_ar.csv"); nm = dict(zip(nm.iloc[:, 0].astype(str), nm.iloc[:, 1]))
last = len(C) - 1
e0 = C.index.get_indexer([pd.Timestamp("2026-12-01")], method="bfill")[0]
sig = e0 - 1
print("تاريخ الدخول:", C.index[e0].date(), "| آخر إغلاق:", C.index[last].date(), "| تاريخ الإشارة:", C.index[sig].date(), flush=True)
def mom_at(i):
    m = C.iloc[i - 21] / C.iloc[i - 21 - 126] - 1
    ok = (TURN.iloc[i] >= 3_000_000) & m.notna()
    return m[ok].nlargest(8).index.tolist()
def report(tag, names):
    rs = []
    for t in names:
        r = C[t].iloc[last] / O[t].iloc[e0] - 1
        rs.append(r)
        print(f"{tag} {t} | {nm.get(t.replace('.SR',''), '')} | دخول {O[t].iloc[e0]:.2f} -> {C[t].iloc[last]:.2f} | {r*100:+.1f}%", flush=True)
    avg = sum(rs) / len(rs)
    print(f"{tag} المتوسط المتساوي: {avg*100:+.2f}% | بعد رسوم 0.15% لكل جهة: {(avg-0.003)*100:+.2f}% | على 51 ألف: {51000*(avg-0.003):+,.0f} ريال", flush=True)
now = mom_at(last)
sigl = mom_at(sig)
print("A= أسهم القائمة المعروضة (ترتيب 14 ديسمبر) لو اشتريناها 1 ديسمبر")
report("A", now)
print("B= القائمة الفعلية بحسب القاعدة (ترتيب إغلاق", C.index[sig].date(), ") مشتراة 1 ديسمبر")
report("B", sigl)
b = [(C[t].iloc[last] / O[t].iloc[e0] - 1) for t in C.columns if TURN[t].iloc[sig] >= 3_000_000 and pd.notna(O[t].iloc[e0]) and pd.notna(C[t].iloc[last])]
print(f"M متوسط كل الأسهم السائلة: {sum(b)/len(b)*100:+.2f}% (عدد {len(b)})")
