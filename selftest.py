# اختبار ذاتي بدون إنترنت: يولّد بيانات اصطناعية ويتأكد من منطق الإشارات
import shutil, tempfile
from pathlib import Path
import numpy as np, pandas as pd
import tasi_scanner as T

rng = np.random.default_rng(1)
dates = pd.bdate_range(end="2026-12-01", periods=320, freq="C", weekmask="Sun Mon Tue Wed Thu")

def mk(close, vol, wig=0.004):
    close = np.asarray(close, float)
    o = np.r_[close[0], close[:-1]]
    h = np.maximum(o, close) * (1 + wig)
    l = np.minimum(o, close) * (1 - wig)
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": close, "Volume": vol}, index=dates)

n = len(dates)
base = 20 + np.cumsum(rng.normal(0.02, 0.15, n))
vol = rng.integers(400_000, 600_000, n).astype(float)

# A: اختراق اليوم بحجم كبير
a = base.copy(); a[-1] = a[-21:-1].max() * 1.03; va = vol.copy(); va[-1] = 3_000_000
# B: قريب من الاختراق (1% تحت القمة)، حجم عادي
b = np.r_[np.linspace(15, 22, n - 25), np.full(25, 22.0)]; b[-1] = 21.95
b[-12] = 22.3  # قمة
# C: هابط
c = np.linspace(40, 20, n)
# D: اختراق أمس وثبات اليوم
d = base.copy(); d[-2] = d[-22:-2].max() * 1.03; d[-1] = d[-2] * 1.002; vd = vol.copy(); vd[-2] = 3_000_000
# P: صفقة مفتوحة تحت SMA20
p = base.copy(); p[-1] = p[-30:].mean() * 0.9

tmp = Path(tempfile.mkdtemp())
for sym, ser, v in [("1001", a, va), ("1002", b, vol), ("1003", c, vol), ("1004", d, vd), ("1005", p, vol)]:
    mk(ser, v).to_csv(tmp / f"{sym}.csv")
mk(np.linspace(9000, 10500, n), vol).to_csv(tmp / "TASI.csv")
pd.DataFrame({"ticker": ["1001", "1002", "1003", "1004"], "company": ["BreakoutCo", "NearCo", "DownCo", "CarriedCo"]}).to_csv(tmp / "u.csv", index=False)
pd.DataFrame({"symbol": ["1005"], "entry": [round(float(p[-30:].mean()), 2)], "stop": [round(float(p[-30:].mean()) * 0.8, 2)], "qty": [100],
              "entry_date": ["2026-10-01"]}).to_csv(tmp / "pos.csv", index=False)

# اختبارات الدوال
assert T.tick_size(10) == 0.01 and T.tick_size(49.16) == 0.02 and T.tick_size(60) == 0.05 and T.tick_size(600) == 0.5
assert T.round_up(49.161) == 49.18 and T.round_down(49.19) == 49.18 and T.round_up(626.1) == 626.5

rc = T.main(["--csv-dir", str(tmp), "--universe", str(tmp / "u.csv"), "--positions", str(tmp / "pos.csv"), "--out", str(tmp / "rep")])
assert rc == 0
rep = pd.read_csv(next((tmp / "rep").glob("*.csv")), dtype={"sym": str})
print(rep[["sym", "list", "status", "close", "entry_cap", "stop", "qty", "risk_sar"]].to_string())
sigs = set(rep[rep.list == "signal"].sym); nears = set(rep[rep.list == "near"].sym)
assert "1001" in sigs, "الاختراق الجديد لم يُلتقط"
assert "1004" in sigs, "إشارة الأمس لم تُلتقط"
assert "1003" not in sigs | nears, "السهم الهابط ظهر"
assert "1002" in nears, "القريب من الاختراق لم يظهر"
assert (rep[rep.list == "signal"].risk_sar <= 1000).all(), "تجاوز سقف المخاطرة"
assert (rep[rep.list == "signal"].qty * rep[rep.list == "signal"].entry_cap <= 17000).all(), "تجاوز سقف المركز"
txt = next((tmp / "rep").glob("*.txt")).read_text(encoding="utf-8")
assert "SMA20" in txt and "هذا ليس توصية استثمارية" in txt
rc = T.main(["--csv-dir", str(tmp), "--universe", str(tmp / "u.csv"), "--positions", str(tmp / "pos.csv"), "--out", str(tmp / "pub"), "--public"])
pub = (tmp / "pub" / "index.html").read_text(encoding="utf-8")
assert "1005" not in pub, "الوضع العام كشف الصفقات"
assert "1001" in pub
print("ALL TESTS PASSED")
shutil.copytree(tmp / "rep", "/tmp/sample_report", dirs_exist_ok=True)
