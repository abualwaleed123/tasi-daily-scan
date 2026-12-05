#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
التحقق من حساب نقاط العودة مقابل مستويات منشورة (صور المستخدم من حساب المدرسة بتاريخ 2-3 ديسمبر 2026).
يجرّب شبكة معاملات (حد الجسم، حد الحجم) ويطبع عدد المطابقات لكل تركيبة، ثم يفصّل عدم المطابقة للأفضل.
"""
import sys

import pandas as pd

import tasi_scanner as T
import triple_power as TP

MONTHLY = {"2020": 116.80, "2010": 50.15, "1010": 20.90, "4338": 6.14, "2080": 64.25,
           "8200": 28.30, "4163": 39.00, "8010": 98.53, "6020": 11.98}
WEEKLY = {"1030": 11.80, "4019": 12.57, "4350": 6.53, "2020": 118.20, "4262": 21.47, "2223": 109.40,
          "4349": 7.34, "1834": 4.49, "1020": 11.34, "2070": 25.18, "3091": 4.35, "4326": 5.17,
          "7040": 80.45, "8050": 6.60, "8060": 11.14, "6013": 68.00}
TASI_WEEKLY = 10069.03   # قمة أسبوع 22-26 نوفمبر (ذكرها صاحب الحساب كمستوى 10069)


def last_level(df, rule, asof, body, size):
    d = df[df.index <= pd.Timestamp(asof)]
    bars, _ = TP.resample_complete(d, rule)
    if len(bars) < 12:
        return None
    lv = TP.levels(bars, body, size)
    v = lv.level.iloc[-1]
    return None if pd.isna(v) else float(v)


def ok(a, b):
    return a is not None and abs(a - b) <= max(0.011, 0.0006 * b)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    need = sorted(set(MONTHLY) | set(WEEKLY))
    data = T.fetch_yahoo(need, period="10y")
    idx = T.fetch_index()
    for t in [t for t in need if t not in data]:
        part = T.fetch_yahoo([t], period="10y")
        data.update(part)
    miss = [t for t in need if t not in data]
    print("بدون بيانات:", miss)
    if idx is not None and len(idx):
        data["^TASI"] = idx
    grid = [(b, s) for b in (0.5,) for s in (0.0, 0.01, 0.015, 0.017, 0.018, 0.019, 0.0198, 0.02, 0.025)]
    rows = []
    for b, s in grid:
        m = sum(ok(last_level(data[t], "M", "2026-12-02", b, s), v) for t, v in MONTHLY.items() if t in data)
        w1 = sum(ok(last_level(data[t], "W", "2026-11-19", b, s), v) for t, v in WEEKLY.items() if t in data)
        w2 = sum(ok(last_level(data[t], "W", "2026-11-26", b, s), v) for t, v in WEEKLY.items() if t in data)
        o_, h_, l_, c_ = 10050.13, 10069.03, 9872.48, 9923.65
        rg_ = h_ - l_
        tw = int((c_ < o_) and ((o_ - c_) / rg_ > b) and (rg_ >= s * c_))
        rows.append(dict(body=b, size=s, monthly=f"{m}/{len(MONTHLY)}", weekly_to_1119=f"{w1}/{len(WEEKLY)}",
                         weekly_to_1126=f"{w2}/{len(WEEKLY)}", tasi=tw, total=m + max(w1, w2) + tw))
    res = pd.DataFrame(rows).sort_values("total", ascending=False)
    print("\n=== نتائج الشبكة (عدد المستويات المطابقة) ===")
    print(res.to_string(index=False))
    best = res.iloc[0]
    b, s = float(best.body), float(best["size"])
    asof_w = "2026-11-19" if int(best.weekly_to_1119.split("/")[0]) >= int(best.weekly_to_1126.split("/")[0]) else "2026-11-26"
    print(f"\n=== تفصيل أفضل تركيبة: body>{b}  size>={s}  أسبوعي حتى {asof_w} ===")
    for name, tbl, rule, asof in (("شهري", MONTHLY, "M", "2026-12-02"), ("أسبوعي", WEEKLY, "W", asof_w)):
        for t, v in tbl.items():
            if t not in data:
                print(f"{name} {t}: لا بيانات")
                continue
            got = last_level(data[t], rule, asof, b, s)
            print(f"{name} {t}: المنشور {v:.2f}  حسابي {got if got is None else round(got, 2)}  {'✓' if ok(got, v) else '✗'}")
    print("\n=== تشخيص الأسبوعي غير المطابق: آخر 12 شمعة (نهاية، فتح، أعلى، أدنى، إغلاق، نسبة الجسم، معتمدة) ===")
    for t, v in WEEKLY.items():
        if t not in data:
            continue
        got = last_level(data[t], "W", asof_w, b, s)
        if ok(got, v):
            continue
        d = data[t][data[t].index <= pd.Timestamp(asof_w)]
        bars, _ = TP.resample_complete(d, "W")
        lv = TP.levels(bars, b, s)
        print(f"-- {t}: المنشور {v}  حسابي {got}")
        tail = bars.tail(12).copy()
        tail["body"] = ((tail.open - tail.close) / (tail.high - tail.low)).round(2)
        tail["appr"] = lv.approved.tail(12).values
        print(tail[["open", "high", "low", "close", "body", "appr"]].round(2).to_string())
    if "^TASI" in data:
        got = last_level(data["^TASI"], "W", "2026-11-26", b, s)
        print(f"تاسي أسبوعي: المنشور {TASI_WEEKLY}  حسابي {got if got is None else round(got, 2)}  {'✓' if ok(got, TASI_WEEKLY) else '✗'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
