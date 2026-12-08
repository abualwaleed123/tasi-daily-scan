#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""فحص أسهم محددة بمستويات القوة الرقمية (يومي/أسبوعي/شهري) وإشارة اختراق المستويات. معلومة فقط."""
import sys

import numpy as np
import pandas as pd

import tasi_scanner as T
import triple_power as TP

COLS = ["open", "high", "low", "close"]


def fm(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def show(df, sym):
    close = float(df.close.iloc[-1])
    print(f"\n=== {sym} | آخر تاريخ {df.index[-1].date()} | إغلاق {fm(close)}")
    rd = TP.levels_v2(df[COLS], 0.5, 0.01, keep_lv=True)
    d = rd.iloc[-1]
    wb, comp = TP.resample_complete(df, "W")
    rw = TP.levels_v2(wb[COLS], 0.5, 0.01, keep_lv=True)
    w = rw.iloc[-1]
    mb, _ = TP.resample_complete(df, "M")
    rm = TP.levels_v2(mb[COLS], 0.5, 0.01, keep_lv=True)
    m = rm.iloc[-1]
    for tag, x in (("يومي", d), ("أسبوعي", w), ("شهري", m)):
        pos = bool(x.pos)
        lv, rg, st = float(x.level), float(x.sell_range), float(x.stop_cur)
        if pos:
            tg = [fm(lv + n * rg) for n in (1, 2, 3)]
            print(f"{tag}: إيجابي | قمة الشمعة البيعية {fm(lv)} مداها {fm(rg)} | وقف {fm(st)} | أهداف {tg}")
        else:
            print(f"{tag}: سلبي | عودة الإيجابية فوق {fm(lv)} ({(lv / close - 1) * 100:+.1f}% عن الإغلاق)")
    print("انقلاب اليومي اليوم:", bool(d.flip), "| امتداد:", bool(d.ext))
    es = TP.entry_signal(df)
    if es:
        print(f"إشارة اختراق المستويات: نعم | وقف {fm(es['stop'])} هدف {fm(es['target'])} عائد/مخاطرة {es['rr']:.2f} "
              f"أعلى دخول {fm(es['e_max'])}")
    else:
        print("إشارة اختراق المستويات: لا")
        if bool(d.pos) and not np.isnan(d.stop_cur) and float(d.sell_range) > 0:
            tgt = float(d.level) + 2 * float(d.sell_range)
            risk = close - float(d.stop_cur)
            if risk > 0:
                print(f"  (للمرجعية: عائد/مخاطرة نحو +2 = {(tgt - close) / risk:.2f}، مخاطرة {risk / close * 100:.1f}%)")


def main():
    syms = (sys.argv[1] if len(sys.argv) > 1 else "4250,8300,2350").split(",")
    data = T.fetch_yahoo(syms, period="5y")
    T.patch_with_tv(data, T.expected_session())
    for s in syms:
        if s in data:
            show(data[s], s)
        else:
            print(s, "بلا بيانات")


if __name__ == "__main__":
    main()
