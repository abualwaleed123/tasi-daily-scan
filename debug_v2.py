#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""طباعة آخر الشموع وأحداث النموذج v2 لحالات لم تتطابق (للمعايرة)."""
import sys
import pandas as pd
import tasi_scanner as T
import triple_power as TP
import validate_v2 as V

JOBS = [("2020", "D"), ("7030", "D"), ("1140", "D"), ("8030", "D"), ("2286", "D"), ("2281", "D"), ("2370", "D"),
        ("1202", "W"), ("2230", "W"), ("1324", "W"), ("1150", "W"), ("2382", "W"), ("2286", "W"), ("8030", "W"), ("2370", "W"), ("2281", "W")]
N = {"D": 30, "W": 26}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    need = sorted({j[0] for j in JOBS})
    data = T.fetch_yahoo(need, period="5y")
    for t, tf in JOBS:
        b = V.bars_for(data[t], tf, "2026-12-07", True)
        r = TP.levels_v2(b, 0.5, 0.01)
        x = b[["open", "high", "low", "close"]].join(r[["approved", "flip", "ext", "pos", "level", "stop_cur", "neg_low", "neg_range"]])
        print(f"\n===== {t} {tf} =====")
        print(x.tail(N[tf]).round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
