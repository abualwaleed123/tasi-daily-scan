#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v4 (من لقطات TDP 0.55 الأربع، 9 ديسمبر): لا حد حجم، آخر شمعة بيعية تستبدل نقطة العودة دائمًا (rep)،
وكل شمعة خضراء ذات جسم بعد الانقلاب تصير المرجع (reanchor). مقابل الحالات المنشورة."""
import sys
import numpy as np
import pandas as pd
import tasi_scanner as T
import validate_v2 as V


def levels_v4(bars, body_min=0.55, size_min=0.0, rep=True, reanchor=True):
    o, h, l, c = bars.open.values, bars.high.values, bars.low.values, bars.close.values
    n = len(bars); rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        body = np.where(rng > 0, (o - c) / rng, 0.0)
        gbody = np.where(rng > 0, (c - o) / rng, 0.0)
    approved = (c < o) & (rng > 0) & (body >= body_min) & (rng >= size_min * c)
    green = (c > o) & (rng > 0) & (gbody >= body_min)
    nan = np.nan
    cols = {k: np.full(n, nan) for k in ("level", "stop_cur", "neg_low", "neg_range")}
    pos = np.zeros(n, bool)
    flip = np.zeros(n, bool)
    p = False
    gl = nan; gh = nan
    lv = rg = alow = nan; tlv = trg = nan; stp = nan; bk_h = bk_l = nan; armed = False
    for k in range(n):
        if green[k]:
            gl = l[k]; gh = h[k]
        if p:
            if c[k] < stp:
                p = False; stp = nan; armed = False
                if approved[k]: lv, rg, alow = h[k], rng[k], l[k]
            else:
                if green[k]:
                    stp = l[k]
                    if reanchor:
                        tlv, trg = h[k], rng[k]
                if approved[k]:
                    lv, rg, alow = h[k], rng[k], l[k]; armed = True
                elif (not reanchor) and armed and c[k] > lv:
                    tlv, trg = lv, rg; armed = False; stp = l[k]
        else:
            if approved[k]:
                if np.isnan(lv) or c[k] < alow or rep:
                    lv, rg, alow = h[k], rng[k], l[k]
            elif not np.isnan(lv) and c[k] > lv:
                p = True; flip[k] = True
                stp = gl if not np.isnan(gl) else l[k]
                tlv, trg = lv, rg; armed = False
        if p and green[k]:
            bk_h, bk_l = h[k], l[k]
        if flip[k]:
            bk_h, bk_l = (gh, gl) if not np.isnan(gl) else (h[k], l[k])
        cols["level"][k] = tlv if p else lv
        cols["stop_cur"][k] = stp
        cols["neg_low"][k] = bk_l
        cols["neg_range"][k] = (bk_h - bk_l) if not np.isnan(bk_h) else nan
        pos[k] = p
    out = pd.DataFrame({**cols, "pos": pos}, index=bars.index)
    return out


def evaluate(data, fn):
    out = {}
    for (t, tf, kind, val) in V.CASES:
        if t not in data:
            out[(t, tf, kind)] = (val, None, False); continue
        best = None; ok = False
        for asof in V.ASOFS:
            for live in ((False, True) if tf == "W" else (False,)):
                b = V.bars_for(data[t], tf, asof, live)
                if len(b) < 12: continue
                g = V.got_value(fn(b), kind)
                if best is None or (g is not None and V.close_enough(g, val)): best = g
                if V.close_enough(g, val): ok = True; break
            if ok: break
        out[(t, tf, kind)] = (val, best, ok)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import triple_power as TP
    need = sorted({c[0] for c in V.CASES})
    data = T.fetch_yahoo(need, period="5y")
    for t in [t for t in need if t not in data]:
        data.update(T.fetch_yahoo([t], period="5y"))
    kinds = ("neg", "lv", "sl", "negL", "negR")
    variants = {"v2k_1%": lambda b: TP.levels_v2(b, 0.55, 0.01, keep_lv=True)}
    for sz in (0.0, 0.01):
        for rep in (False, True):
            for ra in (False, True):
                variants[f"v4 size={sz} rep={int(rep)} reanchor={int(ra)}"] = (
                    lambda b, sz=sz, rep=rep, ra=ra: levels_v4(b, 0.55, sz, rep, ra))
    rows = []; store = {}
    for name, fn in variants.items():
        r = evaluate(data, fn); store[name] = r
        row = dict(variant=name); tot = 0
        for k in kinds:
            it = [v for (t, tf, kk), v in r.items() if kk == k]
            m = sum(1 for v in it if v[2]); row[k] = f"{m}/{len(it)}"; tot += m
        row["total"] = tot; rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== لقطات TDP 0.55 الأسبوعية (9 ديسمبر) ===")
    exp = {"1150": (21.89, 24.86, 1.14), "1304": (33.20, 34.50, 5.60), "2020": (115.00, 123.90, 7.60)}
    for t, (lvx, nl, nr) in exp.items():
        if t not in data: print(t, "لا بيانات"); continue
        for live in (True, False):
            b = V.bars_for(data[t], "W", "2026-12-09", live)
            r = levels_v4(b, 0.55, 0.0, True, True).iloc[-1]
            print(t, "live" if live else "complete", "pos", bool(r.pos), "level", round(r.level, 2), "negL", round(r.neg_low, 2), "negR", round(r.neg_range, 2),
                  "| المتوقع", lvx, nl, nr)
    a = store["v2k_1%"]; b = store["v4 size=0.0 rep=1 reanchor=1"]
    print("\n=== فروق v2k_1% مقابل v4 الكامل ===")
    f = lambda x: None if x is None else round(x, 2)
    for k in a:
        if a[k][2] != b[k][2]:
            print(k, "المنشور", a[k][0], "| v2k:", f(a[k][1]), a[k][2], "| v4:", f(b[k][1]), b[k][2])


if __name__ == "__main__":
    main()
