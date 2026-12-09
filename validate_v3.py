#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""اختبار نموذج v3: الإطار الإيجابي يبطل بإغلاق تحت قاع آخر شمعة خضراء ذات جسم (حرفيًا 'آخر' أو متصاعد)، مقابل v2 على كل القيم المنشورة."""
import sys
import numpy as np
import pandas as pd
import tasi_scanner as T
import triple_power as TP
import validate_v2 as V


def levels_v3(bars, body_min=0.5, size_min=0.01, mode="last", red_exit=False, ge=False):
    o, h, l, c = bars.open.values, bars.high.values, bars.low.values, bars.close.values
    n = len(bars); rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        body = np.where(rng > 0, (o - c) / rng, 0.0)
        gbody = np.where(rng > 0, (c - o) / rng, 0.0)
    approved = (c < o) & (rng > 0) & (body > body_min) & (rng >= size_min * c)
    green = (c > o) & ((gbody >= body_min) if ge else (gbody > body_min))
    redbody = (c < o) & ((body >= body_min) if ge else (body > body_min))
    gl = np.full(n, np.nan); cur = np.nan
    for k in range(n):
        if green[k]: cur = l[k]
        gl[k] = cur
    nan = np.nan
    cols = {k: np.full(n, nan) for k in ("level", "sell_range", "sell_low", "brk_low", "stop_cur", "pending_level", "neg_low", "neg_range")}
    pos = np.zeros(n, bool)
    p = False
    lv = rg = alow = nan; t_lv = t_rg = t_low = nan; stp = nan; bk_h = bk_l = nan; armed = False
    for k in range(n):
        if p:
            if c[k] < stp and (redbody[k] or not red_exit):
                p = False; stp = nan; armed = False
                if approved[k]: lv, rg, alow = h[k], rng[k], l[k]
            else:
                if green[k]:
                    stp = l[k] if mode == "last" else max(stp, l[k])
                if approved[k]:
                    lv, rg, alow = h[k], rng[k], l[k]; armed = True
                elif armed and c[k] > lv:
                    bk_h, bk_l = h[k], l[k]
                    t_lv, t_rg, t_low = lv, rg, alow; armed = False
        else:
            if approved[k]:
                if np.isnan(lv) or c[k] < alow: lv, rg, alow = h[k], rng[k], l[k]
            elif not np.isnan(lv) and c[k] > lv:
                p = True
                stp = gl[k] if not np.isnan(gl[k]) else l[k]
                bk_h, bk_l = h[k], l[k]
                t_lv, t_rg, t_low = lv, rg, alow; armed = False
        if p:
            cols["level"][k], cols["sell_range"][k], cols["sell_low"][k] = t_lv, t_rg, t_low
            cols["pending_level"][k] = lv if armed else nan
        else:
            cols["level"][k], cols["sell_range"][k], cols["sell_low"][k] = lv, rg, alow
        cols["stop_cur"][k] = stp
        cols["neg_low"][k] = bk_l
        cols["neg_range"][k] = (bk_h - bk_l) if not np.isnan(bk_h) else nan
        pos[k] = p
    return pd.DataFrame({**cols, "pos": pos}, index=bars.index)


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
    need = sorted({c[0] for c in V.CASES})
    data = T.fetch_yahoo(need, period="5y")
    for t in [t for t in need if t not in data]:
        data.update(T.fetch_yahoo([t], period="5y"))
    models = {"v2": lambda b: TP.levels_v2(b, 0.5, 0.01, keep_lv=True),
              "v3 آخر خضراء": lambda b: levels_v3(b, 0.5, 0.01, "last"),
              "v3 متصاعد": lambda b: levels_v3(b, 0.5, 0.01, "ratchet"),
              "v3 جسم>=0.55": lambda b: levels_v3(b, 0.55, 0.01, "last", ge=True),
              "v3 + خروج بشمعة حمراء ذات جسم": lambda b: levels_v3(b, 0.5, 0.01, "last", red_exit=True),
              "v3 0.55 + خروج بحمراء": lambda b: levels_v3(b, 0.55, 0.01, "last", red_exit=True, ge=True)}
    store = {}; rows = []
    for name, fn in models.items():
        r = evaluate(data, fn); store[name] = r
        row = dict(model=name); tot = 0
        for k in ("neg", "lv", "sl", "negL", "negR"):
            it = [v for (t, tf, kk), v in r.items() if kk == k]
            m = sum(1 for v in it if v[2]); row[k] = f"{m}/{len(it)}"; tot += m
        row["total"] = tot; rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    for name in ("v3 + خروج بشمعة حمراء ذات جسم", "v3 0.55 + خروج بحمراء"):
        print(f"\n=== فروق {name} عن v2 ===")
        for k in store["v2"]:
            a, b = store["v2"][k], store[name][k]
            if a[2] != b[2]:
                print(k, "المنشور", a[0], "| v2:", None if a[1] is None else round(a[1], 2), a[2], "|", name, ":", None if b[1] is None else round(b[1], 2), b[2])


if __name__ == "__main__":
    main()
