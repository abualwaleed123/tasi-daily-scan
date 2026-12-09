#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
اختبار قواعد الدخول على مستويات القوة الرقمية (يومي): اختراق مقابل إعادة اختبار، شرط عائد/مخاطرة، وفلتر/سقف الأسبوعي.

القواعد مثبتة قبل رؤية النتائج:
  الحالة: levels_v2(keep_lv=True) على اليومي وعلى الأسبوعي المكتمل (يظهر من يوم اكتماله فقط، بلا استشراف).
  إشارة الاختراق : يوم انقلاب اليومي إلى إيجابي (إغلاق فوق قمة آخر شمعة بيعية). الدخول افتتاح اليوم التالي.
  إشارة إعادة الاختبار: خلال 15 يومًا من الانقلاب (أو الامتداد) والإطار إيجابي: قاع اليوم <= قمة الشمعة البيعية
                        والإغلاق فوقها (أول مرة فقط). الدخول افتتاح اليوم التالي.
  الوقف: وقف الإطار (قاع شمعة الاختراق) عند يوم الإشارة. مخاطرة بين 1% و8% من سعر الدخول.
  الهدف: +2 (قمة + 2×مدى الشمعة البيعية)، أو "سقف الأسبوعي": الأصغر من +2 وخط عودة الأسبوعي إن كان الأسبوعي سلبيًا.
  الخروج: الوقف (يُفترض أولًا إن لمس الوقف والهدف في اليوم نفسه) أو الهدف أو 30 يومًا (إغلاق). تكلفة 0.06% لكل جهة.
  الصفقات متتابعة لكل سهم (لا تداخل).
"""
import argparse
import sys

import numpy as np
import pandas as pd

import backtest_strategies as B
import tasi_scanner as T
import triple_power as TP

BODY, SIZE = 0.5, 0.01
RETEST_WINDOW = 15
MAX_HOLD = 30
COST = 0.0006

# اسم: (هدف: "t2"|"cap"، حد أدنى للعائد/المخاطرة، فلتر الأسبوعي: None|"pos"|"neg")
VARIANTS = {
    "V1 هدف+2 بلا شروط": ("t2", 0.0, None),
    "V2 هدف+2 وعائد>=1.5": ("t2", 1.5, None),
    "V3 سقف الأسبوعي وعائد>=1.5": ("cap", 1.5, None),
    "V4 أسبوعي إيجابي فقط +2 وعائد>=1.5": ("t2", 1.5, "pos"),
    "V5 أسبوعي سلبي فقط بسقفه وعائد>=1.5": ("cap", 1.5, "neg"),
    "V6 سقف الأسبوعي بلا شرط عائد": ("cap", 0.0, None),
    "V7 أسبوعي سلبي فقط +2 وعائد>=1.5": ("t2", 1.5, "neg"),
}


def signals(d, res_d, w_pos, w_lv, min_turn):
    """يرجع قائمة (فهرس الإشارة، النوع) للاختراق والاختبار."""
    n = len(d)
    pos = res_d["pos"].values
    flip = res_d["flip"].values
    ext = res_d["ext"].values
    lvl = res_d["level"].values
    h, l, c = d.high.values, d.low.values, d.close.values
    turn = d.turn.values
    out = []
    src = -1
    used = True
    for i in range(260, n - 2):
        if flip[i] or ext[i]:
            src = i
            used = False
        if np.isnan(turn[i]) or turn[i] < min_turn or not pos[i]:
            continue
        if flip[i]:
            out.append((i, "اختراق"))
        elif (not used) and src >= 0 and 0 < i - src <= RETEST_WINDOW and not np.isnan(lvl[i]) \
                and l[i] <= lvl[i] and c[i] > lvl[i]:
            out.append((i, "إعادة اختبار"))
            used = True
    return out


def div_flags(i, low, rsi, macd):
    """دايفرجنس صاعد عند اليوم i بلا استشراف (القاع يُعتمد بعد 3 شمعات):
    آخر قاعين سعريين: الثاني خلال آخر 25 يومًا والأول قبله بـ5-60 شمعة؛
    السعر في الثاني <= الأول +0.5%، و RSI الثاني >= الأول + 3 نقاط، و MACD(19,39) الثاني أعلى من الأول."""
    def pivot(j):
        return low[j] == np.min(low[j - 3:j + 4])
    j2 = None
    for j in range(i - 3, max(i - 26, 4), -1):
        if pivot(j):
            j2 = j
            break
    if j2 is None:
        return False, False
    j1 = None
    for j in range(j2 - 5, max(j2 - 61, 4), -1):
        if pivot(j):
            j1 = j
            break
    if j1 is None or low[j2] > low[j1] * 1.005:
        return False, False
    return bool(rsi[j2] >= rsi[j1] + 3), bool(macd[j2] > macd[j1])


def run_symbol(sym, df, cfg):
    bars = df[["open", "high", "low", "close"]]
    res_d = TP.levels_v2(bars, BODY, SIZE, keep_lv=True)
    wb, _ = TP.resample_complete(df, "W")
    res_w = TP.levels_v2(wb[["open", "high", "low", "close"]], BODY, SIZE, keep_lv=True)
    w_pos = res_w["pos"].reindex(df.index, method="ffill").fillna(False).astype(bool).values
    w_lv = res_w["level"].reindex(df.index, method="ffill").values
    rsi_arr = B.rsi(df.close, 14).values
    macd_arr = (df.close.ewm(span=19, adjust=False).mean() - df.close.ewm(span=39, adjust=False).mean()).values
    d = df.copy()
    d["turn"] = (d.close * d.volume).rolling(20).mean()
    sigs = signals(d, res_d, w_pos, w_lv, cfg.min_turnover)
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    n = len(d)
    lvl = res_d["level"].values
    rgs = res_d["sell_range"].values
    stp = res_d["stop_cur"].values
    idx = d.index
    trades = []
    for vname, (tmode, rmin, wf) in VARIANTS.items():
        free = 0
        for (i, kind) in sigs:
            if i < free:
                continue
            if wf == "pos" and not w_pos[i]:
                continue
            if wf == "neg" and w_pos[i]:
                continue
            if np.isnan(stp[i]) or np.isnan(lvl[i]) or np.isnan(rgs[i]) or rgs[i] <= 0:
                continue
            entry, stop = o[i + 1], T.round_down(stp[i])
            if entry <= stop:
                continue
            risk = entry - stop
            if risk / entry < 0.01 or risk / entry > 0.08:
                continue
            tgt = lvl[i] + 2 * rgs[i]
            if tmode == "cap" and (not w_pos[i]) and not np.isnan(w_lv[i]) and w_lv[i] > entry:
                tgt = min(tgt, w_lv[i])
            if tgt <= entry:
                continue
            rr = (tgt - entry) / risk
            if rr < rmin:
                continue
            ex = None
            j = i + 1
            while j < n:
                if l[j] <= stop:
                    ex, jx = min(stop, o[j]), j
                    break
                if h[j] >= tgt:
                    ex, jx = max(tgt, o[j]), j
                    break
                if j - i >= MAX_HOLD:
                    ex, jx = c[j], j
                    break
                j += 1
            if ex is None:
                break
            r = (ex * (1 - COST) - entry * (1 + COST)) / risk
            dv_r, dv_m = div_flags(i, l, rsi_arr, macd_arr)
            trades.append(dict(variant=vname, kind=kind, sym=sym, date=idx[i], r=r, rr=rr,
                               wpos=bool(w_pos[i]), bars=jx - i, div_rsi=dv_r, div_macd=dv_m))
            free = jx + 1
    return trades


def report(tr):
    tr = tr.copy()
    tr["year"] = pd.to_datetime(tr.date).dt.year
    rows = []
    for (v, k), g in tr.groupby(["variant", "kind"]):
        for scope, gg in (("الكل", g), ("حتى 2022", g[g.year <= 2022]), ("2023+", g[g.year >= 2023]),
                          ("2025-2026", g[g.year >= 2025])):
            rows.append(dict(variant=v, kind=k, scope=scope, **B.stats(gg.r)))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="universe.csv")
    ap.add_argument("--period", default="10y")
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--min-bars", type=int, default=300)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--out", default="levels_trades.csv")
    cfg = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tickers = T.load_universe(cfg.universe)["ticker"].tolist()
    data = T.load_csv_dir(cfg.csv_dir, tickers) if cfg.csv_dir else T.fetch_yahoo(tickers, period=cfg.period)
    data = {k: v for k, v in data.items() if len(v) >= cfg.min_bars}
    print(f"أسهم: {len(data)}")
    all_tr = []
    for sym, df in data.items():
        all_tr += run_symbol(sym, df, cfg)
    tr = pd.DataFrame(all_tr)
    if tr.empty:
        print("لا صفقات")
        return 0
    tr.to_csv(cfg.out, index=False)
    rep = report(tr)
    pd.set_option("display.width", 200)
    print(rep.to_string(index=False))
    print("\n=== الدايفرجنس (اختراق فقط) ===")
    br = tr[tr.kind == "اختراق"].copy()
    br["year"] = pd.to_datetime(br.date).dt.year
    groups = {"بلا دايفرجنس": ~(br.div_rsi | br.div_macd), "RSI": br.div_rsi, "MACD": br.div_macd,
              "أي منهما": br.div_rsi | br.div_macd, "الاثنان": br.div_rsi & br.div_macd}
    rows = []
    for vname in ("V4 أسبوعي إيجابي فقط +2 وعائد>=1.5", "V5 أسبوعي سلبي فقط بسقفه وعائد>=1.5",
                  "V7 أسبوعي سلبي فقط +2 وعائد>=1.5"):
        bv = br[br.variant == vname]
        for gname, gm in groups.items():
            g = bv[gm.loc[bv.index]]
            for scope, gg in (("الكل", g), ("قبل 2023", g[g.year < 2023]), ("2023+", g[g.year >= 2023]),
                              ("2025-2026", g[g.year >= 2025])):
                rows.append(dict(variant=vname, div=gname, scope=scope, **B.stats(gg.r)))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nPF حسب السنة (الكل)")
    tr["year"] = pd.to_datetime(tr.date).dt.year
    yr = {}
    for (v, k, y), g in tr.groupby(["variant", "kind", "year"]):
        yr.setdefault(f"{v} | {k}", {})[y] = B.stats(g.r)["PF"]
    print(pd.DataFrame(yr).T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
