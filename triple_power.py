#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
القوة الرقمية الثلاثية (إعادة بناء مستنتجة من صور منهجية المدرسة، وليست القاعدة الرسمية).

الأساس لكل إطار زمني (يومي/أسبوعي/شهري):
  * الشمعة البيعية المعتمدة: شمعة حمراء (إغلاق < فتح) جسمها > BODY_MIN من مداها (أعلى-أدنى)
    ومداها ليس ضئيلًا (مداها >= SIZE_MIN من الإغلاق، مثل 1.5%).
  * نقطة العودة = قمة آخر شمعة بيعية معتمدة مكتملة.
  * الإطار إيجابي بإغلاق فوق نقطة العودة، ويبقى كذلك حتى تظهر شمعة بيعية معتمدة جديدة (sticky).
  * التوافق = عدد الأطر الإيجابية من 3.
  * الأهداف بعد الاختراق = قمة الشمعة المعتمدة + n × مداها، والوقف = قاع شمعة الاختراق.
المعاملات (BODY_MIN, SIZE_MIN) استُنتجت من مطابقة 25 مستوى في صور المستخدم؛ انظر validate_levels.py.
"""
import numpy as np
import pandas as pd

BODY_MIN = 0.5
SIZE_MIN = 0.015  # أقل مدى للشمعة المعتمدة كنسبة من إغلاقها (خُفّض من 2% لأن شمعة تاسي 1.98% اعتمدتها المدرسة)


def resample_complete(df, rule):
    """تجميع يومي -> أسبوعي ('W') أو شهري ('M'). الفهرس = آخر يوم تداول فعلي في الفترة (تاريخ اكتمالها).
    الفترة الأخيرة تُعدّ مكتملة فقط إذا انتهت فعلًا (خميس للأسبوع، آخر يوم عمل س-خ للشهر).
    ترجع (bars, last_complete) حيث last_complete=False يعني أن الفترة الأخيرة ناقصة وقد أُسقطت."""
    if rule == "W":
        # أسبوع سعودي: أحد-خميس. نربط كل يوم بنهاية الأسبوع (الخميس) التي تلي أو توافق تاريخه
        key = df.index + pd.to_timedelta((3 - df.index.weekday) % 7, unit="D")
    else:
        key = df.index.to_period("M")
    g = df.groupby(key)
    bars = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(),
        "end": df.index.to_series().groupby(key).last(),
    })
    bars = bars.set_index("end")
    last = df.index[-1]
    complete = True
    if rule == "W":
        complete = last.weekday() >= 3  # الخميس أو بعده (الجمعة/السبت لا تداول)
    else:
        nxt = last + pd.Timedelta(days=1)
        while nxt.weekday() in (4, 5):  # جمعة/سبت
            nxt += pd.Timedelta(days=1)
        complete = nxt.month != last.month
    if not complete:
        bars = bars.iloc[:-1]
    return bars, complete


def levels(bars, body_min=BODY_MIN, size_min=SIZE_MIN):
    """يحسب لكل شمعة مكتملة: نقطة العودة، مدى الشمعة المعتمدة، حالة الإيجابية (sticky وغير sticky)،
    وعلامة الانقلاب (أول إغلاق فوق النقطة) مع قاع شمعة الاختراق."""
    o, h, l, c = bars.open.values, bars.high.values, bars.low.values, bars.close.values
    n = len(bars)
    rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        body = np.where(rng > 0, (o - c) / rng, 0.0)
    approved = (c < o) & (rng > 0) & (body > body_min) & (rng >= size_min * c)
    level = np.full(n, np.nan)
    sr = np.full(n, np.nan)
    sl = np.full(n, np.nan)
    pos = np.zeros(n, bool)
    pos_ns = np.zeros(n, bool)
    flip = np.zeros(n, bool)
    brk_low = np.full(n, np.nan)
    stop_cur = np.full(n, np.nan)   # قاع شمعة الاختراق الأخيرة ما دام الإطار إيجابيًا
    cur_lv = cur_r = cur_l = cur_stop = np.nan
    p = False
    for k in range(n):
        if approved[k]:
            cur_lv, cur_r, cur_l = h[k], rng[k], l[k]
            p = False
            cur_stop = np.nan
        elif not np.isnan(cur_lv) and not p and c[k] > cur_lv:
            p = True
            flip[k] = True
            brk_low[k] = l[k]
            cur_stop = l[k]
        level[k], sr[k], sl[k] = cur_lv, cur_r, cur_l
        stop_cur[k] = cur_stop
        pos[k] = p
        pos_ns[k] = (not np.isnan(cur_lv)) and c[k] > cur_lv
    out = pd.DataFrame({"level": level, "sell_range": sr, "sell_low": sl, "pos": pos, "pos_ns": pos_ns,
                        "flip": flip, "brk_low": brk_low, "approved": approved, "stop_cur": stop_cur},
                       index=bars.index)
    return out


def triple_state(df, body_min=BODY_MIN, size_min=SIZE_MIN):
    """يرجع جدولًا يوميًا (بنفس فهرس df) فيه حالة الأطر الثلاثة بدون استشراف المستقبل:
    كل إطار أكبر يظهر اعتبارًا من يوم اكتمال شمعته."""
    res = {}
    bars_d = df[["open", "high", "low", "close", "volume"]]
    res["d"] = levels(bars_d, body_min, size_min)
    for tag, rule in (("w", "W"), ("m", "M")):
        bars, _ = resample_complete(df, rule)
        res[tag] = levels(bars, body_min, size_min)
    out = pd.DataFrame(index=df.index)
    for tag in ("d", "w", "m"):
        lv = res[tag].reindex(df.index, method="ffill") if tag != "d" else res[tag]
        for col in ("level", "sell_range", "sell_low", "brk_low", "stop_cur"):
            out[f"{tag}_{col}"] = lv[col].astype(float).values
        for col in ("pos", "pos_ns", "flip"):
            out[f"{tag}_{col}"] = lv[col].fillna(False).astype(bool).values
        if tag != "d":
            # الانقلاب يُعتبر حدثًا في يوم الاكتمال فقط (لا يُكرَّر مع ffill)
            ev = res[tag]["flip"].reindex(df.index, fill_value=False)
            out[f"{tag}_flip"] = ev.values
            bl = res[tag]["brk_low"].reindex(df.index)
            out[f"{tag}_brk_low"] = bl.values
    out["agree_pos"] = out[["d_pos", "w_pos", "m_pos"]].sum(axis=1)
    return out


def current_levels(df, **kw):
    """للماسح والخريطة: لكل إطار نقطة العودة والمسافة منها والأهداف (القمة + n × مدى الشمعة البيعية)
    والوقف (قاع شمعة الاختراق، للإطار الإيجابي فقط)، وعدد الأطر الإيجابية."""
    st = triple_state(df, **kw)
    last = st.iloc[-1]
    px = float(df.close.iloc[-1])
    row = {"close": px, "agree_pos": int(last.agree_pos)}
    for tag in ("d", "w", "m"):
        lv = last[f"{tag}_level"]
        rg = last[f"{tag}_sell_range"]
        ok = not pd.isna(lv)
        row[f"{tag}_level"] = float(lv) if ok else None
        row[f"{tag}_pos"] = bool(last[f"{tag}_pos"])
        row[f"{tag}_dist_pct"] = (float(lv) / px - 1) * 100 if ok else None
        row[f"{tag}_range"] = float(rg) if ok and not pd.isna(rg) else None
        stp = last[f"{tag}_stop_cur"]
        row[f"{tag}_stop"] = float(stp) if ok and not pd.isna(stp) else None
        row[f"{tag}_targets"] = [round(float(lv) + n * float(rg), 2) for n in (1, 2, 3)] if ok and not pd.isna(rg) else []
    return row
