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

BODY_MIN = 0.55  # كما في مؤشر المدرسة TDP 2 (Min Body Ratio 0.55، الشرط >=)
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
    approved = (c < o) & (rng > 0) & (body >= body_min) & (rng >= size_min * c)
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


def levels_v2(bars, body_min=BODY_MIN, size_min=SIZE_MIN, keep_lv=False):
    """النموذج المعدّل (v2) المستنتج من 17 حالة منشورة (ديسمبر 2026):
      * الإطار الإيجابي يبقى إيجابيًا حتى إغلاق تحت وقفه (قاع شمعة الاختراق)، لا تقلبه شمعة بيعية جديدة وحدها.
      * داخل الإطار الإيجابي: شمعة بيعية جديدة تصير «معلّقة»، وإغلاق فوق قمتها = امتداد (ext): الوقف والأهداف تنتقل لها.
      * وهو سلبي: شمعة بيعية جديدة تستبدل نقطة العودة فقط إذا أغلقت تحت قاع الشمعة البيعية السابقة (قاع جديد).
      * الأهداف السلبية = قاع شمعة آخر اختراق إيجابي - n × مداها (neg_low, neg_range).
    الأعمدة نفس levels() مع: ext, pending_level, neg_low, neg_range."""
    o, h, l, c = bars.open.values, bars.high.values, bars.low.values, bars.close.values
    n = len(bars)
    rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        body = np.where(rng > 0, (o - c) / rng, 0.0)
    approved = (c < o) & (rng > 0) & (body >= body_min) & (rng >= size_min * c)
    nan = np.nan
    cols = {k: np.full(n, nan) for k in ("level", "sell_range", "sell_low", "brk_low", "stop_cur",
                                          "pending_level", "neg_low", "neg_range")}
    pos = np.zeros(n, bool)
    pos_ns = np.zeros(n, bool)
    flip = np.zeros(n, bool)
    ext = np.zeros(n, bool)
    p = False
    lv = rg = alow = nan          # نقطة العودة (وهو سلبي) أو الشمعة المعلّقة (وهو إيجابي)
    t_lv = t_rg = t_low = nan     # الشمعة الفعلية لأهداف الإطار الإيجابي
    stp = nan
    bk_h = bk_l = nan
    armed = False
    for k in range(n):
        if p:
            if c[k] < stp:
                p = False
                stp = nan
                armed = False
                if not keep_lv:
                    lv, rg, alow = nan, nan, nan
                if approved[k]:
                    lv, rg, alow = h[k], rng[k], l[k]
            elif approved[k]:
                lv, rg, alow = h[k], rng[k], l[k]
                armed = True
            elif armed and c[k] > lv:
                ext[k] = True
                stp = l[k]
                bk_h, bk_l = h[k], l[k]
                t_lv, t_rg, t_low = lv, rg, alow
                armed = False
        else:
            if approved[k]:
                if np.isnan(lv) or c[k] < alow:
                    lv, rg, alow = h[k], rng[k], l[k]
            elif not np.isnan(lv) and c[k] > lv:
                p = True
                flip[k] = True
                stp = l[k]
                bk_h, bk_l = h[k], l[k]
                t_lv, t_rg, t_low = lv, rg, alow
                armed = False
        if p:
            cols["level"][k], cols["sell_range"][k], cols["sell_low"][k] = t_lv, t_rg, t_low
            cols["pending_level"][k] = lv if armed else nan
        else:
            cols["level"][k], cols["sell_range"][k], cols["sell_low"][k] = lv, rg, alow
        cols["stop_cur"][k] = stp
        cols["brk_low"][k] = l[k] if flip[k] else nan
        cols["neg_low"][k] = bk_l
        cols["neg_range"][k] = (bk_h - bk_l) if not np.isnan(bk_h) else nan
        pos[k] = p
        pos_ns[k] = (not np.isnan(cols["level"][k])) and c[k] > cols["level"][k]
    out = pd.DataFrame({**cols, "pos": pos, "pos_ns": pos_ns, "flip": flip, "ext": ext, "approved": approved},
                       index=bars.index)
    return out


def triple_state(df, body_min=BODY_MIN, size_min=SIZE_MIN, model="v1"):
    """يرجع جدولًا يوميًا (بنفس فهرس df) فيه حالة الأطر الثلاثة بدون استشراف المستقبل:
    كل إطار أكبر يظهر اعتبارًا من يوم اكتمال شمعته."""
    lv_fn = levels_v2 if model == "v2" else levels
    res = {}
    bars_d = df[["open", "high", "low", "close", "volume"]]
    res["d"] = lv_fn(bars_d, body_min, size_min)
    for tag, rule in (("w", "W"), ("m", "M")):
        bars, _ = resample_complete(df, rule)
        res[tag] = lv_fn(bars, body_min, size_min)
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
    if "ext" in res["d"]:
        out["d_ext"] = res["d"]["ext"].values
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


def entry_signal(df, body_min=BODY_MIN, size_min=0.01, rr_min=1.5, risk_min=0.01, risk_max=0.08):
    """إشارة «اختراق المستويات» عند آخر شمعة (للماسح): اختبار backtest_levels.py، الصيغة V4:
      * انقلاب اليومي إلى إيجابي في آخر شمعة (إغلاق فوق قمة آخر شمعة بيعية معتمدة)،
      * الأسبوعي إيجابي عند آخر شمعة أسبوعية مكتملة،
      * مخاطرة بين 1% و8% من الإغلاق، والعائد إلى المخاطرة نحو الهدف +2 لا يقل عن 1.5.
    الوقف = قاع شمعة الاختراق، الهدف = قمة الشمعة البيعية + 2 × مداها.
    يرجع None إن لم تتحقق الشروط."""
    if len(df) < 300:
        return None
    cols = ["open", "high", "low", "close"]
    res_d = levels_v2(df[cols], body_min, size_min, keep_lv=True)
    if not bool(res_d["flip"].iloc[-1]):
        return None
    wb, _ = resample_complete(df, "W")
    if len(wb) < 12:
        return None
    res_w = levels_v2(wb[cols], body_min, size_min, keep_lv=True)
    w_pos = res_w["pos"].reindex(df.index, method="ffill").fillna(False)
    if not bool(w_pos.iloc[-1]):
        return None
    last = res_d.iloc[-1]
    lv, rg, stp = float(last.level), float(last.sell_range), float(last.stop_cur)
    if np.isnan(lv) or np.isnan(rg) or np.isnan(stp) or rg <= 0:
        return None
    close = float(df.close.iloc[-1])
    risk = close - stp
    if risk <= 0 or risk / close < risk_min or risk / close > risk_max:
        return None
    tgt = lv + 2 * rg
    if tgt <= close:
        return None
    rr = (tgt - close) / risk
    if rr < rr_min:
        return None
    e_max = (tgt + rr_min * stp) / (1 + rr_min)  # أعلى دخول يبقي العائد/المخاطرة >= rr_min
    # الماكد الأسبوعي (12,26,9) على الأسابيع المكتملة: معلومة فقط (✅ إذا الماكد فوق خط الإشارة)
    ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
    mac = ema(wb.close, 12) - ema(wb.close, 26)
    macd_w = bool(mac.iloc[-1] > ema(mac, 9).iloc[-1])
    return dict(macd_w=macd_w, level=lv, range=rg, stop=stp, target=tgt, rr=rr, e_max=e_max, close=close,
                lock_level=float(res_d.level.iloc[-1]))
