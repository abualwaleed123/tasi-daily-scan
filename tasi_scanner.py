#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ماسح تداول اليومي (مستقل عن Claude)
------------------------------------
يمسح سوق تداول بعد الإغلاق ويخرج:
  1) إشارات الاختراق المؤكدة (الدخول غدًا) مع الوقف والكمية
  2) أسهم قريبة من الاختراق (أوامر شرطية جاهزة)
  3) متابعة صفقاتك المفتوحة (positions.csv) وإشارات الخروج
  4) حالة السوق (TASI مقابل SMA50) وحدود المخاطرة

القواعد = نفس الاستراتيجية التي اختبرناها:
  إشارة: إغلاق > أعلى 20 يوم سابقة  +  حجم > 1.5 × متوسط 20  +  إغلاق > SMA50  +  سيولة > 1 مليون/يوم
  وقف  : الأدنى بين (أدنى 10 أيام) و (الإغلاق − 1.5 × ATR14)
  حجم  : أقل من (1000 ريال ÷ المخاطرة للسهم) و (17000 ÷ السعر)، ونصفه إن كان الأسبوعي هابطًا
  خروج : إغلاق يومي تحت SMA20 أو ضرب الوقف أو مرور 40 شمعة

هذا أداة تحليل وليست توصية استثمارية.
"""
import argparse
import datetime as dt
import html
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import triple_power as TP

DISCLAIMER = "هذا ليس توصية استثمارية"
BACKTEST_WARNING = ("⚠️ الاختبار التاريخي (250 سهمًا، 2017–2026): الاختراق ربح بين 2019 و2021 (أرباح 2020 وحدها نحو 60% من الإجمالي)، "
                    "وخسر منذ 2023 (PF 0.76) وفي 2024 و2025 و2026 تحديدًا. استخدم القوائم كمرشّح لقرارك بعد قراءة الشارت، لا كإشارة كافية، ولا ترفع حجم الصفقة.")


# ----------------------------------------------------------------------------
# أدوات مساعدة
# ----------------------------------------------------------------------------
def tick_size(p):
    """خطوة السعر في تداول."""
    if p < 25:
        return 0.01
    if p < 50:
        return 0.02
    if p < 100:
        return 0.05
    if p < 250:
        return 0.1
    if p < 500:
        return 0.2
    return 0.5


def round_up(p):
    t = tick_size(p)
    return round(math.ceil(p / t - 1e-9) * t, 2)


def round_down(p):
    t = tick_size(p)
    return round(math.floor(p / t + 1e-9) * t, 2)


def fmt(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:,.{d}f}"


# ----------------------------------------------------------------------------
# تحميل البيانات
# ----------------------------------------------------------------------------
def load_universe(path):
    df = pd.read_csv(path, dtype={"ticker": str})
    df["ticker"] = df["ticker"].str.strip()
    if "company" not in df.columns:
        df["company"] = ""
    df = df[["ticker", "company"]].drop_duplicates("ticker")
    # استبعاد: السوق الموازية (95xx–99xx) والصناديق المتداولة (94xx و47xx) والصناديق العقارية (433x–435x)
    return df[~df["ticker"].str.match(r"^(9[4-9]\d\d|47\d\d|43[3-5]\d)$")]


def _clean(df):
    df = df.rename(columns=str.lower)
    cols = ["open", "high", "low", "close", "volume"]
    df = df[[c for c in cols if c in df.columns]].dropna()
    df = df[(df.volume > 0) & (df.close > 0)]
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df.sort_index()


def fetch_yahoo(tickers, period="2y", chunk=60):
    """تحميل من Yahoo Finance (الرمز + .SR). يحتاج: pip install yfinance"""
    import yfinance as yf

    out = {}
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        yt = [("^TASI.SR" if t == "^TASI" else t) if t.startswith("^") else f"{t}.SR" for t in part]
        raw = None
        for attempt in range(3):
            try:
                raw = yf.download(yt, period=period, interval="1d", group_by="ticker",
                                  auto_adjust=False, threads=True, progress=False)
                if raw is not None and len(raw) > 0:
                    break
            except Exception as e:  # noqa
                print(f"  محاولة {attempt + 1} فشلت: {e}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
        if raw is None or len(raw) == 0:
            continue
        for t, y in zip(part, yt):
            try:
                d = raw[y] if isinstance(raw.columns, pd.MultiIndex) else raw
                d = _clean(d)
                if len(d) > 0:
                    out[t] = d
            except Exception:
                pass
        print(f"  تم تحميل {min(i + chunk, len(tickers))}/{len(tickers)}", file=sys.stderr)
    return out


def fetch_index(candidates=("^TASI.SR", "TASI.SR", "^TASI")):
    """المؤشر العام من Yahoo: جرّب عدة رموز حتى يرجع أحدها ببيانات."""
    import yfinance as yf

    for sym in candidates:
        try:
            d = yf.download(sym, period="1y", interval="1d", auto_adjust=False, progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = _clean(d)
            if len(d) >= 55:
                print(f"  المؤشر العام من الرمز {sym}", file=sys.stderr)
                return d
        except Exception:
            pass
    print("  تعذر تحميل المؤشر العام", file=sys.stderr)
    return None


TV_URL = "https://scanner.tradingview.com/ksa/scan"


def _tv_post(tickers, columns):
    import requests
    r = requests.post(TV_URL, json={"symbols": {"tickers": tickers}, "columns": columns},
                      headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    return r.json().get("data", [])


def fetch_tv_bars(tickers, chunk=80):
    """شمعة اليوم (فتح/أعلى/أدنى/إغلاق/حجم) من TradingView — لتصحيح تأخر Yahoo."""
    out = {}
    cols = ["name", "open", "high", "low", "close", "volume"]
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        try:
            for row in _tv_post([f"TADAWUL:{t}" for t in part], cols):
                d = row["d"]
                if all(x is not None for x in d[1:6]) and d[5] > 0 and d[4] > 0:
                    out[d[0]] = dict(open=d[1], high=d[2], low=d[3], close=d[4], volume=d[5])
        except Exception as ex:  # noqa
            print(f"  تعذر جلب شموع TradingView: {ex}", file=sys.stderr)
    return out


FUND_COLS = ["return_on_equity", "debt_to_equity", "net_margin", "total_revenue_yoy_growth_ttm",
             "earnings_per_share_diluted_yoy_growth_ttm", "price_earnings_ttm", "free_cash_flow_ttm",
             "current_ratio", "earnings_per_share_diluted_ttm"]


def fetch_tv_fundamentals(tickers, chunk=60):
    """بيانات مالية حالية (TTM) من TradingView — معلومة فقط ولا تدخل في الدرجة. تُسجَّل مع كل إشارة للتقييم الحي."""
    out = {}
    cols = ["name"] + FUND_COLS
    tickers = sorted(set(tickers))
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        try:
            for row in _tv_post([f"TADAWUL:{t}" for t in part], cols):
                d = row["d"]
                out[d[0]] = dict(zip(FUND_COLS, d[1:]))
        except Exception as ex:  # noqa
            print(f"  تعذر جلب البيانات المالية من TradingView: {ex}", file=sys.stderr)
    return out


def _num(x, nd=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def fund_fields(f):
    """حقول التسجيل في السجل الحي."""
    f = f or {}
    fcf = _num(f.get("free_cash_flow_ttm"), 0)
    return dict(roe=_num(f.get("return_on_equity")), de=_num(f.get("debt_to_equity"), 2), nm=_num(f.get("net_margin")),
                rev_g=_num(f.get("total_revenue_yoy_growth_ttm")), eps_g=_num(f.get("earnings_per_share_diluted_yoy_growth_ttm")),
                pe=_num(f.get("price_earnings_ttm")), fcf_m=None if fcf is None else round(fcf / 1e6),
                cur=_num(f.get("current_ratio"), 2), eps=_num(f.get("earnings_per_share_diluted_ttm"), 2))


def fund_text(f):
    """علامات فقط بلا أرقام (معلومة فقط): ✅ جيد، ❌ ضعيف، ➖ غير متاح.
    ROE ≥ 10%، الديون/الملكية ≤ 1.5، هامش صافٍ ≥ 10%، نمو إيرادات > 0، P/E بين 0 و25، ربحية السهم موجبة."""
    if not f:
        return ""
    v = fund_fields(f)

    def mk(x, ok):
        return "➖" if x is None else ("✅" if ok(x) else "❌")
    return (f"ربحية {mk(v['eps'], lambda x: x > 0)} ROE {mk(v['roe'], lambda x: x >= 10)} "
            f"ديون {mk(v['de'], lambda x: x <= 1.5)} هامش {mk(v['nm'], lambda x: x >= 10)} "
            f"نمو {mk(v['rev_g'], lambda x: x > 0)} تقييم {mk(v['pe'], lambda x: 0 < x <= 25)}")


def tp_info(df):
    """القوة الرقمية الثلاثية (معلومة فقط): نقاط العودة اليومية/الأسبوعية/الشهرية والأهداف والوقف."""
    try:
        if len(df) < 120:
            return None
        return TP.current_levels(df)
    except Exception as e:  # noqa
        print(f"  تعذر حساب القوة الثلاثية: {e}", file=sys.stderr)
        return None


def tp_fields(tp):
    """حقول التسجيل في السجل الحي."""
    if not tp:
        return {}
    wd = tp.get("w_dist_pct")
    return dict(tp_n=tp["agree_pos"], tp_d=int(tp["d_pos"]), tp_w=int(tp["w_pos"]), tp_m=int(tp["m_pos"]),
                tp_w_dist=None if wd is None else round(wd, 1))


def tp_lines(tp):
    """سطر واحد: صح/خطأ لكل إطار (يومي، أسبوعي، شهري) بلا أرقام."""
    if not tp:
        return []
    em = lambda b: "✅" if b else "❌"
    return [f"🔺 القوة الرقمية: يومي {em(tp['d_pos'])} أسبوعي {em(tp['w_pos'])} شهري {em(tp['m_pos'])}"]


def tp_html(tp):
    if not tp:
        return Raw("-")
    lines = [html.escape(x.strip()) for x in tp_lines(tp)]
    return Raw("<br>".join(lines))


def fetch_tv_index():
    """المؤشر العام TASI مع SMA50 جاهزًا من TradingView."""
    try:
        rows = _tv_post(["TADAWUL:TASI"], ["name", "close", "SMA50"])
        d = rows[0]["d"]
        return dict(close=float(d[1]), sma50=float(d[2]), above=bool(d[1] > d[2]), date=None)
    except Exception as ex:  # noqa
        print(f"  تعذر جلب المؤشر من TradingView: {ex}", file=sys.stderr)
        return None


def expected_session():
    """آخر جلسة مكتملة متوقعة بتوقيت الرياض (الأحد–الخميس، بعد 3:30 م)."""
    now = dt.datetime.utcnow() + dt.timedelta(hours=3)
    exp = now.date() if now.time() >= dt.time(15, 30) else now.date() - dt.timedelta(days=1)
    while exp.weekday() in (4, 5):
        exp -= dt.timedelta(days=1)
    return exp


def patch_with_tv(data, exp):
    """إن كانت آخر شمعة في Yahoo أقدم من الجلسة المتوقعة، أضف شمعة اليوم من TradingView."""
    stale = [t for t, d in data.items() if d.index[-1].date() < exp]
    if not stale:
        return 0
    bars = fetch_tv_bars(stale)
    n = 0
    for t, b in bars.items():
        row = pd.DataFrame([b], index=[pd.Timestamp(exp)])[["open", "high", "low", "close", "volume"]]
        data[t] = pd.concat([data[t], row])
        n += 1
    return n


def load_csv_dir(path, tickers):
    """بديل: ملفات CSV (Date,Open,High,Low,Close,Volume) باسم الرمز، مثال 2010.csv"""
    out = {}
    for t in tickers:
        f = Path(path) / f"{t}.csv"
        if f.exists():
            d = pd.read_csv(f, index_col=0, parse_dates=True)
            d = _clean(d)
            if len(d):
                out[t] = d
    return out


# ----------------------------------------------------------------------------
# المؤشرات
# ----------------------------------------------------------------------------
def prepare(df, cfg):
    df = df.copy()
    c = df["close"]
    df["sma20"] = c.rolling(20).mean()
    df["sma50"] = c.rolling(50).mean()
    df["sma200"] = c.rolling(200).mean()
    pc = c.shift(1)
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    df["hh20p"] = df.high.rolling(20).max().shift(1)
    df["vavg20"] = df.volume.rolling(20).mean()
    df["turn"] = (c * df.volume).rolling(20).mean()
    df["low10"] = df.low.rolling(10).min()
    df["setup"] = (
        (c > df.hh20p)
        & (df.volume > cfg.vol_mult * df.vavg20)
        & (c > df.sma50)
        & (df.turn > cfg.min_turnover)
    )
    return df


def weekly_is_down(df):
    """الأسبوعي هابط إذا كان إغلاق آخر أسبوع مكتمل <= SMA20 الأسبوعي. None إن لم تكفِ البيانات."""
    w = df["close"].resample("W-THU").last().dropna()
    if len(w) < 21:
        return None
    last_date = df.index[-1]
    # الأسبوع الحالي غير مكتمل إن لم يكن آخر يوم خميس
    idx = -1 if last_date.weekday() == 3 else -2
    wsma = w.rolling(20).mean()
    return bool(w.iloc[idx] <= wsma.iloc[idx])


# ----------------------------------------------------------------------------
# بناء الخطة
# ----------------------------------------------------------------------------
def size_position(entry, stop, cfg, half):
    risk = entry - stop
    if risk <= 0:
        return 0, 0.0
    q = int(math.floor(min(cfg.risk / risk, cfg.max_pos / entry)))
    if half:
        q //= 2
    return q, round(q * risk, 0)


def resistance_info(df, entry):
    """أقرب مقاومة رئيسية: قمة 3 أشهر أو SMA200 إن كانت فوق الدخول."""
    cands = []
    h60 = df.high.iloc[-60:].max()
    if h60 > entry * 1.003:
        cands.append(("قمة 3 أشهر", h60))
    s200 = df["sma200"].iloc[-1]
    if not np.isnan(s200) and s200 > entry * 1.003:
        cands.append(("SMA200", s200))
    if not cands:
        return "لا مقاومة قريبة", None
    name, v = min(cands, key=lambda x: x[1])
    return name, float(v)


def had_squeeze(df):
    """انضغاط بولينجر خلال آخر 10 أيام قبل اليوم: عرض النطاق في أدنى 20% من آخر 120 يومًا (معلومة فقط)."""
    try:
        c = df.close
        mid = c.rolling(20).mean()
        bw = (4 * c.rolling(20).std()) / mid
        sq = bw <= bw.rolling(120).quantile(0.20)
        return bool(sq.shift(1).rolling(10).max().fillna(0).iloc[-1])
    except Exception:
        return None


def analyze(sym, name_arg, raw, cfg):
    if len(raw) < 120:
        return None
    name = name_arg
    df = prepare(raw, cfg)
    last, prev = df.iloc[-1], df.iloc[-2]
    if np.isnan(last.sma50) or np.isnan(last.atr) or last.turn < cfg.min_turnover:
        return None
    half = weekly_is_down(df)
    half_flag = True if half is None else half
    close = float(last.close)
    res = []

    # ---- 1) إشارة اختراق مؤكدة اليوم أو أمس (ما زالت صالحة) ----
    fresh = bool(last.setup)
    carried = (not fresh) and bool(prev.setup) and close > float(prev.hh20p) \
        and close <= float(prev.close) * 1.015
    if fresh or carried:
        cap = round_up(close * (1 + cfg.slip))
        stop = round_down(min(float(last.low10), close - 1.5 * float(last.atr)))
        if stop < cap and (cap - stop) / cap * 100 <= cfg.max_stop_pct:
            qty, risk_sar = size_position(cap, stop, cfg, half_flag)
            rname, rlevel = resistance_info(df, cap)
            rr = None if rlevel is None else (rlevel - cap) / (cap - stop)
            res.append(dict(
                kind="signal", sym=sym, name=name,
                status="جديدة اليوم" if fresh else "من أمس (قائمة)",
                close=close, entry_cap=cap, stop=stop,
                risk_pct=(cap - stop) / cap * 100, qty=qty, risk_sar=risk_sar,
                size_note="نصف حجم (الأسبوعي هابط)" if half_flag else "حجم كامل",
                weekly_down=half_flag, fresh=fresh,
                rel_vol=float(last.volume / last.vavg20),
                resistance=rname, resistance_lvl=rlevel, rr_to_res=rr,
                sma20=float(last.sma20), exit_rule=f"إغلاق تحت SMA20 ({fmt(last.sma20)}) أو الوقف أو 40 يوم",
                alert_up=round_up(close), alert_stop=stop, squeeze=had_squeeze(df),
            ))

    # ---- 2) قريب من الاختراق (لم تتحقق الإشارة اليوم) ----
    elif close > last.sma50:
        hh_next = float(df.high.iloc[-20:].max())  # أعلى 20 يوم سيُقارن بها إغلاق الغد
        dist = (hh_next - close) / close * 100
        if 0 <= dist <= cfg.near_pct:
            trig = round_up(hh_next + tick_size(hh_next))
            cap = round_up(trig * (1 + cfg.slip))
            low10n = float(df.low.iloc[-10:].min())
            stop = round_down(min(low10n, trig - 1.5 * float(last.atr)))
            if stop < cap and (cap - stop) / cap * 100 <= cfg.max_stop_pct:
                qty, risk_sar = size_position(cap, stop, cfg, half_flag)
                res.append(dict(
                    kind="near", sym=sym, name=name,
                    close=close, trigger=trig, entry_cap=cap, stop=stop,
                    dist_pct=dist, risk_pct=(cap - stop) / cap * 100,
                    qty=qty, risk_sar=risk_sar,
                    size_note="نصف حجم" if half_flag else "حجم كامل",
                    weekly_down=half_flag,
                    need_vol=int(cfg.vol_mult * float(last.vavg20)),
                    rel_vol=float(last.volume / last.vavg20),
                ))
    # ---- 2ب) اختراق المستويات (القوة الرقمية): انقلاب يومي + أسبوعي إيجابي + عائد/مخاطرة >= 1.5 ----
    try:
        es = TP.entry_signal(df)
        if es:
            stop_t = round_down(es["stop"])
            emax = round_down(es["e_max"])
            qty, risk_sar = size_position(close, stop_t, cfg, False)
            if qty > 0 and stop_t < close:
                res.append(dict(
                    kind="tpbreak", sym=sym, name=name, close=close, stop=stop_t,
                    target=round_down(es["target"]), rr=es["rr"], e_max=emax,
                    risk_pct=(close - stop_t) / close * 100, qty=qty, risk_sar=risk_sar,
                    level=es["level"], macd_w=es["macd_w"], strategy=TPB_STRAT, status="جديدة اليوم", score=None, grade="-",
                    entry_cap=round_up(close * (1 + cfg.slip))))
    except Exception as ex:  # noqa
        print(f"  تعذر حساب اختراق المستويات لـ {sym}: {ex}", file=sys.stderr)
    # ---- 3) استراتيجيات إضافية قيد الاختبار الحي (تُعرض كفرص فقط إذا كان السوق فوق SMA50) ----
    try:
        import strategies as S
        st = S.build_from_prepared(df, cfg)
        for sname in EXTRA_STRATS:
            setup, stop_s, exit_spec = st[sname]
            if not bool(setup.iloc[-1]) or np.isnan(stop_s.iloc[-1]):
                continue
            cap = round_up(close * (1 + cfg.slip))
            stop = round_down(float(stop_s.iloc[-1]))
            if stop >= cap or (cap - stop) / cap * 100 > cfg.max_stop_pct2:
                continue
            qty, risk_sar = size_position(cap, stop, cfg, half_flag)
            lvl = float(exit_spec[1].iloc[-1])
            what = "أدنى 20 يومًا" if "55" in sname else "SMA50"
            res.append(dict(
                kind="signal2", strategy=sname, sym=sym, name=name,
                status="جديدة اليوم", close=close, entry_cap=cap, stop=stop,
                risk_pct=(cap - stop) / cap * 100, qty=qty, risk_sar=risk_sar,
                size_note="نصف حجم (الأسبوعي هابط)" if half_flag else "حجم كامل",
                rel_vol=float(last.volume / last.vavg20), score=None, grade="-",
                exit_rule=f"إغلاق تحت {what} ({fmt(lvl)}) أو الوقف أو {exit_spec[2]} شمعة"))
    except Exception as ex:  # noqa
        print(f"  تعذر حساب الاستراتيجيات الإضافية لـ {sym}: {ex}", file=sys.stderr)
    return res


# ----------------------------------------------------------------------------
# تقييم القوة (0–100): أخضر قوي / برتقالي متوسط / أحمر ضعيف
# ----------------------------------------------------------------------------
def _grade(score):
    return "strong" if score >= 70 else ("mid" if score >= 45 else "weak")


def _market_pts(mkt, full=10):
    if mkt is None:
        return full / 2
    return full if mkt["above"] else 0


def score_signal(s, mkt):
    rv = s["rel_vol"]
    vol = 25 if rv >= 3 else 18 if rv >= 2 else 10 if rv >= 1.5 else 3        # قوة حجم التداول
    week = 20 if s["weekly_down"] is False else 0                              # الاتجاه الأسبوعي صاعد
    rp = s["risk_pct"]
    stop = 20 if rp <= 4 else 14 if rp <= 6 else 8                             # قرب الوقف
    rr = s["rr_to_res"]
    room = 15 if (rr is None or rr >= 2) else 9 if rr >= 1 else 2              # المجال قبل المقاومة
    fresh = 10 if s["fresh"] else 4                                            # إشارة اليوم أقوى من أمس
    total = vol + week + stop + room + fresh + _market_pts(mkt)
    s["score"], s["grade"] = int(round(total)), _grade(total)


def score_near(s, mkt):
    d = s["dist_pct"]
    close = 30 if d <= 0.5 else 22 if d <= 1 else 15 if d <= 1.5 else 8        # القرب من الاختراق
    week = 25 if s["weekly_down"] is False else 0
    rp = s["risk_pct"]
    stop = 25 if rp <= 4 else 17 if rp <= 6 else 8
    vol = 10 if s["rel_vol"] >= 1 else 4
    total = close + week + stop + vol + _market_pts(mkt)
    s["score"], s["grade"] = int(round(total)), _grade(total)


EMOJI = {"strong": "🟢", "mid": "🟠", "weak": "🔴"}
BASE_STRAT = "اختراق 20 يوم + حجم (الأساس)"
EXTRA_STRATS = ("اختراق 55 يوم (اتجاه طويل)", "تصحيح داخل اتجاه صاعد")
TPB_STRAT = "اختراق المستويات (القوة الرقمية)"
HIDDEN_STRATS = ("اختراق 55 يوم (اتجاه طويل)",)  # مخفية من التقرير، تُسجَّل في السجل الحي فقط


# ----------------------------------------------------------------------------
# سجل الإشارات الحي: يسجل كل إشارة ويقيس نتيجتها بعد 5 و10 و20 شمعة (بوحدة R)
# ----------------------------------------------------------------------------
LOG_COLS = ["date", "sym", "name", "strategy", "status", "score", "grade", "close", "entry_cap", "stop", "r5", "r10", "r20",
            "roe", "de", "nm", "rev_g", "eps_g", "pe", "fcf_m", "cur", "eps", "tp_n", "tp_d", "tp_w", "tp_m", "tp_w_dist"]


def update_signal_log(path, signals, data, date):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        log = pd.read_csv(path, dtype={"sym": str})
    else:
        log = pd.DataFrame(columns=LOG_COLS)
    for c in LOG_COLS:
        if c not in log.columns:
            log[c] = np.nan
    log["strategy"] = log["strategy"].fillna(BASE_STRAT)
    have = set(zip(log["date"].astype(str), log["sym"].astype(str), log["strategy"].astype(str)))
    new = []
    for s_ in signals:
        strat = s_.get("strategy", BASE_STRAT)
        if (str(date), s_["sym"], strat) in have:
            # إشارة مسجلة اليوم سابقًا بلا بيانات مالية (تشغيل أقدم في اليوم نفسه): أكمل الحقول المالية فقط
            m = (log["date"].astype(str) == str(date)) & (log["sym"].astype(str) == s_["sym"]) & (log["strategy"].astype(str) == strat)
            if s_.get("fund") and log.loc[m, "roe"].isna().all() and log.loc[m, "eps"].isna().all():
                for k, v in fund_fields(s_["fund"]).items():
                    log.loc[m, k] = v
            if s_.get("tp") and log.loc[m, "tp_n"].isna().all():
                for k, v in tp_fields(s_["tp"]).items():
                    log.loc[m, k] = v
            continue
        new.append(dict(date=str(date), sym=s_["sym"], name=s_["name"], strategy=strat, status=s_["status"], score=s_["score"],
                        grade=s_["grade"], close=round(s_["close"], 2), entry_cap=s_["entry_cap"], stop=s_["stop"],
                        **fund_fields(s_.get("fund")), **tp_fields(s_.get("tp")), squeeze=s_.get("squeeze")))
    if new:
        log = pd.concat([log, pd.DataFrame(new)], ignore_index=True)
    # حساب النتائج للصفوف الناضجة
    for i, row in log.iterrows():
        df = data.get(str(row["sym"]))
        if df is None:
            continue
        pos = df.index.searchsorted(pd.Timestamp(str(row["date"])))
        if pos >= len(df) or df.index[pos] != pd.Timestamp(str(row["date"])):
            continue
        risk = float(row["entry_cap"]) - float(row["stop"])
        if risk <= 0:
            continue
        for n in (5, 10, 20):
            col = f"r{n}"
            if pd.notna(row[col]) or pos + n >= len(df):
                continue
            window = df.iloc[pos + 1: pos + n + 1]
            if window["low"].min() <= float(row["stop"]):
                log.at[i, col] = -1.0
            else:
                log.at[i, col] = round((float(window["close"].iloc[-1]) - float(row["entry_cap"])) / risk, 2)
    log = log[LOG_COLS]
    log.to_csv(path, index=False, encoding="utf-8-sig")
    return log


def log_summary_html(log):
    """ملخص نتائج الإشارات المسجلة (بعد 5/10/20 شمعة) حسب الاستراتيجية ثم حسب اللون للأساس."""
    if log is None or len(log) == 0:
        return ""
    log = log.copy()
    log["strategy"] = log["strategy"].fillna(BASE_STRAT)

    def cells(label, g):
        out = [label, len(g)]
        for n in (5, 10, 20):
            r = pd.to_numeric(g[f"r{n}"], errors="coerce").dropna()
            out.append("-" if len(r) == 0 else f"{len(r)} صفقة | متوسط {r.mean():+.2f}R | رابحة {int((r > 0).mean() * 100)}%")
        return out

    rows = [cells(k, g) for k, g in log.groupby("strategy")]
    base = log[log["strategy"] == BASE_STRAT]
    rows += [cells(f"الأساس {EMOJI[k]} {n}", base[base["grade"] == k]) for k, n in (("strong", "قوي"), ("mid", "متوسط"), ("weak", "ضعيف"))]
    head = "".join(f"<th>{h}</th>" for h in ["الفئة", "عدد الإشارات", "بعد 5 شمعات", "بعد 10", "بعد 20"])
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return ("<h2>سجل الإشارات الحي (نتيجة كل إشارة ظهرت في الصفحة منذ البدء)</h2>"
            "<p class='muted'>R = الربح مقسومًا على المخاطرة، والوقف يُحتسب بالأدنى خلال المدة. العينة صغيرة في البداية فلا تبنِ عليها قبل عشرات الإشارات.</p>"
            f"<table><tr>{head}</tr>{body}</table>")


# ----------------------------------------------------------------------------
# الصفقات المفتوحة
# ----------------------------------------------------------------------------
def check_positions(pos, data, cfg):
    rows = []
    for _, p in pos.iterrows():
        sym = str(p["symbol"]).strip()
        if sym not in data:
            rows.append(dict(sym=sym, action="لا بيانات", note="تحقق من الرمز"))
            continue
        df = prepare(data[sym], cfg)
        last = df.iloc[-1]
        entry, stop, qty = float(p["entry"]), float(p["stop"]), int(p["qty"])
        close = float(last.close)
        risk = entry - stop
        r_mult = (close - entry) / risk if risk > 0 else np.nan
        pnl = (close - entry) * qty
        held = None
        low_since = None
        if "entry_date" in p and pd.notna(p["entry_date"]):
            ed = pd.to_datetime(p["entry_date"])
            sub = df[df.index >= ed]
            held = len(sub)
            low_since = float(sub.low.min()) if len(sub) else None
        if close <= stop or (low_since is not None and low_since <= stop):
            action = "🔴 الوقف ضُرب — اخرج"
        elif close < float(last.sma20):
            action = "🟠 إغلاق تحت SMA20 — بع عند افتتاح الغد"
        elif held is not None and held >= cfg.max_bars:
            action = "🟠 مرت 40 شمعة — اخرج"
        else:
            action = "🟢 استمر"
        rows.append(dict(sym=sym, entry=entry, stop=stop, qty=qty, close=close,
                         sma20=float(last.sma20), r=r_mult, pnl=pnl, held=held,
                         open_risk=max(0.0, (entry - stop) * qty), action=action))
    return rows


# ----------------------------------------------------------------------------
# التقرير
# ----------------------------------------------------------------------------
def market_state(idx_df):
    if idx_df is None or len(idx_df) < 55:
        return None
    c = idx_df["close"]
    s50 = c.rolling(50).mean().iloc[-1]
    return dict(close=float(c.iloc[-1]), sma50=float(s50), above=bool(c.iloc[-1] > s50),
                date=idx_df.index[-1].date())


TPB_NOTE = ("اختبار 10 سنوات (244 سهمًا): معامل الربح 1.17 (1.18 منذ 2023)، نسبة الربح نحو 33% وتتوالى الخسائر؛ "
            "ميزة صغيرة وقائمة مرشحين فقط. الأسبوعي السلبي غير مدرج لأن الاختبار لم يجد فيه ميزة. "
            "الماكد الأسبوعي معلومة فقط: مع الماكد فوق الإشارة كان معامل الربح 1.29 منذ 2023 مقابل 1.18، لكنه أضعف قبل 2023، فلا يُستبعد به سهم.")


def tpb_text_lines(tpb):
    L = ["— اختراق المستويات: يومي ✅ أسبوعي ✅ وعائد/مخاطرة ≥ 1.5 —"]
    if not tpb:
        L.append("لا يوجد اليوم.")
    for s in (tpb or []):
        L.append(f"✅ {s['sym']} {s['name']}: إغلاق {fmt(s['close'])} | دخول غدًا بحد أقصى {fmt(s['e_max'])} "
                 f"| وقف {fmt(s['stop'])} ({fmt(s['risk_pct'], 1)}%) | هدف {fmt(s['target'])} (عائد/مخاطرة {fmt(s['rr'], 1)}) "
                 f"| {s['qty']} سهم مخاطرة {fmt(s['risk_sar'], 0)} | ماكد أسبوعي {'✅' if s.get('macd_w') else '❌'}")
    L.append("خروج: الوقف أو الهدف أو 30 يومًا. لا تدخل إن افتتح السهم فوق الحد الأقصى. " + TPB_NOTE)
    return L


def build_text(date, mkt, pos_rows, signals, near, cfg, slots, risk_left, signals2=None, tpb=None):
    L = []
    L.append(f"📊 مسح تداول — {date}")
    L.append(BACKTEST_WARNING)
    if mkt:
        arrow = "فوق" if mkt["above"] else "تحت"
        L.append(f"المؤشر العام {fmt(mkt['close'], 0)} {arrow} SMA50 ({fmt(mkt['sma50'], 0)})"
                 + ("" if mkt["above"] else "  ⚠️ السوق ضعيف: الأفضل تقليل الحجم أو الانتظار"))
    else:
        L.append("حالة المؤشر العام: غير متاحة")
    gate = bool(mkt) and not mkt["above"]
    if gate:
        L.append("🚫 لا تداول اليوم: المؤشر العام تحت SMA50 — القوائم التالية للاطلاع فقط وليست فرصًا.")
    L.append("")
    L.append("— إشارات اختراق مؤكدة —")
    if not signals:
        L.append("لا يوجد اليوم.")
    for s in signals:
        L.append(f"{EMOJI[s['grade']]} {s['score']} | {s['sym']} {s['name']} [{s['status']}] إغلاق {fmt(s['close'])} | دخول غدًا بسعر أقصى {fmt(s['entry_cap'])} "
                 f"| وقف {fmt(s['stop'])} ({fmt(s['risk_pct'], 1)}%) | {s['qty']} سهم ({s['size_note']}) مخاطرة {fmt(s['risk_sar'], 0)} "
                 f"| حجم×{fmt(s['rel_vol'], 1)} | مقاومة {s['resistance']} {fmt(s['resistance_lvl'])}")
        if s.get("fund"):
            L.append(f"   📋 {fund_text(s['fund'])}")
        L.extend(tp_lines(s.get("tp")))
    L.append("")
    L.append("— قريبة من الاختراق (أوامر شرطية) —")
    if not near:
        L.append("لا يوجد.")
    for s in near:
        L.append(f"{EMOJI[s['grade']]} {s['score']} | {s['sym']} {s['name']}: إغلاق {fmt(s['close'])} | تفعيل فوق {fmt(s['trigger'])} (سعر أقصى {fmt(s['entry_cap'])}) "
                 f"| وقف {fmt(s['stop'])} | {s['qty']} سهم | يلزم حجم > {s['need_vol']:,}")
        L.extend(tp_lines(s.get("tp")))
    L.append("")
    L.extend(tpb_text_lines(tpb))
    L.append("")
    L.append("— استراتيجيات إضافية قيد الاختبار الحي (فرص فقط إذا كان السوق فوق SMA50) —")
    if not signals2:
        L.append("لا يوجد.")
    for s_ in (signals2 or []):
        L.append(f"[{s_['strategy']}] {s_['sym']} {s_['name']}: إغلاق {fmt(s_['close'])} | دخول غدًا بسعر أقصى {fmt(s_['entry_cap'])} "
                 f"| وقف {fmt(s_['stop'])} ({fmt(s_['risk_pct'], 1)}%) | {s_['qty']} سهم ({s_['size_note']}) | {s_['exit_rule']}")
        if s_.get("fund"):
            L.append(f"   📋 {fund_text(s_['fund'])}")
        L.extend(tp_lines(s_.get("tp")))
    L.append("")
    L.append("🔺 القوة الرقمية الثلاثية معلومة فقط (إعادة بناء مستنتجة لمنهجية مدرسة القوة الرقمية؛ اختبارها التاريخي لم يُظهر أفضلية منذ 2023). "
             "عودة الإطار = إغلاق فوق قمة آخر شمعة بيعية معتمدة، والأهداف = تلك القمة + 1× و2× و3× مدى الشمعة.")
    L.append("📋 البيانات المالية معلومة فقط (TTM الحالية) ولا تدخل في الدرجة؛ تُسجَّل مع الإشارات لتقييمها لاحقًا.")
    L.append("التقييم: 🟢 قوي (70+)  🟠 متوسط (45–69)  🔴 ضعيف (أقل من 45) — الأقوى أولًا")
    L.append("تذكير: لا تدخل إن افتتح السهم فوق السعر الأقصى. الخروج بإغلاق تحت SMA20 أو الوقف.")
    L.append(DISCLAIMER)
    return "\n".join(L)


def build_text_compact(date, mkt, pos_rows, signals, cfg, slots, risk_left, tpb=None):
    """رسالة تيليجرام مختصرة: إشارات دخول مؤكدة + إشارات خروج لصفقاتك فقط."""
    L = [f"📊 {date}"]
    gate = bool(mkt) and not mkt["above"]
    if mkt:
        L.append(f"المؤشر {fmt(mkt['close'], 0)} " + ("فوق" if mkt["above"] else "تحت") + f" SMA50 ({fmt(mkt['sma50'], 0)})")
    L.append("")
    L.append("🔺 الدخول")
    if gate:
        L.append("🚫 لا دخول: المؤشر العام تحت SMA50.")
    elif not signals:
        L.append("لا إشارة دخول اليوم.")
    else:
        for s in signals[:3]:
            L.append(f"{EMOJI[s['grade']]} {s['sym']} {s['name']}: دخول غدًا بسعر أقصى {fmt(s['entry_cap'])} | وقف {fmt(s['stop'])} ({fmt(s['risk_pct'], 1)}%) "
                     f"| {s['qty']} سهم ({s['size_note']}) | مخاطرة {fmt(s['risk_sar'], 0)}")
    L.append("")
    L.append("🔺 اختراق المستويات (يومي ✅ أسبوعي ✅)")
    if not tpb:
        L.append("لا يوجد اليوم.")
    for s in (tpb or [])[:3]:
        L.append(f"✅ {s['sym']} {s['name']}: دخول غدًا بحد أقصى {fmt(s['e_max'])} | وقف {fmt(s['stop'])} ({fmt(s['risk_pct'], 1)}%) "
                 f"| هدف {fmt(s['target'])} | {s['qty']} سهم | مخاطرة {fmt(s['risk_sar'], 0)} | ماكد أسبوعي {'✅' if s.get('macd_w') else '❌'}")
    L.append("")
    L.append("لا تدخل إن افتتح السهم فوق السعر الأقصى. الخروج بإغلاق تحت SMA20 أو الوقف (وللمستويات: الوقف أو الهدف).")
    L.append(DISCLAIMER)
    return "\n".join(L)


class Raw(str):
    """نص HTML لا يُهرَّب."""


def tv_link(sym):
    return Raw(f'<a href="https://www.tradingview.com/chart/?symbol=TADAWUL%3A{sym}" target="_blank" rel="noopener">{sym}</a>')


def build_html(date, mkt, pos_rows, signals, near, cfg, slots, risk_left, log_html="", signals2=None, tpb=None):
    e = html.escape

    def table(head, rows, classes=None):
        if not rows:
            return "<p class='muted'>لا يوجد.</p>"
        h = "".join(f"<th>{e(x)}</th>" for x in head)
        classes = classes or [""] * len(rows)
        b = "".join(f'<tr class="{k}">' + "".join(f"<td>{c if isinstance(c, Raw) else e(str(c))}</td>" for c in r) + "</tr>" for r, k in zip(rows, classes))
        return f"<table><tr>{h}</tr>{b}</table>"

    if mkt:
        cls = "ok" if mkt["above"] else "bad"
        mtxt = (f"المؤشر العام {fmt(mkt['close'], 0)} — {'فوق' if mkt['above'] else 'تحت'} SMA50 ({fmt(mkt['sma50'], 0)})"
                + ("" if mkt["above"] else " — السوق ضعيف: قلّل الحجم أو انتظر"))
    else:
        cls, mtxt = "muted", "حالة المؤشر العام غير متاحة"

    sig_cls = [s["grade"] for s in signals]
    near_cls = [s["grade"] for s in near]
    sig_rows = [[s["score"], tv_link(s["sym"]), s["name"], s["status"], fmt(s["close"]), fmt(s["entry_cap"]), fmt(s["stop"]),
                 f"{fmt(s['risk_pct'], 1)}%", s["qty"], fmt(s["risk_sar"], 0), s["size_note"],
                 fmt(s["rel_vol"], 1), f"{s['resistance']} {fmt(s['resistance_lvl'])}",
                 "-" if s["rr_to_res"] is None else fmt(s["rr_to_res"], 1), fund_text(s.get("fund")) or "-", tp_html(s.get("tp")),
                 {True: "✅ بعد انضغاط", False: "بدون انضغاط"}.get(s.get("squeeze"), "-")] for s in signals]
    near_rows = [[s["score"], tv_link(s["sym"]), s["name"], fmt(s["close"]), f"{fmt(s['dist_pct'], 1)}%", fmt(s["trigger"]),
                  fmt(s["entry_cap"]), fmt(s["stop"]), s["qty"], fmt(s["risk_sar"], 0), f"{s['need_vol']:,}",
                  fund_text(s.get("fund")) or "-", tp_html(s.get("tp"))]
                 for s in near]
    pos_tbl = [[tv_link(r["sym"]), fmt(r.get("entry")), fmt(r.get("stop")), r.get("qty", ""), fmt(r.get("close")),
                fmt(r.get("sma20")), fmt(r.get("r"), 1), fmt(r.get("pnl"), 0), r["action"]] for r in pos_rows]

    sig2_rows = [[s_["strategy"], tv_link(s_["sym"]), s_["name"], fmt(s_["close"]), fmt(s_["entry_cap"]), fmt(s_["stop"]),
                  f"{fmt(s_['risk_pct'], 1)}%", s_["qty"], fmt(s_["risk_sar"], 0), s_["size_note"], s_["exit_rule"],
                  fund_text(s_.get("fund")) or "-", tp_html(s_.get("tp"))]
                 for s_ in (signals2 or [])]
    tpb_rows = [[tv_link(s_["sym"]), s_["name"], fmt(s_["close"]), fmt(s_["e_max"]), fmt(s_["stop"]), f"{fmt(s_['risk_pct'], 1)}%",
                 fmt(s_["target"]), fmt(s_["rr"], 1), s_["qty"], fmt(s_["risk_sar"], 0),
                 "✅" if s_.get("macd_w") else "❌"] for s_ in (tpb or [])]
    tpb_html = f"""<h2>اختراق المستويات: يومي ✅ أسبوعي ✅ وعائد/مخاطرة ≥ 1.5</h2>
<p class='muted'>{e(TPB_NOTE)} الخروج: الوقف أو الهدف أو 30 يومًا.</p>
{table(["الرمز","الشركة","الإغلاق","أعلى دخول غدًا","الوقف","المخاطرة/سهم","الهدف (+2)","عائد/مخاطرة","الكمية","المخاطرة ر.س","ماكد أسبوعي"], tpb_rows)}"""
    gate = bool(mkt) and not mkt["above"]
    lists_html = f"""<div class="banner muted">🟢 قوي (70+) &nbsp; 🟠 متوسط (45–69) &nbsp; 🔴 ضعيف (أقل من 45) — مرتبة من الأقوى. التقييم من 100: حجم التداول، الاتجاه الأسبوعي، قرب الوقف، المجال قبل المقاومة، حداثة الإشارة، حالة السوق.</div>
<h2>إشارات اختراق مؤكدة (للدخول في الجلسة القادمة)</h2>
{table(["القوة","الرمز","الشركة","الحالة","الإغلاق","سعر أقصى للدخول","الوقف","المخاطرة/سهم","الكمية","المخاطرة ر.س","الحجم","حجم×المتوسط","المقاومة","عائد/مخاطرة للمقاومة","المالية (معلومة فقط)","القوة الثلاثية: العودة والأهداف (معلومة فقط)","انضغاط بولينجر قبلها (معلومة فقط)"], sig_rows, sig_cls)}
<h2>قريبة من الاختراق (أوامر شرطية)</h2>
{table(["القوة","الرمز","الشركة","الإغلاق","المسافة","سعر التفعيل","سعر أقصى","الوقف","الكمية","المخاطرة ر.س","حجم مطلوب للتأكيد","المالية (معلومة فقط)","القوة الثلاثية: العودة والأهداف (معلومة فقط)"], near_rows, near_cls)}
<h2>استراتيجيات إضافية قيد الاختبار الحي (تصحيح داخل اتجاه صاعد)</h2>
<p class='muted'>أفضل أداءً في الاختبار التاريخي حين يكون السوق فوق SMA50، لكنها لم تُختبر حيًا بعد. حجمها صغير حتى تثبت نفسها. اختراق 55 يومًا مخفي من القائمة ويُسجَّل في السجل الحي فقط (معامل ربحه 0.30 في 2025–2026).</p>
{table(["الاستراتيجية","الرمز","الشركة","الإغلاق","سعر أقصى للدخول","الوقف","المخاطرة/سهم","الكمية","المخاطرة ر.س","الحجم","الخروج","المالية (معلومة فقط)","القوة الثلاثية: العودة والأهداف (معلومة فقط)"], sig2_rows)}"""
    if gate:
        lists_html = ('<div class="banner bad big">🚫 لا تداول اليوم: المؤشر العام تحت SMA50. حسب الاختبار التاريخي هذا النوع من الأسواق تخسر فيه استراتيجيات الاتجاه أو تتعادل.</div>'
                      '<details><summary>عرض القوائم للاطلاع فقط (ليست فرصًا)</summary>' + lists_html + '</details>')
    return f"""<!doctype html><html dir="rtl" lang="ar"><head><meta charset="utf-8">
<title>مسح تداول {date}</title>
<style>
body{{font-family:Tahoma,Arial,sans-serif;margin:24px;background:#fafafa;color:#222}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:13px}}
th,td{{border:1px solid #ddd;padding:6px 8px;text-align:center}} th{{background:#f0f0f0}}
.banner{{padding:10px 14px;border-radius:6px;margin:10px 0}}
tr.strong td{{background:#d7f0dd}} tr.mid td{{background:#fff0d6}} tr.weak td{{background:#fbdcd8}}
.ok{{background:#e6f4ea}} .bad{{background:#fdecea}} .muted{{color:#888}}
.foot{{margin-top:30px;color:#666;font-size:12px}}
.runbtn{{display:inline-block;background:#1a7f37;color:#fff;padding:9px 16px;border-radius:6px;text-decoration:none;font-size:14px}}
.big{{font-size:17px;font-weight:bold}} summary{{cursor:pointer;margin:10px 0;color:#555}}
</style></head><body>
<h1>📊 مسح تداول — {date}</h1>
<p><a class="runbtn" href="https://github.com/abualwaleed123/tasi-daily-scan/actions/workflows/scan.yml" target="_blank">▶ تشغيل المسح الآن (يفتح GitHub: اضغط Run workflow ثم انتظر دقيقتين وحدّث هذه الصفحة)</a></p>
<div class="banner bad">{e(BACKTEST_WARNING)}</div>
<div class="banner {cls}">{e(mtxt)}</div>
{lists_html}
{tpb_html}
{log_html}
<p class="foot">الدخول: لا تشترِ إن افتتح السهم فوق السعر الأقصى. الخروج: إغلاق يومي تحت SMA20 أو ضرب الوقف أو مرور 40 شمعة.<br>{DISCLAIMER}</p>
</body></html>"""


def send_telegram(text):
    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        return
    try:
        import requests
        parts, cur = [], ""
        for line in text.split("\n"):
            if len(cur) + len(line) + 1 > 3900 and cur:
                parts.append(cur)
                cur = ""
            cur += line + "\n"
        if cur.strip():
            parts.append(cur)
        for part in parts:
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": part}, timeout=20)
        print("تم الإرسال إلى تيليجرام")
    except Exception as ex:  # noqa
        print(f"تعذر الإرسال لتيليجرام: {ex}", file=sys.stderr)


# ----------------------------------------------------------------------------
# التشغيل
# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="ماسح تداول اليومي")
    ap.add_argument("--universe", default="universe.csv", help="ملف الرموز (ticker,company)")
    ap.add_argument("--names-ar", default="names_ar.csv", help="ملف الأسماء العربية (ticker,name_ar)")
    ap.add_argument("--positions", default="positions.csv", help="صفقاتك المفتوحة")
    ap.add_argument("--out", default="reports", help="مجلد التقارير")
    ap.add_argument("--csv-dir", default=None, help="استخدم ملفات CSV بدل Yahoo")
    ap.add_argument("--risk", type=float, default=1000, help="أقصى خسارة للصفقة (ر.س)")
    ap.add_argument("--max-pos", type=float, default=17000, help="أقصى حجم مركز (ر.س)")
    ap.add_argument("--max-open", type=int, default=2)
    ap.add_argument("--max-open-risk", type=float, default=1500)
    ap.add_argument("--vol-mult", type=float, default=1.5)
    ap.add_argument("--min-turnover", type=float, default=1_000_000)
    ap.add_argument("--near-pct", type=float, default=2.5, help="المسافة القصوى للاختراق %%")
    ap.add_argument("--max-stop-pct", type=float, default=8.0, help="أقصى بُعد للوقف عن سعر الدخول %%")
    ap.add_argument("--log", default=None, help="مسار سجل الإشارات الحي (csv)؛ مثال data/signals_log.csv")
    ap.add_argument("--no-tv", action="store_true", help="لا تستخدم TradingView لتصحيح آخر شمعة والمؤشر")
    ap.add_argument("--max-stop-pct2", type=float, default=12.0, help="أقصى بُعد للوقف للاستراتيجيتين الإضافيتين %%")
    ap.add_argument("--slip", type=float, default=0.01, help="هامش السعر الأقصى فوق الإغلاق")
    ap.add_argument("--max-bars", type=int, default=40)
    ap.add_argument("--top", type=int, default=15, help="أقصى عدد في كل قائمة")
    ap.add_argument("--public", action="store_true",
                    help="للنشر العام: لا تُحفظ صفقاتك المفتوحة في ملفات التقرير (تبقى في رسالة تيليجرام)")
    ap.add_argument("--open", action="store_true", help="افتح التقرير في المتصفح")
    ap.add_argument("--full-telegram", action="store_true", help="أرسل التقرير الكامل بدل الرسالة المختصرة")
    cfg = ap.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    uni = load_universe(cfg.universe)
    tickers = uni["ticker"].tolist()
    names = dict(zip(uni.ticker, uni.company))
    if Path(cfg.names_ar).exists():  # الاسم العربي إن وُجد وإلا الإنجليزي
        ar = pd.read_csv(cfg.names_ar, dtype=str).dropna()
        names.update(dict(zip(ar.ticker.str.strip(), ar.name_ar.str.strip())))

    pos = pd.DataFrame()
    if Path(cfg.positions).exists():
        pos = pd.read_csv(Path(cfg.positions), dtype={"symbol": str}, comment="#")
        pos = pos.dropna(subset=["symbol"]) if len(pos) else pos
    pos_syms = [str(s).strip() for s in pos["symbol"]] if len(pos) else []

    need = list(dict.fromkeys(tickers + pos_syms + ["^TASI"]))
    print(f"تحميل البيانات لـ {len(need)} رمز ...", file=sys.stderr)
    if cfg.csv_dir:
        data = load_csv_dir(cfg.csv_dir, tickers + pos_syms)
        idx = load_csv_dir(cfg.csv_dir, ["TASI"]).get("TASI")
    else:
        data = fetch_yahoo([t for t in need if t != "^TASI"], period="5y")
        idx = None
        tv_mkt = fetch_tv_index()
        if tv_mkt is None:
            idx = fetch_index()
    if not data:
        print("لم يتم تحميل أي بيانات. تحقق من الإنترنت أو من تثبيت yfinance.", file=sys.stderr)
        return 1

    exp = expected_session()
    patched = 0
    if not cfg.csv_dir and not cfg.no_tv:
        patched = patch_with_tv(data, exp)
        print(f"  شموع مصححة من TradingView: {patched}", file=sys.stderr)
    last_dates = pd.Series({k: v.index[-1] for k, v in data.items()})
    date = last_dates.max().date()
    print(f"آخر تاريخ بيانات: {date}", file=sys.stderr)
    # تجاهل الأسهم المتوقفة (آخر بيانات أقدم من أسبوع)
    data = {k: v for k, v in data.items() if (last_dates.max() - v.index[-1]).days <= 7}

    if cfg.csv_dir:
        mkt = market_state(idx)
    else:
        mkt = dict(tv_mkt, date=date) if tv_mkt else market_state(idx)
    stale = None
    if not cfg.csv_dir and date < exp:
        stale = f"⚠️ بيانات Yahoo متأخرة: آخر تاريخ {date} والمتوقع {exp}. لا تعتمد على هذا التقرير، أعد التشغيل لاحقًا."

    pos_rows = []  # لا تُعرض الصفقات المفتوحة في التقرير بقرار المستخدم
    active = [r for r in pos_rows if "close" in r and r["action"].startswith("🟢")]
    open_risk = sum(r["open_risk"] for r in active)
    n_open = len(active)
    slots = cfg.max_open - n_open
    risk_left = max(0.0, cfg.max_open_risk - open_risk)

    signals, near, signals2, tpb = [], [], [], []
    for sym in tickers:
        if sym not in data or sym in pos_syms:
            continue
        out = analyze(sym, names.get(sym, ""), data[sym], cfg)
        if not out:
            continue
        for o in out:
            {"signal": signals, "near": near, "signal2": signals2, "tpbreak": tpb}[o["kind"]].append(o)

    for x in signals:
        score_signal(x, mkt)
    for x in near:
        score_near(x, mkt)
    signals.sort(key=lambda x: -x["score"])
    near.sort(key=lambda x: -x["score"])
    signals2.sort(key=lambda x: (x["strategy"], x["risk_pct"]))
    tpb.sort(key=lambda x: -x["rr"])
    tpb = tpb[:cfg.top]
    # الاستراتيجيات المخفية من التقرير تبقى مسجّلة بصمت في السجل الحي للتقييم
    signals2_all = signals2
    signals2 = [x for x in signals2_all if x["strategy"] not in HIDDEN_STRATS][:cfg.top * 2]
    signals, near = signals[:cfg.top], near[:cfg.top]

    if not cfg.csv_dir and not cfg.no_tv:
        fund = fetch_tv_fundamentals([x["sym"] for x in signals + near + signals2_all + tpb])
        for x in signals + near + signals2_all + tpb:
            x["fund"] = fund.get(x["sym"])
    for x in signals + near + signals2_all + tpb:
        x["tp"] = tp_info(data[x["sym"]])
    log_html = ""
    if cfg.log:
        log_df = update_signal_log(cfg.log, signals + signals2_all + tpb, data, date)
        log_html = log_summary_html(log_df)
    text = build_text(date, mkt, pos_rows, signals, near, cfg, slots, risk_left, signals2, tpb)
    page = build_html(date, mkt, pos_rows, signals, near, cfg, slots, risk_left, log_html, signals2, tpb)
    if stale:
        text = stale + "\n\n" + text
        page = page.replace("<h1>", f'<div class="banner bad">{html.escape(stale)}</div><h1>', 1)
    note = f"ℹ️ آخر شمعة لـ {patched} سهم صُحّحت من TradingView لأن Yahoo متأخر." if patched else None
    if note:
        text = note + "\n" + text
        page = page.replace("<h1>", f'<div class="banner muted">{html.escape(note)}</div><h1>', 1)

    if cfg.public:
        saved_text = build_text(date, mkt, [], signals, near, cfg, cfg.max_open, cfg.max_open_risk, signals2, tpb)
        saved_page = build_html(date, mkt, [], signals, near, cfg, cfg.max_open, cfg.max_open_risk, log_html, signals2, tpb)
        if stale:
            saved_text = stale + "\n\n" + saved_text
            saved_page = saved_page.replace("<h1>", f'<div class="banner bad">{html.escape(stale)}</div><h1>', 1)
        if note:
            saved_text = note + "\n" + saved_text
            saved_page = saved_page.replace("<h1>", f'<div class="banner muted">{html.escape(note)}</div><h1>', 1)
    else:
        saved_text, saved_page = text, page
    out_dir = Path(cfg.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{date}.txt").write_text(saved_text, encoding="utf-8")
    (out_dir / f"{date}.html").write_text(saved_page, encoding="utf-8")
    (out_dir / "index.html").write_text(saved_page, encoding="utf-8")
    rows = [dict({k: v for k, v in s.items() if k not in ("fund", "tp")}, list="signal") for s in signals] + \
           [dict({k: v for k, v in s.items() if k not in ("fund", "tp")}, list="near") for s in near]
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / f"{date}.csv", index=False, encoding="utf-8-sig")

    print(text)
    if cfg.full_telegram:
        send_telegram(text)
    else:
        tg = build_text_compact(date, mkt, pos_rows, signals, cfg, slots, risk_left, tpb)
        if stale:
            tg = stale + "\n\n" + tg
        send_telegram(tg)
    if cfg.open:
        import webbrowser
        webbrowser.open((out_dir / f"{date}.html").resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
