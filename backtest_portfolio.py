#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""محاكاة محفظة بقواعد المضارب: حساب 96,000 ريال، مخاطرة 1% من الحساب للصفقة، سقف المركز ثلث الحساب،
سهمان كحد أقصى معًا، الدخول افتتاح اليوم التالي، الوقف الأدنى من (أدنى 10 أيام) و(الإغلاق-1.5 ATR) وبُعده 1%–10%،
الخروج: إغلاق تحت SMA20 (بيع افتتاح اليوم التالي) أو الوقف (بفجوة الافتتاح إن وُجدت) أو بعد 40 يومًا. تكلفة 0.06% لكل جهة.
إشارتان: ارتداد في اتجاه صاعد (+سوق فوق متوسطه) واختراق بحجم، وثالثة تجمعهما (الأولوية للأعلى سيولة عند التزاحم).
يُحسب منحنى الحساب يوميًا بتقييم المراكز بالإغلاق. يُعاد التشغيل لكل فترة برأس مال 96,000 جديد.
قيود: بيانات ياهو، تحيز البقاء، لا انزلاق، ولا يحاكي رفض الأوامر أو الإيقافات الفعلية في دراية."""
import sys
import numpy as np
import pandas as pd
import tasi_scanner as T
import triple_power as TP
from backtest_levels import COST
from backtest_pb import rsi14, market_proxy

MIN_TURN = 1_000_000
START_EQ = 96_000.0
RISK_PCT = 0.01
MAX_POS = 2
CAP_FRAC = 1 / 3


def candidates(sym, df, mkt, msma):
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    v = df.volume.values.astype(float)
    n = len(df); idx = df.index; cs = df.close
    sma20 = cs.rolling(20).mean().values; sma50 = cs.rolling(50).mean().values
    tr = pd.concat([df.high - df.low, (df.high - cs.shift()).abs(), (df.low - cs.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().values; rs = rsi14(cs).values
    turn = (df.close * df.volume).rolling(20).mean().values
    low10 = df.low.rolling(10).min().values
    hh20 = df.high.shift(1).rolling(20).max().values
    v20 = pd.Series(v).rolling(20).mean().values
    wb, _ = TP.resample_complete(df, "W"); wc = wb.close; ws = wc.rolling(20).mean()
    wdown = ((wc < ws) & (ws < ws.shift(3))).reindex(idx, method="ffill").fillna(False).astype(bool).values
    mk = (mkt.reindex(idx, method="ffill") > msma.reindex(idx, method="ffill")).fillna(False).values
    pb = np.zeros(n, bool); br = np.zeros(n, bool)
    for i in range(60, n):
        if np.isnan(atr[i]) or np.isnan(sma50[i - 5]) or np.isnan(rs[i]) or np.isnan(hh20[i]) or v20[i] <= 0: continue
        if wdown[i] or turn[i] < MIN_TURN: continue
        pb[i] = (c[i] > sma20[i] and c[i] > sma50[i] and sma50[i] > sma50[i - 5] and l[i] <= sma20[i] + 0.5 * atr[i] and 40 <= rs[i] <= 60)
        br[i] = (c[i] > hh20[i] and v[i] >= 1.5 * v20[i] and c[i] > sma50[i])
    sigs = {"PB": pb & mk, "BR": br}
    out = []
    for sname, sig in sigs.items():
        free = 0
        for i in np.flatnonzero(sig):
            if i < free or i >= n - 2: continue
            entry = o[i + 1]
            stop = T.round_down(min(low10[i], c[i] - 1.5 * atr[i]))
            if np.isnan(stop) or entry <= stop: continue
            risk = entry - stop
            if risk / entry < 0.01 or risk / entry > 0.10: continue
            ex = None; j = i + 1
            while j < n - 1:
                if l[j] <= stop: ex, jx = min(stop, o[j]), j; break
                if c[j] < sma20[j]: ex, jx = o[j + 1], j + 1; break
                if j - i >= 40: ex, jx = c[j], j; break
                j += 1
            if ex is None: break
            out.append(dict(sym=sym, sig=sname, entry_date=idx[i + 1], exit_date=idx[jx], entry=entry, stop=stop,
                            exit=ex, turn=turn[i]))
            free = jx + 1
    return out


def simulate(cands, closes, dates, start, rng=None):
    """closes: dict sym -> Series مُعاد فهرستها على كل التواريخ (ffill)."""
    cands = [x for x in cands if x["entry_date"] >= start]
    by_entry = {}
    for x in cands: by_entry.setdefault(x["entry_date"], []).append(x)
    dates = [d for d in dates if d >= start]
    cash = START_EQ; hold = []; exits = {}; trades = []; eq = {}; last_mark = {}
    in_mkt = 0

    def do_exits(d):
        nonlocal cash
        for p in list(exits.get(d, [])):
            cash += p["sh"] * p["x"]["exit"] * (1 - COST)
            pnl = p["sh"] * (p["x"]["exit"] * (1 - COST) - p["x"]["entry"] * (1 + COST))
            risk_amt = p["sh"] * (p["x"]["entry"] - p["x"]["stop"])
            trades.append(dict(date=d, pnl=pnl, r=pnl / risk_amt if risk_amt > 0 else np.nan, sym=p["x"]["sym"]))
            hold.remove(p); exits[d].remove(p)

    for d in dates:
        do_exits(d)
        cand = sorted(by_entry.get(d, []), key=lambda x: -x["turn"])
        if rng is not None:
            cand = list(cand); rng.shuffle(cand)
        for x in cand:
            if len(hold) >= MAX_POS: break
            if any(p["x"]["sym"] == x["sym"] for p in hold): continue
            equity = cash + sum(p["sh"] * last_mark.get(p["x"]["sym"], p["x"]["entry"]) for p in hold)
            risk = x["entry"] - x["stop"]
            sh = int(min(RISK_PCT * equity / risk, equity * CAP_FRAC / x["entry"]))
            if sh < 1 or sh * x["entry"] * (1 + COST) > cash: continue
            cash -= sh * x["entry"] * (1 + COST)
            p = dict(x=x, sh=sh); hold.append(p)
            exits.setdefault(x["exit_date"], []).append(p)
        do_exits(d)
        for p in hold:
            s = closes[p["x"]["sym"]].get(d, np.nan)
            if not np.isnan(s): last_mark[p["x"]["sym"]] = s
        eq[d] = cash + sum(p["sh"] * last_mark.get(p["x"]["sym"], p["x"]["entry"]) for p in hold)
        in_mkt += 1 if hold else 0
    return pd.Series(eq), pd.DataFrame(trades), in_mkt / max(len(dates), 1)


def summarize(label, eq, tr, expo):
    if len(eq) < 30 or len(tr) == 0:
        print(f"  {label}: بيانات غير كافية"); return
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    final = eq.iloc[-1]
    cagr = (final / START_EQ) ** (1 / yrs) - 1 if final > 0 else -1
    dd = (eq / eq.cummax() - 1).min()
    try:
        mret = eq.resample("ME").last().pct_change().dropna()
    except ValueError:
        mret = eq.resample("M").last().pct_change().dropna()
    losing = 0; worst_streak = 0
    for p in tr.sort_values("date").pnl:
        losing = losing + 1 if p < 0 else 0
        worst_streak = max(worst_streak, losing)
    print(f"  {label}: صفقات={len(tr)} نجاح={(tr.pnl>0).mean()*100:.0f}% متوسط R={tr.r.mean():+.2f} "
          f"النهاية={final:,.0f} سنويًا={cagr*100:+.1f}% أقصى تراجع={dd*100:.1f}% أسوأ شهر={mret.min()*100:.1f}% "
          f"أطول سلسلة خسائر={worst_streak} وقت داخل السوق={expo*100:.0f}%")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tk = T.load_universe("universe.csv")["ticker"].tolist()
    data = {k: v for k, v in T.fetch_yahoo(tk, period="10y").items() if len(v) >= 300}
    print("أسهم:", len(data))
    mkt, msma = market_proxy(data)
    allc = []
    for s, df in data.items(): allc += candidates(s, df, mkt, msma)
    dates = sorted(set().union(*[set(df.index) for df in data.values()]))
    di = pd.DatetimeIndex(dates)
    closes = {s: df.close.reindex(di).ffill() for s, df in data.items()}
    variants = {"ارتداد+السوق": [x for x in allc if x["sig"] == "PB"],
                "اختراق بحجم": [x for x in allc if x["sig"] == "BR"],
                "الاثنان معًا": allc}
    periods = {"كل الفترة": pd.Timestamp("2000-01-01"), "2023+": pd.Timestamp("2023-01-01"), "2025+": pd.Timestamp("2025-01-01")}
    print(f"الحساب الابتدائي {START_EQ:,.0f} | مخاطرة {RISK_PCT*100:.0f}% | سقف المركز ثلث | أقصى {MAX_POS} صفقات")
    for vname, cands in variants.items():
        print(f"\n===== {vname} (مرشحون: {len(cands)}) =====")
        for pname, start in periods.items():
            eq, tr, expo = simulate(cands, closes, dates, start)
            summarize(pname, eq, tr, expo)
    print("\n===== اختيار عشوائي بين المرشحين المتزاحمين (30 تكرارًا) بدل ترتيب السيولة =====")
    for vname, cands in variants.items():
        for pname, start in periods.items():
            res = []
            for seed in range(30):
                eq, tr, expo = simulate(cands, closes, dates, start, np.random.default_rng(seed))
                if len(eq) < 30 or len(tr) == 0: continue
                yrs = (eq.index[-1] - eq.index[0]).days / 365.25
                fin = eq.iloc[-1]
                res.append(((fin / START_EQ) ** (1 / yrs) - 1 if fin > 0 else -1, (eq / eq.cummax() - 1).min(), tr.r.mean(), len(tr)))
            if not res: continue
            a = np.array(res)
            q = lambda col, p: np.percentile(a[:, col], p)
            print(f"  {vname} | {pname}: سنويًا وسيط {q(0,50)*100:+.1f}% (من {q(0,10)*100:+.1f}% إلى {q(0,90)*100:+.1f}%) | أقصى تراجع وسيط {q(1,50)*100:.1f}% (أسوأ {q(1,10)*100:.1f}%) | متوسط R وسيط {q(2,50):+.2f} | صفقات وسيط {q(3,50):.0f}")
    print("\nتنبيه: التراجع محسوب على إغلاق يومي (بلا انزلاق)، وبيانات ياهو، وتحيز البقاء؛ وهذه محاكاة لا وعد.")


if __name__ == "__main__":
    main()
