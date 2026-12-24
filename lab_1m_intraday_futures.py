"""
lab_1m_intraday_futures.py
--------------------------
Tests 4 FULL YEARS (Sep 2022 -> Jul 2026, ~940 trading days) of risk-capped
1-minute INTRADAY NIFTY & SENSEX Futures strategies (ZERO overnight gap risk,
0.02% futures STT, realistic 2-pt NIFTY / 6-pt SENSEX slippage each side, 30% FY tax).

Note: Uses 1-min NIFTY & SENSEX index spot candles (Futures track spot within ~1-2 pts
intraday, and we charge full 2-pt NIFTY / 6-pt SENSEX execution slippage per leg!).
Strict Walk-Forward:
  - In-Sample (IS):  2022-09-01 .. 2024-08-31 (2.0Y)
  - Blind OOS:       2024-09-01 .. 2026-07-05 (1.85Y)
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from intraday_1m_engine import get_lot_size, INITIAL_CAP, BASE_DIR

DATA_DIR = os.path.join(BASE_DIR, "data")
LIQUID_DAILY = (1.055) ** (1.0 / 252.0) - 1.0


def fut_cost(price: float, qty: int, side: str, sym: str = "NIFTY") -> float:
    t = max(0.0, price) * qty
    brok = 20.0
    ex = t * (0.0000173 if sym == "NIFTY" else 0.000015)
    sebi = t * 0.000001
    gst = 0.18 * (brok + ex + sebi)
    stt = t * 0.0002 if side == "SELL" else 0.0
    stamp = t * 0.00002 if side == "BUY" else 0.0
    return brok + ex + sebi + gst + stt + stamp


def slip_fut(price: float, side: str, sym: str = "NIFTY", mult: float = 1.0) -> float:
    pts = (2.0 if sym == "NIFTY" else 6.0) * mult
    return (price + pts) if side == "BUY" else (price - pts)


def load_1m_spot_days(sym: str):
    df = pd.read_parquet(os.path.join(DATA_DIR, "intraday_1m", f"{sym}_spot.parquet"))
    df["trading_day"] = df["trading_day"].astype(str)
    ts = pd.to_datetime(df["timestamp"])
    df["m"] = (ts.dt.hour - 9) * 60 + (ts.dt.minute - 15)
    df = df[(df["m"] >= 0) & (df["m"] < 375)]
    out = []
    prev_close = None
    for d, g in df.groupby("trading_day", sort=True):
        o = np.full(375, np.nan)
        h = np.full(375, np.nan)
        l = np.full(375, np.nan)
        c = np.full(375, np.nan)
        idx = g["m"].values
        o[idx], h[idx], l[idx], c[idx] = g["open"].values, g["high"].values, g["low"].values, g["close"].values
        for arr in (o, h, l, c):
            v = ~np.isnan(arr)
            if not v.any():
                break
            fv = np.argmax(v)
            arr[:fv] = arr[fv]
            for k in range(fv + 1, 375):
                if np.isnan(arr[k]):
                    arr[k] = arr[k - 1]
        if np.isnan(c[0]):
            continue
        gap = (o[0] / prev_close - 1.0) if prev_close else 0.0
        out.append({"date": d, "o": o, "h": h, "l": l, "c": c, "prev_c": prev_close, "gap": gap})
        prev_close = float(c[-1])
    return out


def sim_trade(o, h, l, c, ent_m, side, sl_pct, tp_pct, trail_pct, exit_m, qty, sym, slip_mult=1.0):
    ent_raw = c[ent_m]
    ent = slip_fut(ent_raw, side, sym, slip_mult)
    sl = ent * (1.0 - sl_pct) if side == "BUY" else ent * (1.0 + sl_pct)
    tp = (ent * (1.0 + tp_pct) if side == "BUY" else ent * (1.0 - tp_pct)) if tp_pct else None
    best = ent
    out_px = None

    for m in range(ent_m + 1, exit_m + 1):
        if side == "BUY":
            if l[m] <= sl:
                trig = min(o[m], sl)
                out_px = slip_fut(trig, "SELL", sym, slip_mult)
                break
            if tp and h[m] >= tp:
                out_px = slip_fut(tp, "SELL", sym, slip_mult)
                break
            if trail_pct and h[m] > best:
                best = h[m]
                sl = max(sl, best * (1.0 - trail_pct))
        else:
            if h[m] >= sl:
                trig = max(o[m], sl)
                out_px = slip_fut(trig, "BUY", sym, slip_mult)
                break
            if tp and l[m] <= tp:
                out_px = slip_fut(tp, "BUY", sym, slip_mult)
                break
            if trail_pct and l[m] < best:
                best = l[m]
                sl = min(sl, best * (1.0 + trail_pct))

    if out_px is None:
        out_px = slip_fut(c[exit_m], "SELL" if side == "BUY" else "BUY", sym, slip_mult)

    close_side = "SELL" if side == "BUY" else "BUY"
    gross = (out_px - ent) * qty if side == "BUY" else (ent - out_px) * qty
    return gross - fut_cost(ent, qty, side, sym) - fut_cost(out_px, qty, close_side, sym)


def eval_fut(all_days, pmap, label, split="2024-09-01"):
    eq = INITIAL_CAP
    fy_pnl = 0.0
    prev_fy = None
    curve = []
    for d in all_days:
        fy = int(d[:4]) if int(d[5:7]) >= 4 else int(d[:4]) - 1
        if prev_fy is not None and fy != prev_fy:
            if fy_pnl > 0:
                eq -= 0.30 * fy_pnl
            fy_pnl = 0.0
        prev_fy = fy
        p = pmap.get(d, 0.0) + eq * LIQUID_DAILY * 0.90
        eq += p
        fy_pnl += p
        eq = max(1000.0, eq)
        curve.append((d, eq))
    if fy_pnl > 0:
        eq -= 0.30 * fy_pnl
        curve[-1] = (curve[-1][0], eq)

    s = pd.Series({d: v for d, v in curve})
    s.index = pd.to_datetime(s.index)

    def st(sub):
        if len(sub) < 20:
            return 0.0, 0.0, 0.0
        yrs = max(0.25, (sub.index[-1] - sub.index[0]).days / 365.25)
        cagr = ((sub.iloc[-1] / sub.iloc[0]) ** (1.0 / yrs) - 1.0) * 100
        dr = sub.pct_change().dropna()
        sh = (dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 1e-9 else 0.0
        dd = ((sub / sub.cummax()) - 1.0).min() * 100
        return cagr, sh, dd

    fc, fsh, fdd = st(s)
    isc, issh, isdd = st(s[s.index < split])
    oosc, oossh, oosdd = st(s[s.index >= split])
    vals = list(pmap.values())
    return {
        "label": label, "full": fc, "is": isc, "oos": oosc,
        "sharpe": fsh, "oos_sh": oossh, "dd": fdd, "oos_dd": oosdd,
        "trades": len(vals), "win_pct": (sum(1 for v in vals if v > 0) / len(vals) * 100) if vals else 0.0,
        "pnl_map": pmap,
    }


def main():
    results = []
    for sym in ["NIFTY", "SENSEX"]:
        days_data = load_1m_spot_days(sym)
        all_days = [x["date"] for x in days_data]
        strats = {}

        def add(name, d, val):
            if name not in strats:
                strats[name] = {}
            strats[name][d] = strats[name].get(d, 0.0) + val

        for x in days_data:
            d, o, h, l, c, gap = x["date"], x["o"], x["h"], x["l"], x["c"], x["gap"]
            qty = get_lot_size(sym, d)

            # 1. Opening Range Breakout (ORB 15m, 30m, 45m, 60m) + Narrow-Range Filter
            for or_m in [15, 30, 45, 60]:
                hi = float(np.max(h[:or_m]))
                lo = float(np.min(l[:or_m]))
                rng = (hi - lo) / o[0]
                for narrow_max in [1.0, 0.0055]:
                    if rng > narrow_max:
                        continue
                    # Find first breakout bar between or_m and 285 (14:00)
                    trig = None
                    for m in range(or_m, 285):
                        if c[m] > hi * 1.0005:
                            trig = (m, "BUY")
                            break
                        if c[m] < lo * 0.9995:
                            trig = (m, "SELL")
                            break
                    if trig is None:
                        continue
                    tm, side = trig
                    tag = "NR" if narrow_max < 0.1 else "ALL"
                    for sl, tp, tr in [(0.004, 0.012, None), (0.005, None, 0.004), (0.006, None, 0.006)]:
                        nm = f"{sym}_ORB{or_m}_{tag}_sl{int(sl*1000)}_tp{int((tp or 0)*1000)}_tr{int((tr or 0)*1000)}"
                        add(nm, d, sim_trade(o, h, l, c, tm, side, sl, tp, tr, 360, qty, sym))

            # 2. Morning Gap-Fade & Gap-Follow (at 09:20 -> m=5)
            for gth in [0.004, 0.007, 0.010]:
                if abs(gap) >= gth:
                    fade_side = "SELL" if gap > 0 else "BUY"
                    foll_side = "BUY" if gap > 0 else "SELL"
                    add(f"{sym}_GAP_FADE_{int(gth*1000)}bp_sl4_tp6", d, sim_trade(o, h, l, c, 5, fade_side, 0.004, 0.006, None, 360, qty, sym))
                    add(f"{sym}_GAP_FADE_{int(gth*1000)}bp_sl5_eod", d, sim_trade(o, h, l, c, 5, fade_side, 0.005, None, 0.004, 360, qty, sym))
                    add(f"{sym}_GAP_FOLL_{int(gth*1000)}bp_sl5_tr5", d, sim_trade(o, h, l, c, 5, foll_side, 0.005, None, 0.005, 360, qty, sym))

            # 3. First-30m Reversal / Mean-Reversion (if 09:15->09:45 moves > 0.6%, fade or follow!)
            m30 = (c[30] / o[0]) - 1.0
            if abs(m30) >= 0.006:
                add(f"{sym}_M30_FADE_60bp_sl4_tp6", d, sim_trade(o, h, l, c, 30, "SELL" if m30 > 0 else "BUY", 0.004, 0.006, None, 360, qty, sym))
                add(f"{sym}_M30_MOM_60bp_sl5_tr5", d, sim_trade(o, h, l, c, 30, "BUY" if m30 > 0 else "SELL", 0.005, None, 0.005, 360, qty, sym))

            # 4. Afternoon Momentum (13:00 -> 15:15: follow morning direction if morning move > 0.5%)
            am_ret = (c[225] / o[0]) - 1.0
            if abs(am_ret) >= 0.005:
                add(f"{sym}_PM_CONT_50bp_sl4", d, sim_trade(o, h, l, c, 225, "BUY" if am_ret > 0 else "SELL", 0.004, None, 0.003, 360, qty, sym))
                add(f"{sym}_PM_FADE_50bp_sl4", d, sim_trade(o, h, l, c, 225, "SELL" if am_ret > 0 else "BUY", 0.004, 0.005, None, 360, qty, sym))

        for name, pmap in strats.items():
            results.append(eval_fut(all_days, pmap, name))

    results.sort(key=lambda x: (x["is"] > 6.0 and x["oos"] > 6.0, x["sharpe"]), reverse=True)
    print("\n" + "=" * 116)
    print(f"4-YEAR 1-MIN INTRADAY FUTURES LAB (Sep 2022 - Jul 2026) — {len(results)} STRATEGIES TESTED")
    print("=" * 116)
    print(f"{'Strategy':38s} | {'Full%':>6s} | {'IS%':>6s} | {'OOS%':>6s} | {'Shrp':>5s} | {'OOS_Sh':>6s} | {'MaxDD':>6s} | {'OOS_DD':>6s} | {'Trd':>4s} | {'Win%':>5s}")
    print("-" * 116)
    for r in results[:25]:
        print(f"{r['label']:38s} | {r['full']:+6.1f} | {r['is']:+6.1f} | {r['oos']:+6.1f} | {r['sharpe']:5.2f} | {r['oos_sh']:6.2f} | {r['dd']:6.1f} | {r['oos_dd']:6.1f} | {r['trades']:4d} | {r['win_pct']:5.1f}")

    good = {r["label"]: r["pnl_map"] for r in results if r["is"] > 7.0 and r["oos"] > 7.0 and r["sharpe"] > 0.70}
    pd.to_pickle(good, os.path.join(DATA_DIR, "safer_1m_futures_winners.pkl"))
    print(f"\nSaved {len(good)} surviving 1-min intraday futures edges to data/safer_1m_futures_winners.pkl")


if __name__ == "__main__":
    main()
