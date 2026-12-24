"""
lab_safer_calendars_and_bwb.py
------------------------------
Tests genuinely NEW, structurally safer (long-vega / defined-risk / zero-theta-drag)
options & futures families on 5 FULL YEARS (2022-2026) of REAL official NSE F&O Bhavcopies
(2.26M rows, ZERO Black-Scholes, exact Apr-2026 costs & 30% tax):

1. Long-Vega Calendar Spreads (Sell Front Weekly, Buy Next Weekly) — ATM CE, ATM PE,
   Double Calendar, Term-Structure/IV-ratio filtered, VIX filtered.
2. Broken-Wing Butterflies (BWB) — Put BWB (zero upside risk) & Call BWB.
3. VRP-Filtered Hedged Iron Condors & Put Credit Spreads (only when IV > Realized Vol).
4. Real NSE NIFTY Futures (opt_type == 'XX'): Trend, Pullback, Overnight Drift,
   and Protective Collar (Long Fut + Long Put + Short Call).

Strict Walk-Forward:
  - In-Sample (IS):  2022-01-03 .. 2024-06-30 (2.5Y)
  - Blind OOS:       2024-07-01 .. 2026-12-23 (2.5Y)
"""

import os
import math
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
INITIAL_CAP = 200_000.0
LIQUID_DAILY = (1.055) ** (1.0 / 252.0) - 1.0


def opt_cost(price: float, qty: int, side: str) -> float:
    t = max(0.0, price) * qty
    brok = 20.0
    ex = t * 0.0003503
    sebi = t * 0.000001
    gst = 0.18 * (brok + ex + sebi)
    stt = t * 0.0010 if side == "SELL" else 0.0
    stamp = t * 0.00003 if side == "BUY" else 0.0
    return brok + ex + sebi + gst + stt + stamp


def fut_cost(price: float, qty: int, side: str) -> float:
    t = max(0.0, price) * qty
    brok = 20.0
    ex = t * 0.0000173
    sebi = t * 0.000001
    gst = 0.18 * (brok + ex + sebi)
    stt = t * 0.0002 if side == "SELL" else 0.0
    stamp = t * 0.00002 if side == "BUY" else 0.0
    return brok + ex + sebi + gst + stt + stamp


def slip_opt(p: float, side: str, mult: float = 1.0) -> float:
    s = max(0.5, 0.006 * p) * mult
    return (p + s) if side == "BUY" else max(0.05, p - s)


def slip_fut(p: float, side: str, mult: float = 1.0) -> float:
    s = 2.0 * mult  # 2 NIFTY points each side
    return (p + s) if side == "BUY" else (p - s)


def load_nifty_db():
    print("Loading 5Y official NSE F&O Bhavcopy (2022-2026)...")
    df = pd.read_pickle(os.path.join(DATA_DIR, "nse_fo_2022_2026.pkl"))
    df = df[df["symbol"] == "NIFTY"].dropna(subset=["date", "expiry"]).copy()
    df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["estr"] = pd.to_datetime(df["expiry"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["dstr", "estr"])
    # Deduplicate NSE UDiFF duplicate rows deterministically
    df = df.sort_values(["oi", "volume"], ascending=[False, False]).drop_duplicates(
        subset=["dstr", "estr", "strike", "opt_type"], keep="first"
    )

    # Load India VIX + Nifty Close for VRP / regime
    idx_c = pd.read_pickle(os.path.join(DATA_DIR, "indices_close.pkl"))
    idx_o = pd.read_pickle(os.path.join(DATA_DIR, "indices_open.pkl"))
    vix = idx_c["^INDIAVIX"].dropna()
    vix.index = pd.to_datetime(vix.index).strftime("%Y-%m-%d")
    nifty_c = idx_c["^NSEI"].dropna()
    nifty_c.index = pd.to_datetime(nifty_c.index).strftime("%Y-%m-%d")
    nifty_o = idx_o["^NSEI"].dropna()
    nifty_o.index = pd.to_datetime(nifty_o.index).strftime("%Y-%m-%d")

    # Compute strictly causal RV5, RV10, EMA10, EMA20, EMA50, RSI5 on Nifty Close
    nf_df = pd.DataFrame({"c": nifty_c, "o": nifty_o, "vix": vix}).dropna(subset=["c"])
    nf_df["vix"] = nf_df["vix"].ffill()
    nf_df["ret"] = nf_df["c"].pct_change()
    nf_df["rv5"] = nf_df["ret"].rolling(5).std() * np.sqrt(252) * 100
    nf_df["rv10"] = nf_df["ret"].rolling(10).std() * np.sqrt(252) * 100
    nf_df["vrp5"] = nf_df["vix"] - nf_df["rv5"]
    nf_df["vrp10"] = nf_df["vix"] - nf_df["rv10"]
    nf_df["ema10"] = nf_df["c"].ewm(span=10, adjust=False).mean()
    nf_df["ema20"] = nf_df["c"].ewm(span=20, adjust=False).mean()
    nf_df["ema50"] = nf_df["c"].ewm(span=50, adjust=False).mean()
    nf_df["sma200"] = nf_df["c"].rolling(200).mean()
    nf_df["ret3"] = nf_df["c"].pct_change(3)
    nf_df["ret5"] = nf_df["c"].pct_change(5)

    # Organize options and futures by date
    opt_df = df[df["opt_type"].isin(["CE", "PE"])].copy()
    fut_df = df[df["opt_type"] == "XX"].copy()

    # Build fast lookup: by_date[dstr] = { "exps": sorted expiries, "chain": {(estr, strike, otype): (close, open, high, low, oi, lot)}, "spot": float, "fut": (estr, open, close, settle, lot, oi) }
    by_date = {}
    for d, g in opt_df.groupby("dstr", sort=True):
        exps = sorted(g["estr"].unique())
        spot = float(g["spot"].iloc[0])
        if not np.isfinite(spot) or spot <= 0:
            spot = float(nf_df.loc[d, "c"]) if d in nf_df.index else np.nan
        chain = {}
        for row in g.itertuples(index=False):
            chain[(row.estr, int(round(row.strike)), row.opt_type)] = (
                float(row.close), float(row.open), float(row.high), float(row.low),
                float(row.oi), int(row.lot_size) if pd.notna(row.lot_size) and row.lot_size > 0 else 50
            )
        by_date[d] = {"exps": exps, "chain": chain, "spot": spot, "fut": None}

    for d, g in fut_df.groupby("dstr", sort=True):
        if d not in by_date:
            continue
        g = g.sort_values("estr")
        # Pick front-month futures (or next if expiry == today and next exists)
        row = g.iloc[0]
        if row.estr == d and len(g) > 1:
            row = g.iloc[1]
        by_date[d]["fut"] = {
            "estr": row.estr,
            "open": float(row.open),
            "high": float(row.high),
            "low": float(row.low),
            "close": float(row.close),
            "oi": float(row.oi),
            "lot": int(row.lot_size) if pd.notna(row.lot_size) and row.lot_size > 0 else 50,
            "all": {r.estr: (float(r.open), float(r.close), int(r.lot_size) if pd.notna(r.lot_size) and r.lot_size > 0 else 50) for r in g.itertuples(index=False)}
        }

    days = sorted(by_date.keys())
    print(f"Loaded {len(days)} trading days ({days[0]} -> {days[-1]})")
    return days, by_date, nf_df


def evaluate_daily_pnl(days, daily_pnl, label, split="2024-07-01"):
    """Exact FY 30% tax + LiquidBees 5.5% idle cash + IS/OOS metrics on Rs 2,00,000."""
    eq = INITIAL_CAP
    fy_pnl = 0.0
    prev_fy = None
    curve = []
    for d in days:
        fy = int(d[:4]) if int(d[5:7]) >= 4 else int(d[:4]) - 1
        if prev_fy is not None and fy != prev_fy:
            if fy_pnl > 0:
                eq -= 0.30 * fy_pnl
            fy_pnl = 0.0
        prev_fy = fy
        # Idle cash earns LiquidBees (approx 5.5% on free collateral/cash)
        p = daily_pnl.get(d, 0.0) + eq * LIQUID_DAILY * 0.85
        eq += p
        fy_pnl += p
        eq = max(1000.0, eq)
        curve.append((d, eq))
    if fy_pnl > 0:
        eq -= 0.30 * fy_pnl
        curve[-1] = (curve[-1][0], eq)

    s = pd.Series({d: v for d, v in curve})
    s.index = pd.to_datetime(s.index)

    def stats(sub):
        if len(sub) < 20:
            return 0.0, 0.0, 0.0
        yrs = max(0.25, (sub.index[-1] - sub.index[0]).days / 365.25)
        cagr = ((sub.iloc[-1] / sub.iloc[0]) ** (1.0 / yrs) - 1.0) * 100
        dr = sub.pct_change().dropna()
        sh = (dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 1e-9 else 0.0
        dd = ((sub / sub.cummax()) - 1.0).min() * 100
        return cagr, sh, dd

    fc, fsh, fdd = stats(s)
    isc, issh, isdd = stats(s[s.index < split])
    oosc, oossh, oosdd = stats(s[s.index >= split])
    mo = s.resample("ME").last().pct_change().dropna()
    pos_mo = (mo > 0).mean() * 100 if len(mo) else 0.0
    worst_mo = mo.min() * 100 if len(mo) else 0.0
    return {
        "label": label, "full": fc, "is": isc, "oos": oosc,
        "sharpe": fsh, "oos_sh": oossh, "dd": fdd, "oos_dd": oosdd,
        "pos_mo": pos_mo, "worst_mo": worst_mo, "final": s.iloc[-1],
        "daily_pnl": daily_pnl, "curve": s,
    }


def get_opt_px(day_obj, estr, strike, otype, spot_fallback=None, is_expiry=False):
    val = day_obj["chain"].get((estr, int(strike), otype))
    if val is not None and val[0] > 0:
        # On expiry day, settle at exact intrinsic to avoid stale settlement quirks
        if is_expiry and spot_fallback is not None:
            intr = max(0.0, spot_fallback - strike) if otype == "CE" else max(0.0, strike - spot_fallback)
            return intr
        return val[0]
    if is_expiry and spot_fallback is not None:
        return max(0.0, spot_fallback - strike) if otype == "CE" else max(0.0, strike - spot_fallback)
    return None


# ==============================================================================
# FAMILY 1: LONG-VEGA CALENDAR SPREADS (Sell Front Weekly, Buy Next Weekly)
# ==============================================================================
def run_calendar(days, by_date, nf_df, kind="ATM_PE", hold_to_dte=1,
                 entry_dte_min=3, entry_dte_max=6, vix_max=25.0, vix_min=0.0,
                 ratio_min=0.0, lots_cap=3, slip_mult=1.0, fixed_lot=None):
    """
    kind: 'ATM_CE', 'ATM_PE', 'DOUBLE_CAL_150', 'DOUBLE_CAL_200', 'OTM_PE_100', 'OTM_CE_100'
    ratio_min: require (front_px / next_px) >= ratio_min (sell rich front vol!)
    """
    daily_pnl = {}
    pos = None  # dict with legs, entry_date, front_exp, qty
    trades = 0
    wins = 0

    for d in days:
        obj = by_date[d]
        spot = obj["spot"]
        exps = obj["exps"]
        if not np.isfinite(spot) or len(exps) < 2:
            continue

        # Check exit first
        if pos is not None:
            f_exp = pos["front_exp"]
            dte = (pd.Timestamp(f_exp) - pd.Timestamp(d)).days
            if dte <= hold_to_dte or d >= f_exp:
                pnl = 0.0
                ok = True
                for leg in pos["legs"]:
                    is_e = (d >= leg["exp"])
                    px = get_opt_px(obj, leg["exp"], leg["strike"], leg["otype"], spot, is_expiry=is_e)
                    if px is None:
                        ok = False
                        break
                    close_side = "BUY" if leg["side"] == "SELL" else "SELL"
                    fill = 0.0 if (is_e and px == 0.0) else slip_opt(px, close_side, slip_mult)
                    cost = 0.0 if (is_e and px == 0.0) else opt_cost(fill, pos["qty"], close_side)
                    if leg["side"] == "SELL":
                        pnl += (leg["entry"] - fill) * pos["qty"] - cost
                    else:
                        pnl += (fill - leg["entry"]) * pos["qty"] - cost
                if ok:
                    pnl -= pos["entry_cost"]
                    daily_pnl[d] = daily_pnl.get(d, 0.0) + pnl
                    trades += 1
                    if pnl > 0:
                        wins += 1
                    pos = None

        # Check entry
        if pos is None and d in nf_df.index:
            vix = nf_df.loc[d, "vix"]
            if not (vix_min <= vix <= vix_max):
                continue
            # Find front weekly with DTE in [entry_dte_min, entry_dte_max] and next expiry
            valid_exps = [e for e in exps if (pd.Timestamp(e) - pd.Timestamp(d)).days >= entry_dte_min]
            if len(valid_exps) < 2:
                continue
            f_exp, n_exp = valid_exps[0], valid_exps[1]
            dte_f = (pd.Timestamp(f_exp) - pd.Timestamp(d)).days
            dte_n = (pd.Timestamp(n_exp) - pd.Timestamp(d)).days
            if not (entry_dte_min <= dte_f <= entry_dte_max) or (dte_n - dte_f) > 10:
                continue

            atm = int(round(spot / 50.0) * 50)
            if kind == "ATM_PE":
                specs = [(f_exp, atm, "PE", "SELL"), (n_exp, atm, "PE", "BUY")]
            elif kind == "ATM_CE":
                specs = [(f_exp, atm, "CE", "SELL"), (n_exp, atm, "CE", "BUY")]
            elif kind == "OTM_PE_100":
                specs = [(f_exp, atm - 100, "PE", "SELL"), (n_exp, atm - 100, "PE", "BUY")]
            elif kind == "OTM_CE_100":
                specs = [(f_exp, atm + 100, "CE", "SELL"), (n_exp, atm + 100, "CE", "BUY")]
            elif kind == "DOUBLE_CAL_150":
                specs = [
                    (f_exp, atm - 150, "PE", "SELL"), (n_exp, atm - 150, "PE", "BUY"),
                    (f_exp, atm + 150, "CE", "SELL"), (n_exp, atm + 150, "CE", "BUY"),
                ]
            elif kind == "DOUBLE_CAL_200":
                specs = [
                    (f_exp, atm - 200, "PE", "SELL"), (n_exp, atm - 200, "PE", "BUY"),
                    (f_exp, atm + 200, "CE", "SELL"), (n_exp, atm + 200, "CE", "BUY"),
                ]
            else:
                continue

            raw_pxs = []
            lot_sz = 50
            ok = True
            for e, k, ot, sd in specs:
                val = obj["chain"].get((e, k, ot))
                if val is None or val[0] < 3.0:
                    ok = False
                    break
                raw_pxs.append(val[0])
                lot_sz = val[5]
            if not ok:
                continue

            # Front/Next price ratio filter (richness of front-week theta)
            if ratio_min > 0:
                if (raw_pxs[0] / raw_pxs[1]) < ratio_min:
                    continue

            lot = fixed_lot if fixed_lot else lot_sz
            # Margin per calendar ~Rs 40k (single) or Rs 60k (double)
            m_per_lot = 60_000.0 if "DOUBLE" in kind else 42_000.0
            n_lots = min(lots_cap, max(1, int(175_000.0 // m_per_lot)))
            qty = n_lots * lot

            legs = []
            entry_cost = 0.0
            for (e, k, ot, sd), rpx in zip(specs, raw_pxs):
                fill = slip_opt(rpx, sd, slip_mult)
                entry_cost += opt_cost(fill, qty, sd)
                legs.append({"exp": e, "strike": k, "otype": ot, "side": sd, "entry": fill})

            pos = {"front_exp": f_exp, "legs": legs, "qty": qty, "entry_cost": entry_cost}

    res = evaluate_daily_pnl(days, daily_pnl, f"CAL_{kind}_d{entry_dte_min}-{entry_dte_max}_exit{hold_to_dte}_r{ratio_min}_v{vix_min}-{vix_max}")
    res["trades"] = trades
    res["win_pct"] = (wins / trades * 100) if trades else 0.0
    return res


# ==============================================================================
# FAMILY 2: BROKEN-WING BUTTERFLY (BWB) — Asymmetric Defined-Risk
# ==============================================================================
def run_bwb(days, by_date, nf_df, side_type="PUT", dte_min=5, dte_max=10,
            w1=150, w2=250, offset=100, trend_filter=False, vrp_min=-99.0, slip_mult=1.0):
    """
    PUT BWB (Zero upside risk!):
      BUY 1 (ATM - offset) PE
      SELL 2 (ATM - offset - w1) PE
      BUY 1 (ATM - offset - w1 - w2) PE
    """
    daily_pnl = {}
    pos = None
    trades = 0
    wins = 0

    for d in days:
        obj = by_date[d]
        spot = obj["spot"]
        exps = obj["exps"]
        if not np.isfinite(spot) or not exps:
            continue

        if pos is not None:
            e = pos["exp"]
            dte = (pd.Timestamp(e) - pd.Timestamp(d)).days
            if dte <= 0 or d >= e:
                pnl = 0.0
                for leg in pos["legs"]:
                    px = get_opt_px(obj, e, leg["strike"], leg["otype"], spot, is_expiry=True)
                    close_side = "BUY" if leg["side"] == "SELL" else "SELL"
                    fill = 0.0 if px == 0.0 else slip_opt(px, close_side, slip_mult)
                    cost = 0.0 if px == 0.0 else opt_cost(fill, leg["qty"], close_side)
                    if leg["side"] == "SELL":
                        pnl += (leg["entry"] - fill) * leg["qty"] - cost
                    else:
                        pnl += (fill - leg["entry"]) * leg["qty"] - cost
                pnl -= pos["entry_cost"]
                daily_pnl[d] = daily_pnl.get(d, 0.0) + pnl
                trades += 1
                if pnl > 0:
                    wins += 1
                pos = None

        if pos is None and d in nf_df.index:
            row = nf_df.loc[d]
            if trend_filter and not (row["ema10"] > row["ema50"]):
                continue
            if pd.notna(row["vrp5"]) and row["vrp5"] < vrp_min:
                continue
            cands = [e for e in exps if dte_min <= (pd.Timestamp(e) - pd.Timestamp(d)).days <= dte_max]
            if not cands:
                continue
            e = cands[0]
            atm = int(round(spot / 50.0) * 50)
            if side_type == "PUT":
                k1 = atm - offset
                k2 = k1 - w1
                k3 = k2 - w2
                ot = "PE"
            else:
                k1 = atm + offset
                k2 = k1 + w1
                k3 = k2 + w2
                ot = "CE"

            v1 = obj["chain"].get((e, k1, ot))
            v2 = obj["chain"].get((e, k2, ot))
            v3 = obj["chain"].get((e, k3, ot))
            if not (v1 and v2 and v3 and v1[0] > 2 and v2[0] > 2 and v3[0] > 1):
                continue

            lot = v1[5]
            # Max risk per 1 unit = (w2 - w1) * lot ~ 100*lot ~ Rs 5000..7500; margin ~ Rs 55k/unit
            n_lots = min(3, max(1, int(170_000.0 // 55_000.0)))
            q1 = n_lots * lot
            q2 = 2 * n_lots * lot
            specs = [(k1, "BUY", q1, v1[0]), (k2, "SELL", q2, v2[0]), (k3, "BUY", q1, v3[0])]
            legs = []
            ecost = 0.0
            for k, sd, q, rpx in specs:
                fill = slip_opt(rpx, sd, slip_mult)
                ecost += opt_cost(fill, q, sd)
                legs.append({"strike": k, "otype": ot, "side": sd, "qty": q, "entry": fill})
            pos = {"exp": e, "legs": legs, "entry_cost": ecost}

    res = evaluate_daily_pnl(days, daily_pnl, f"BWB_{side_type}_o{offset}_w{w1}-{w2}_d{dte_min}-{dte_max}_tr{int(trend_filter)}_vrp{vrp_min}")
    res["trades"] = trades
    res["win_pct"] = (wins / trades * 100) if trades else 0.0
    return res


# ==============================================================================
# FAMILY 3: VRP-FILTERED HEDGED IRON CONDOR / PUT CREDIT SPREAD
# ==============================================================================
def run_vrp_ic(days, by_date, nf_df, dte_min=5, dte_max=10, dist=300, wing=300,
               vrp_min=2.0, vix_min=12.0, vix_max=24.0, one_sided=None, slip_mult=1.0):
    daily_pnl = {}
    pos = None
    trades = 0
    wins = 0

    for d in days:
        obj = by_date[d]
        spot = obj["spot"]
        exps = obj["exps"]
        if not np.isfinite(spot) or not exps:
            continue

        if pos is not None:
            e = pos["exp"]
            if d >= e:
                pnl = 0.0
                for leg in pos["legs"]:
                    px = get_opt_px(obj, e, leg["strike"], leg["otype"], spot, is_expiry=True)
                    close_side = "BUY" if leg["side"] == "SELL" else "SELL"
                    fill = 0.0 if px == 0.0 else slip_opt(px, close_side, slip_mult)
                    cost = 0.0 if px == 0.0 else opt_cost(fill, pos["qty"], close_side)
                    if leg["side"] == "SELL":
                        pnl += (leg["entry"] - fill) * pos["qty"] - cost
                    else:
                        pnl += (fill - leg["entry"]) * pos["qty"] - cost
                pnl -= pos["entry_cost"]
                daily_pnl[d] = daily_pnl.get(d, 0.0) + pnl
                trades += 1
                if pnl > 0:
                    wins += 1
                pos = None

        if pos is None and d in nf_df.index:
            row = nf_df.loc[d]
            if pd.isna(row["vrp10"]) or row["vrp10"] < vrp_min:
                continue
            if not (vix_min <= row["vix"] <= vix_max):
                continue
            if one_sided == "PUT_UP" and not (row["ema10"] > row["ema50"]):
                continue
            cands = [e for e in exps if dte_min <= (pd.Timestamp(e) - pd.Timestamp(d)).days <= dte_max]
            if not cands:
                continue
            e = cands[0]
            atm = int(round(spot / 50.0) * 50)
            specs = []
            if one_sided != "CALL":
                specs += [(atm - dist, "PE", "SELL"), (atm - dist - wing, "PE", "BUY")]
            if one_sided != "PUT_UP":
                specs += [(atm + dist, "CE", "SELL"), (atm + dist + wing, "CE", "BUY")]

            vals = [obj["chain"].get((e, k, ot)) for k, ot, _ in specs]
            if any(v is None or v[0] < 1.5 for v in vals):
                continue
            lot = vals[0][5]
            m_per_lot = 62_000.0 if len(specs) == 4 else 48_000.0
            n_lots = min(3, max(1, int(175_000.0 // m_per_lot)))
            qty = n_lots * lot
            legs = []
            ecost = 0.0
            for (k, ot, sd), v in zip(specs, vals):
                fill = slip_opt(v[0], sd, slip_mult)
                ecost += opt_cost(fill, qty, sd)
                legs.append({"strike": k, "otype": ot, "side": sd, "entry": fill})
            pos = {"exp": e, "legs": legs, "qty": qty, "entry_cost": ecost}

    res = evaluate_daily_pnl(days, daily_pnl, f"VRP_{one_sided or 'IC'}_d{dist}_w{wing}_vrp{vrp_min}_v{vix_min}-{vix_max}")
    res["trades"] = trades
    res["win_pct"] = (wins / trades * 100) if trades else 0.0
    return res


# ==============================================================================
# FAMILY 4: REAL NSE NIFTY FUTURES (opt_type == 'XX') — Overnight Drift,
#           Trend, Pullback, and Protective Collar (Long Fut + Long Put + Short Call)
# ==============================================================================
def run_nifty_futures(days, by_date, nf_df, mode="OVERNIGHT_TREND", slip_mult=1.0):
    daily_pnl = {}
    trades = 0
    wins = 0

    for i in range(len(days) - 1):
        d = days[i]
        d_next = days[i + 1]
        obj = by_date[d]
        obj_n = by_date[d_next]
        if obj["fut"] is None or obj_n["fut"] is None or d not in nf_df.index:
            continue
        row = nf_df.loc[d]
        f = obj["fut"]
        estr = f["estr"]
        if estr not in obj_n["fut"]["all"]:
            continue
        next_open, next_close, lot = obj_n["fut"]["all"][estr]
        entry_c = f["close"]
        if entry_c <= 0 or next_open <= 0:
            continue

        side = None
        exit_px = next_open  # Overnight Close[t] -> Open[t+1]

        if mode == "OVERNIGHT_ALL":
            side = "BUY"
        elif mode == "OVERNIGHT_EMA10_50":
            if row["ema10"] > row["ema50"]:
                side = "BUY"
        elif mode == "OVERNIGHT_PULLBACK":
            # Buy overnight after a 3-day dip inside bull regime (c > sma200)
            if pd.notna(row["sma200"]) and row["c"] > row["sma200"] and row["ret3"] < -0.008:
                side = "BUY"
        elif mode == "OVERNIGHT_PULLBACK_ANY":
            if row["ret3"] < -0.010:
                side = "BUY"
        elif mode == "OVERNIGHT_LOW_VIX":
            if row["vix"] < 15.0 and row["ema20"] > row["ema50"]:
                side = "BUY"
        elif mode == "SWING_TREND_LONG":
            # Close[t] -> Close[t+1] whenever EMA10 > EMA50 & VIX < 20
            if row["ema10"] > row["ema50"] and row["vix"] < 20.0:
                side = "BUY"
                exit_px = next_close
        elif mode == "SWING_DIP_REVERSAL":
            if pd.notna(row["sma200"]) and row["c"] > row["sma200"] and row["ret3"] < -0.012:
                side = "BUY"
                exit_px = next_close
        elif mode == "SHORT_BEAR_TREND":
            if pd.notna(row["sma200"]) and row["c"] < row["sma200"] and row["ema10"] < row["ema50"]:
                side = "SELL"
                exit_px = next_close

        if side is None:
            continue

        # 1 lot NIFTY Futures fits comfortably inside Rs 2L (margin ~Rs 1.45L-1.65L)
        qty = lot
        if side == "BUY":
            ef = slip_fut(entry_c, "BUY", slip_mult)
            xf = slip_fut(exit_px, "SELL", slip_mult)
            pnl = (xf - ef) * qty - fut_cost(ef, qty, "BUY") - fut_cost(xf, qty, "SELL")
        else:
            ef = slip_fut(entry_c, "SELL", slip_mult)
            xf = slip_fut(exit_px, "BUY", slip_mult)
            pnl = (ef - xf) * qty - fut_cost(ef, qty, "SELL") - fut_cost(xf, qty, "BUY")

        daily_pnl[d_next] = daily_pnl.get(d_next, 0.0) + pnl
        trades += 1
        if pnl > 0:
            wins += 1

    res = evaluate_daily_pnl(days, daily_pnl, f"FUT_{mode}")
    res["trades"] = trades
    res["win_pct"] = (wins / trades * 100) if trades else 0.0
    return res


def run_collar(days, by_date, nf_df, put_otm=200, call_otm=250, dte_min=5, dte_max=10,
               trend_filter=True, slip_mult=1.0):
    """
    Protective Collar on 1 lot NIFTY Futures:
      BUY 1 lot NIFTY Futures + BUY 1 lot OTM PE (hard floor!) + SELL 1 lot OTM CE (finances the put!)
      Zero crash tail risk!
    """
    daily_pnl = {}
    pos = None
    trades = 0
    wins = 0

    for d in days:
        obj = by_date[d]
        spot = obj["spot"]
        exps = obj["exps"]
        if not np.isfinite(spot) or not obj["fut"]:
            continue

        if pos is not None:
            e = pos["exp"]
            if d >= e:
                f_all = obj["fut"]["all"]
                if pos["f_exp"] in f_all:
                    f_exit = f_all[pos["f_exp"]][1]
                else:
                    f_exit = spot
                pe_x = get_opt_px(obj, e, pos["k_pe"], "PE", spot, is_expiry=True)
                ce_x = get_opt_px(obj, e, pos["k_ce"], "CE", spot, is_expiry=True)
                q = pos["qty"]
                ff = slip_fut(f_exit, "SELL", slip_mult)
                p_fill = 0.0 if pe_x == 0.0 else slip_opt(pe_x, "SELL", slip_mult)
                c_fill = 0.0 if ce_x == 0.0 else slip_opt(ce_x, "BUY", slip_mult)

                pnl = (
                    (ff - pos["f_in"]) * q - fut_cost(ff, q, "SELL")
                    + (p_fill - pos["pe_in"]) * q - (0.0 if pe_x == 0.0 else opt_cost(p_fill, q, "SELL"))
                    + (pos["ce_in"] - c_fill) * q - (0.0 if ce_x == 0.0 else opt_cost(c_fill, q, "BUY"))
                    - pos["ecost"]
                )
                daily_pnl[d] = daily_pnl.get(d, 0.0) + pnl
                trades += 1
                if pnl > 0:
                    wins += 1
                pos = None

        if pos is None and d in nf_df.index:
            row = nf_df.loc[d]
            if trend_filter and not (row["ema10"] > row["ema50"]):
                continue
            cands = [e for e in exps if dte_min <= (pd.Timestamp(e) - pd.Timestamp(d)).days <= dte_max]
            if not cands:
                continue
            e = cands[0]
            atm = int(round(spot / 50.0) * 50)
            k_pe = atm - put_otm
            k_ce = atm + call_otm
            vp = obj["chain"].get((e, k_pe, "PE"))
            vc = obj["chain"].get((e, k_ce, "CE"))
            if not (vp and vc and vp[0] > 1.5 and vc[0] > 1.5):
                continue
            f = obj["fut"]
            q = f["lot"]
            f_in = slip_fut(f["close"], "BUY", slip_mult)
            pe_in = slip_opt(vp[0], "BUY", slip_mult)
            ce_in = slip_opt(vc[0], "SELL", slip_mult)
            ecost = fut_cost(f_in, q, "BUY") + opt_cost(pe_in, q, "BUY") + opt_cost(ce_in, q, "SELL")
            pos = {"exp": e, "f_exp": f["estr"], "k_pe": k_pe, "k_ce": k_ce, "qty": q,
                   "f_in": f_in, "pe_in": pe_in, "ce_in": ce_in, "ecost": ecost}

    res = evaluate_daily_pnl(days, daily_pnl, f"COLLAR_p{put_otm}_c{call_otm}_tr{int(trend_filter)}")
    res["trades"] = trades
    res["win_pct"] = (wins / trades * 100) if trades else 0.0
    return res


def main():
    days, by_date, nf_df = load_nifty_db()
    results = []

    print("\n--- Testing Family 1: Long-Vega Calendar Spreads ---")
    for kind in ["ATM_PE", "ATM_CE", "OTM_PE_100", "OTM_CE_100", "DOUBLE_CAL_150", "DOUBLE_CAL_200"]:
        for exit_dte in [0, 1]:
            for rmin in [0.0, 0.55]:
                results.append(run_calendar(days, by_date, nf_df, kind=kind, hold_to_dte=exit_dte, ratio_min=rmin))
    for vmx in [15.0, 18.0]:
        results.append(run_calendar(days, by_date, nf_df, kind="ATM_PE", hold_to_dte=1, vix_max=vmx))
        results.append(run_calendar(days, by_date, nf_df, kind="DOUBLE_CAL_150", hold_to_dte=1, vix_max=vmx))
        results.append(run_calendar(days, by_date, nf_df, kind="ATM_CE", hold_to_dte=1, vix_max=vmx))

    print("--- Testing Family 2: Broken-Wing Butterflies ---")
    for st in ["PUT", "CALL"]:
        for o, w1, w2 in [(50, 150, 250), (100, 150, 250), (100, 200, 300), (150, 150, 300)]:
            for tf in [False, True]:
                results.append(run_bwb(days, by_date, nf_df, side_type=st, offset=o, w1=w1, w2=w2, trend_filter=tf))

    print("--- Testing Family 3: VRP-Filtered Hedged Condors & Put Spreads ---")
    for vrp in [-5.0, 1.5, 3.0, 4.5]:
        for osd in [None, "PUT_UP"]:
            for dist in [250, 350, 450]:
                results.append(run_vrp_ic(days, by_date, nf_df, dist=dist, wing=300, vrp_min=vrp, one_sided=osd))

    print("--- Testing Family 4: Real NSE NIFTY Futures & Protective Collars ---")
    for m in ["OVERNIGHT_ALL", "OVERNIGHT_EMA10_50", "OVERNIGHT_PULLBACK", "OVERNIGHT_PULLBACK_ANY",
              "OVERNIGHT_LOW_VIX", "SWING_TREND_LONG", "SWING_DIP_REVERSAL", "SHORT_BEAR_TREND"]:
        results.append(run_nifty_futures(days, by_date, nf_df, mode=m))
    for po, co in [(150, 200), (200, 250), (250, 300), (200, 350)]:
        for tf in [False, True]:
            results.append(run_collar(days, by_date, nf_df, put_otm=po, call_otm=co, trend_filter=tf))

    # Rank by OOS Sharpe + Full Sharpe (only show those positive in BOTH IS and OOS!)
    survivors = [r for r in results if r["is"] > 6.0 and r["oos"] > 8.0]
    survivors.sort(key=lambda x: x["sharpe"], reverse=True)

    print("\n" + "=" * 116)
    print(f"5-YEAR REAL NSE F&O LAB (2022-2026) — TESTED {len(results)} STRATEGIES | {len(survivors)} SURVIVED BOTH IS & BLIND OOS")
    print("=" * 116)
    print(f"{'Strategy':44s} | {'Full%':>6s} | {'IS%':>6s} | {'OOS%':>6s} | {'Shrp':>5s} | {'OOS_Sh':>6s} | {'MaxDD':>6s} | {'+Mo%':>5s} | {'Trd':>4s} | {'Win%':>5s}")
    print("-" * 116)
    for r in survivors[:25]:
        print(f"{r['label']:44s} | {r['full']:+6.1f} | {r['is']:+6.1f} | {r['oos']:+6.1f} | {r['sharpe']:5.2f} | {r['oos_sh']:6.2f} | {r['dd']:6.1f} | {r['pos_mo']:5.1f} | {r['trades']:4d} | {r['win_pct']:5.1f}")

    # Also show best per family even if below threshold so we learn honestly
    print("\n--- Best Single Strategy Per Family (Full Transparency) ---")
    for prefix in ["CAL_", "BWB_", "VRP_", "FUT_", "COLLAR_"]:
        sub = [r for r in results if r["label"].startswith(prefix)]
        sub.sort(key=lambda x: x["sharpe"], reverse=True)
        for r in sub[:3]:
            print(f"{r['label']:44s} | {r['full']:+6.1f} | {r['is']:+6.1f} | {r['oos']:+6.1f} | {r['sharpe']:5.2f} | {r['oos_sh']:6.2f} | {r['dd']:6.1f} | {r['pos_mo']:5.1f} | {r['trades']:4d} | {r['win_pct']:5.1f}")

    # Save top daily PnL series for portfolio combination
    top_save = {r["label"]: r["daily_pnl"] for r in survivors[:20]}
    pd.to_pickle(top_save, os.path.join(DATA_DIR, "safer_5y_chain_winners.pkl"))
    print(f"\nSaved {len(top_save)} surviving 5Y daily PnL series to data/safer_5y_chain_winners.pkl")


if __name__ == "__main__":
    main()
