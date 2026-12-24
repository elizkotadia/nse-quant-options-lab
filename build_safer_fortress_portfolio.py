"""
build_safer_fortress_portfolio.py
---------------------------------
Unifies the newly discovered, 100% WING-HEDGED (zero naked!) real-price engines
across 276 1-minute NIFTY/SENSEX Option-Chain Parquets + 5Y official NSE F&O Bhavcopies
+ 4Y 1-minute Futures into single Rs 2,00,000 accounts (Jan 2024 - Jul 2026).

Compares previous champion (OPT-4: -27.5% DD, 1.42 Sharpe) against new FORTRESS
architectures with:
  - Positive-Skew 0-DTE Afternoon Breakout Option BUYERS (NIFTY + SENSEX PM_BUY_BO)
  - Net-Credit Put Broken-Wing Butterfly (zero upside risk, -13.8% DD)
  - Put-Wall with 60% Early Profit-Take (96% win rate!)
  - SENSEX 0-DTE 13:00 ±400 Tight-Wing Hero-Zero (-6.4% DD!)
  - SENSEX 0-DTE 09:20 Straddle + NIFTY 0-DTE 09:20 Straddle
  - 100% Wing-Hedged SynPanic (NIFTY PE + SENSEX CE)
  - Intraday SENSEX First-30m Overreaction Fade Futures (-12.2% DD, 1.40 OOS Sharpe)

Runs full 1x slippage, 2x harsh slippage, AND current 2026 (65/20) lot stress tests!
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from intraday_1m_engine import iter_1m_trading_days, INITIAL_CAP, BASE_DIR
from lab_safer_1m_breakthroughs import (
    sim_hedged_short_strangle, sim_hedged_synpanic, sim_afternoon_oi_breakout_buyer
)
from lab_safer_calendars_and_bwb import load_nifty_db
from lab_5y_futures_and_credit_bwb import run_credit_bwb_and_putwall
from lab_1m_intraday_futures import load_1m_spot_days, sim_trade, get_lot_size

DATA_DIR = os.path.join(BASE_DIR, "data")
LIQUID_DAILY = (1.055) ** (1.0 / 252.0) - 1.0


def build_component_maps(slip_mult=1.0, fixed_current=False):
    """Generates exact real-price daily PnL maps for every candidate engine at given slip & lot mode."""
    comps = {
        "NIFTY_0DTE_920": {},
        "SENSEX_0DTE_920": {},
        "SENSEX_0DTE_1300_300": {},
        "SENSEX_0DTE_1300_400": {},
        "NIFTY_PM_BUY_BO": {},
        "SENSEX_PM_BUY_BO": {},
        "NIFTY_HEDGED_SYNPANIC_PE": {},
        "SENSEX_HEDGED_SYNPANIC_CE": {},
        "SENSEX_M30_FADE_FUT": {},
        "CREDIT_BWB": {},
        "PUTWALL_TP60": {},
        "PUTWALL_HOLD": {},
    }
    all_days = set()

    # 1. 1-Min NIFTY & SENSEX Option Chains (Jan 2024 - Jul 2026)
    for sym in ["NIFTY", "SENSEX"]:
        wd_tight = 300 if sym == "NIFTY" else 800
        wd_deep = 600 if sym == "NIFTY" else 1500
        m_lot = 75_000.0 if sym == "NIFTY" else 60_000.0
        b_th = -25.0 if sym == "NIFTY" else -80.0

        for day in iter_1m_trading_days(sym, min_date="2024-01-01", max_date="2026-07-05"):
            d = day["date"]
            dte = day["dte"]
            all_days.add(d)

            if dte == 0:
                p920 = sim_hedged_short_strangle(
                    day, 5, 360, 0, wd_deep, 0.35, False, False,
                    margin_per_lot=m_lot, slip_mult=slip_mult, fixed_current=fixed_current
                )
                if p920 is not None:
                    comps[f"{sym}_0DTE_920"][d] = p920

                pbo = sim_afternoon_oi_breakout_buyer(
                    day, 210, 360, 0.35, 1.80, slip_mult=slip_mult, fixed_current=fixed_current
                )
                if pbo is not None:
                    comps[f"{sym}_PM_BUY_BO"][d] = pbo

                if sym == "SENSEX":
                    p13_300 = sim_hedged_short_strangle(
                        day, 225, 365, 300, wd_deep, 3.50, False, False,
                        margin_per_lot=m_lot, slip_mult=slip_mult, fixed_current=fixed_current
                    )
                    if p13_300 is not None:
                        comps["SENSEX_0DTE_1300_300"][d] = p13_300

                    p13_400 = sim_hedged_short_strangle(
                        day, 225, 365, 400, wd_tight, 3.00, False, False,
                        margin_per_lot=m_lot, slip_mult=slip_mult, fixed_current=fixed_current
                    )
                    if p13_400 is not None:
                        comps["SENSEX_0DTE_1300_400"][d] = p13_400

            elif dte >= 1:
                if sym == "NIFTY":
                    sp = sim_hedged_synpanic(
                        day, basis_thresh=b_th, wing_dist=wd_tight, hold_mins=45, sl_pct=0.40,
                        delay=1, side="PUT", slip_mult=slip_mult, fixed_current=fixed_current, n_lots=2
                    )
                    if sp is not None:
                        comps["NIFTY_HEDGED_SYNPANIC_PE"][d] = sp
                else:
                    sc = sim_hedged_synpanic(
                        day, basis_thresh=abs(b_th), wing_dist=wd_tight, hold_mins=45, sl_pct=0.40,
                        delay=1, side="CALL", slip_mult=slip_mult, fixed_current=fixed_current, n_lots=2
                    )
                    if sc is not None:
                        comps["SENSEX_HEDGED_SYNPANIC_CE"][d] = sc

    # 2. Intraday 1-Min SENSEX M30 Fade Futures (Jan 2024 - Jul 2026)
    for x in load_1m_spot_days("SENSEX"):
        d = x["date"]
        if d < "2024-01-01" or d > "2026-07-05":
            continue
        m30 = (x["c"][30] / x["o"][0]) - 1.0
        if abs(m30) >= 0.006:
            qty = get_lot_size("SENSEX", d, fixed_current=fixed_current)
            side = "SELL" if m30 > 0 else "BUY"
            comps["SENSEX_M30_FADE_FUT"][d] = sim_trade(
                x["o"], x["h"], x["l"], x["c"], 30, side, 0.004, 0.006, None, 360, qty, "SENSEX", slip_mult=slip_mult
            )

    # 3. 5Y Real NSE Bhavcopy Swing Overlays (restricted to Jan 2024 - Jul 2026 for exact single-account merge)
    days_bh, by_date, nf_df = load_nifty_db()
    days_sub = [d for d in days_bh if "2024-01-01" <= d <= "2026-07-05"]
    r_bwb = run_credit_bwb_and_putwall(days_sub, by_date, nf_df, mode="CREDIT_BWB", vrp_min=-99.0, vix_min=14.5, slip_mult=slip_mult)
    r_pw60 = run_credit_bwb_and_putwall(days_sub, by_date, nf_df, mode="PUTWALL_TP60", vrp_min=-99.0, vix_min=14.5, slip_mult=slip_mult)
    r_pwh = run_credit_bwb_and_putwall(days_sub, by_date, nf_df, mode="PUTWALL", vrp_min=-99.0, vix_min=14.5, slip_mult=slip_mult)
    comps["CREDIT_BWB"] = r_bwb["daily_pnl"]
    comps["PUTWALL_TP60"] = r_pw60["daily_pnl"]
    comps["PUTWALL_HOLD"] = r_pwh["daily_pnl"]

    return sorted(all_days), comps


def eval_portfolio(all_days, comps, weights, label, split="2025-01-01"):
    """
    weights: dict[comp_name -> float scale] (where 1.0 = exact margin-checked lot count;
    note: NIFTY expiry = Tue/Thu, SENSEX expiry = Thu/Fri, non-expiry = SynPanic/M30Fade,
    so intraday engines run on DIFFERENT days / times and share the same Rs 2,00,000 capital!).
    """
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
        # Idle cash in LiquidBees (85% of equity earns 5.5% collateral yield)
        p = eq * LIQUID_DAILY * 0.85
        for k, w in weights.items():
            p += w * comps[k].get(d, 0.0)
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
        yrs = max(0.25, (sub.index[-1] - sub.index[0]).days / 365.25)
        cagr = ((sub.iloc[-1] / sub.iloc[0]) ** (1.0 / yrs) - 1.0) * 100
        dr = sub.pct_change().dropna()
        sh = (dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 1e-9 else 0.0
        dd = ((sub / sub.cummax()) - 1.0).min() * 100
        return cagr, sh, dd

    fc, fsh, fdd = st(s)
    isc, issh, isdd = st(s[s.index < split])
    oosc, oossh, oosdd = st(s[s.index >= split])
    mo = s.resample("ME").last().pct_change().dropna()
    mo_avg = ((1.0 + fc / 100.0) ** (1.0 / 12.0) - 1.0) * 100
    calmar = (fc / abs(fdd)) if fdd < 0 else 0.0
    return {
        "label": label, "mo": mo_avg, "full": fc, "is": isc, "oos": oosc,
        "sharpe": fsh, "oos_sh": oossh, "dd": fdd, "oos_dd": oosdd,
        "calmar": calmar, "pos_mo": (mo > 0).mean() * 100, "worst_mo": mo.min() * 100,
        "final": s.iloc[-1],
    }


def main():
    print("Building 1x-slippage real-price component library...")
    all_days, c1x = build_component_maps(slip_mult=1.0, fixed_current=False)

    # Print pairwise correlation matrix of the core new engines!
    df_c = pd.DataFrame({k: [v.get(d, 0.0) for d in all_days] for k, v in c1x.items()})
    corr = df_c[[
        "NIFTY_0DTE_920", "SENSEX_0DTE_920", "SENSEX_0DTE_1300_400",
        "NIFTY_PM_BUY_BO", "SENSEX_PM_BUY_BO", "NIFTY_HEDGED_SYNPANIC_PE",
        "SENSEX_M30_FADE_FUT", "CREDIT_BWB", "PUTWALL_TP60"
    ]].corr()
    print("\n--- Pairwise Daily Return Correlation Matrix (Look at Negative/Zero Correlations!) ---")
    print(corr.round(3).to_string())

    portfolios = [
        ("BASELINE: Old OPT-4 (100% Hedged)", {
            "NIFTY_0DTE_920": 1.0, "SENSEX_0DTE_1300_300": 1.0,
            "NIFTY_HEDGED_SYNPANIC_PE": 1.0, "PUTWALL_HOLD": 0.5,
        }),
        ("FORTRESS-1: Ultra-Safe (0-DTE + PM Buyer + BWB)", {
            "NIFTY_0DTE_920": 1.0, "SENSEX_0DTE_1300_400": 1.0,
            "NIFTY_PM_BUY_BO": 1.0, "SENSEX_PM_BUY_BO": 1.0,
            "CREDIT_BWB": 0.67,
        }),
        ("FORTRESS-2: Balanced 7-Eng (+SynPanic +BWB)", {
            "NIFTY_0DTE_920": 1.0, "SENSEX_0DTE_1300_300": 1.0,
            "NIFTY_PM_BUY_BO": 1.0, "SENSEX_PM_BUY_BO": 1.0,
            "NIFTY_HEDGED_SYNPANIC_PE": 1.0, "SENSEX_HEDGED_SYNPANIC_CE": 1.0,
            "CREDIT_BWB": 0.67,
        }),
        ("FORTRESS-3: All-Weather (+SX920 +PW_TP60)", {
            "NIFTY_0DTE_920": 1.0, "SENSEX_0DTE_920": 0.67,
            "SENSEX_0DTE_1300_300": 1.0,
            "NIFTY_PM_BUY_BO": 1.0, "SENSEX_PM_BUY_BO": 1.0,
            "NIFTY_HEDGED_SYNPANIC_PE": 1.0, "SENSEX_HEDGED_SYNPANIC_CE": 1.0,
            "PUTWALL_TP60": 0.67,
        }),
        ("FORTRESS-4: Max-Sharpe (+M30 Fade Futures!)", {
            "NIFTY_0DTE_920": 1.0, "SENSEX_0DTE_920": 0.67,
            "SENSEX_0DTE_1300_300": 1.0,
            "NIFTY_PM_BUY_BO": 1.0, "SENSEX_PM_BUY_BO": 1.0,
            "NIFTY_HEDGED_SYNPANIC_PE": 1.0, "SENSEX_HEDGED_SYNPANIC_CE": 1.0,
            "SENSEX_M30_FADE_FUT": 1.0, "CREDIT_BWB": 0.67,
        }),
        ("FORTRESS-5: Pure Intraday (ZERO Overnight Risk!)", {
            "NIFTY_0DTE_920": 1.0, "SENSEX_0DTE_920": 0.67,
            "SENSEX_0DTE_1300_300": 1.0,
            "NIFTY_PM_BUY_BO": 1.0, "SENSEX_PM_BUY_BO": 1.0,
            "NIFTY_HEDGED_SYNPANIC_PE": 1.0, "SENSEX_HEDGED_SYNPANIC_CE": 1.0,
            "SENSEX_M30_FADE_FUT": 1.0,
        }),
    ]

    print("\n" + "=" * 130)
    print("REAL-PRICE PORTFOLIO SHOWDOWN — HISTORICAL LOTS, 1x SLIPPAGE (Jan 2024 - Jul 2026, After 30% Tax & All Costs)")
    print("=" * 130)
    print(f"{'Portfolio (100% Hedged — ZERO Naked Options)':48s} | {'Mo%':>5s} | {'Full%':>6s} | {'IS%':>6s} | {'OOS%':>6s} | {'Shrp':>5s} | {'OOS_Sh':>6s} | {'MaxDD':>6s} | {'Calmr':>5s} | {'+Mo%':>5s} | {'WrstMo':>6s} | {'Final':>9s}")
    print("-" * 130)
    for name, w in portfolios:
        r = eval_portfolio(all_days, c1x, w, name)
        print(f"{r['label']:48s} | {r['mo']:+5.2f} | {r['full']:+6.1f} | {r['is']:+6.1f} | {r['oos']:+6.1f} | {r['sharpe']:5.2f} | {r['oos_sh']:6.2f} | {r['dd']:6.1f} | {r['calmar']:5.2f} | {r['pos_mo']:5.1f} | {r['worst_mo']:+6.1f} | ₹{r['final']:8,.0f}")

    print("\nRunning 2x HARSH SLIPPAGE stress test...")
    _, c2x = build_component_maps(slip_mult=2.0, fixed_current=False)
    print("\n" + "=" * 130)
    print("2x HARSH SLIPPAGE STRESS TEST (Doubled Bid-Ask Slippage on Every Single Leg!)")
    print("=" * 130)
    for name, w in portfolios:
        r = eval_portfolio(all_days, c2x, w, name)
        print(f"{r['label']:48s} | {r['mo']:+5.2f} | {r['full']:+6.1f} | {r['is']:+6.1f} | {r['oos']:+6.1f} | {r['sharpe']:5.2f} | {r['oos_sh']:6.2f} | {r['dd']:6.1f} | {r['calmar']:5.2f} | {r['pos_mo']:5.1f} | {r['worst_mo']:+6.1f} | ₹{r['final']:8,.0f}")

    print("\nRunning CURRENT 2026 LOT SIZE (NIFTY=65, SENSEX=20) projection...")
    _, ccur = build_component_maps(slip_mult=1.0, fixed_current=True)
    print("\n" + "=" * 130)
    print("CURRENT 2026 LOT SIZE (NIFTY=65, SENSEX=20) — 1x SLIPPAGE")
    print("=" * 130)
    for name, w in portfolios:
        r = eval_portfolio(all_days, ccur, w, name)
        print(f"{r['label']:48s} | {r['mo']:+5.2f} | {r['full']:+6.1f} | {r['is']:+6.1f} | {r['oos']:+6.1f} | {r['sharpe']:5.2f} | {r['oos_sh']:6.2f} | {r['dd']:6.1f} | {r['calmar']:5.2f} | {r['pos_mo']:5.1f} | {r['worst_mo']:+6.1f} | ₹{r['final']:8,.0f}")


if __name__ == "__main__":
    main()
