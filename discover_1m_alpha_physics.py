"""
discover_1m_alpha_physics.py
----------------------------
First-Principles Quantitative Microstructure Discovery across 712 NIFTY + 579 SENSEX
1-minute option-chain trading days (2023-2026).

Instead of guessing textbook retail rules, we directly MEASURE the physics of real
1-minute NSE/BSE option prices (BOTH Gross before costs AND Net after exact costs & slip):

  1. EXACT ANATOMY OF 9:20 STRADDLE BY SL LEVEL (20%, 35%, 50%, 75%, 100%, NO-SL) & BY DTE (0, 1, 2, 3+)
     - Fixed 1-lot per day (no premature 0-lot cutoff!) so we see true Expectancy, Win%, AvgWin, AvgLoss, Sharpe!
  2. EXACT TIME-OF-DAY THETA CURVE (09:15-10:15, 10:15-11:30, 11:30-13:00, 13:00-14:15, 14:15-15:20)
     - Where in the trading day do ATM Straddles & OTM Strangles ACTUALLY decay vs lose money?!
  3. RETAIL ALGOTEST STOP-HUNT ANOMALY ("Anti-9:20"):
     - When an ATM leg hits +30% / +40% above 9:20 AM price (sweeping 100,000 retail AlgoTest SLs!),
       does it CONTINUE (long momentum) or MEAN-REVERT (fade the retail stop-hunt)?!
  4. SYNTHETIC SPOT LEAD-LAG (`Syn = K + CE - PE` vs `Index Spot`):
     - When F&O Synthetic Spot diverges sharply from Cash Index Spot, does it predict the next 15m/30m move?
  5. OVERNIGHT GAP-DAY OPTION PHYSICS:
     - When NIFTY/SENSEX gaps UP > +0.5% or DOWN < -0.5% at 09:15, what happens to ATM CE, ATM PE, and Straddle?
  6. 0-DTE LATE-DAY DECAY (13:00->15:20 & 13:30->15:20):
     - Selling ATM Straddle / 1-OTM / 2-OTM Strangle ONLY in the final 2 hours of Expiry Day!
"""

import os
import math
import time
import numpy as np
import pandas as pd

from intraday_1m_engine import (
    iter_1m_trading_days, get_lot_size, fno_cost_1m, slip_1m, nearest_atm,
)


def leg_pnl_1lot(arr, m0, m1, side, sl_pct, sym, lot_sz, slip_mult=1.0, gross=False):
    o, h, l, c = arr[0], arr[1], arr[2], arr[3]
    if np.isnan(c[m0]) or np.isnan(c[m1]) or c[m0] < 1.5:
        return None
    e_raw = c[m0]
    e_px = e_raw if gross else slip_1m(e_raw, side, sym, slip_mult)
    cost = 0.0 if gross else fno_cost_1m(e_px, lot_sz, side, sym)

    x_raw = c[m1]
    if sl_pct is not None:
        if side == "SELL":
            sl_px = e_raw * (1.0 + sl_pct)
            for m in range(m0 + 1, m1 + 1):
                if h[m] >= sl_px:
                    x_raw = max(o[m], sl_px) * (1.0 if gross else (1.0 + 0.015 * slip_mult))
                    x_raw = min(x_raw, h[m] * (1.0 if gross else 1.01))
                    break
        else:
            sl_px = e_raw * (1.0 - sl_pct)
            for m in range(m0 + 1, m1 + 1):
                if l[m] <= sl_px:
                    x_raw = max(0.05, min(o[m], sl_px) * (1.0 if gross else (1.0 - 0.015 * slip_mult)))
                    break

    close_side = "BUY" if side == "SELL" else "SELL"
    x_px = x_raw if gross else slip_1m(x_raw, close_side, sym, slip_mult)
    if not gross:
        cost += fno_cost_1m(x_px, lot_sz, close_side, sym)
    return ((e_px - x_px) * lot_sz - cost) if side == "SELL" else ((x_px - e_px) * lot_sz - cost)


def summarize_vec(label, arr_gross, arr_net, dates_list):
    if len(arr_net) < 20:
        return
    g = np.array(arr_gross, dtype=float)
    n = np.array(arr_net, dtype=float)
    ds = np.array(dates_list)
    is_m = ds < "2025-01-01"
    oos_m = ds >= "2025-01-01"

    def sh(x):
        return (x.mean() / x.std() * math.sqrt(len(x) / 3.0)) if len(x) > 5 and x.std() > 1e-9 else 0.0

    tstat_n = (n.mean() / (n.std() / math.sqrt(len(n)))) if n.std() > 1e-9 else 0.0
    is_mean = n[is_m].mean() if is_m.any() else 0.0
    oos_mean = n[oos_m].mean() if oos_m.any() else 0.0
    win = (n > 0).mean() * 100.0
    print(
        f"{label:<44} | N={len(n):>3} | Gross:{g.mean():>+7.0f} | Net:{n.mean():>+7.0f} | "
        f"IS:{is_mean:>+6.0f} | OOS:{oos_mean:>+6.0f} | Win:{win:>4.0f}% | t={tstat_n:>+5.2f} | Sum:₹{n.sum():>+9,.0f}"
    )


def scan_symbol(symbol: str, min_date: str):
    t0 = time.time()
    print(f"\n{'='*125}")
    print(f"FIRST-PRINCIPLES 1-MINUTE PHYSICS SCAN: {symbol} (Fixed 1-Lot Per Trade | Gross vs Net After Costs & Slip)")
    print(f"{'='*125}")

    # Buckets: label -> (gross_list, net_list, date_list)
    B = {}
    def add(label, g_val, n_val, dstr):
        if g_val is None or n_val is None: return
        B.setdefault(label, ([], [], []))
        B[label][0].append(g_val)
        B[label][1].append(n_val)
        B[label][2].append(dstr)

    prev_close = None
    for day in iter_1m_trading_days(symbol, min_date=min_date, max_date="2026-07-05"):
        dstr = day["date"]
        dte = day["dte"]
        step = day["step"]
        opt = day["opt"]
        sc = day["spot_c"]
        so = day["spot_o"]
        lot = get_lot_size(symbol, dstr, fixed_current=True)  # Normalized current lot (65 NIFTY / 20 SENSEX) for clean Rupee comparison!

        gap_pct = ((so[0] / prev_close) - 1.0) * 100.0 if (prev_close is not None and prev_close > 0) else 0.0
        prev_close = sc[370] if not np.isnan(sc[370]) else sc[-1]

        atm5 = nearest_atm(sc[5], step)
        ace = opt.get((atm5, "CE"))
        ape = opt.get((atm5, "PE"))

        # 1. Anatomy of 9:20 -> 15:15 ATM Straddle across SL levels AND DTE!
        if ace is not None and ape is not None:
            for sl_lbl, sl_v in [("25%SL", 0.25), ("40%SL", 0.40), ("60%SL", 0.60), ("80%SL", 0.80), ("100%SL", 1.00), ("NoSL", None)]:
                gc = leg_pnl_1lot(ace, 5, 360, "SELL", sl_v, symbol, lot, 1.0, gross=True)
                gp = leg_pnl_1lot(ape, 5, 360, "SELL", sl_v, symbol, lot, 1.0, gross=True)
                nc = leg_pnl_1lot(ace, 5, 360, "SELL", sl_v, symbol, lot, 1.0, gross=False)
                np_ = leg_pnl_1lot(ape, 5, 360, "SELL", sl_v, symbol, lot, 1.0, gross=False)
                if None not in (gc, gp, nc, np_):
                    add(f"1_Strad_920_AllDays_{sl_lbl}", gc + gp, nc + np_, dstr)
                    if dte == 0:
                        add(f"1_Strad_920_0DTE_{sl_lbl}", gc + gp, nc + np_, dstr)
                    elif dte == 1:
                        add(f"1_Strad_920_1DTE_{sl_lbl}", gc + gp, nc + np_, dstr)
                    elif dte >= 2:
                        add(f"1_Strad_920_2+DTE_{sl_lbl}", gc + gp, nc + np_, dstr)

        # 2. Time-of-Day ATM Straddle Decay Curve (No-SL & 50%SL)
        windows = [
            ("09:16-10:15", 1, 60),
            ("10:15-11:30", 60, 135),
            ("11:30-13:00", 135, 225),
            ("13:00-14:15", 225, 300),
            ("14:15-15:20", 300, 365),
            ("13:00-15:20", 225, 365),
            ("13:30-15:20", 255, 365),
            ("10:30-15:15", 75, 360),
        ]
        for wlbl, m0, m1 in windows:
            ak = nearest_atm(sc[m0], step)
            ac, ap = opt.get((ak, "CE")), opt.get((ak, "PE"))
            if ac is not None and ap is not None:
                gc = leg_pnl_1lot(ac, m0, m1, "SELL", None, symbol, lot, 1.0, gross=True)
                gp = leg_pnl_1lot(ap, m0, m1, "SELL", None, symbol, lot, 1.0, gross=True)
                nc = leg_pnl_1lot(ac, m0, m1, "SELL", None, symbol, lot, 1.0, gross=False)
                np_ = leg_pnl_1lot(ap, m0, m1, "SELL", None, symbol, lot, 1.0, gross=False)
                if None not in (gc, gp, nc, np_):
                    add(f"2_TOD_All_{wlbl}_NoSL", gc + gp, nc + np_, dstr)
                    if dte == 0:
                        add(f"2_TOD_0DTE_{wlbl}_NoSL", gc + gp, nc + np_, dstr)

        # 2b. 0-DTE Late-Day OTM Strangle Decay (13:00->15:20, 1-step & 2-step OTM!)
        if dte == 0:
            ak = nearest_atm(sc[225], step)
            for off_steps in (1, 2, 3):
                ac = opt.get((ak + off_steps * step, "CE"))
                ap = opt.get((ak - off_steps * step, "PE"))
                if ac is not None and ap is not None:
                    gc = leg_pnl_1lot(ac, 225, 365, "SELL", None, symbol, lot, 1.0, gross=True)
                    gp = leg_pnl_1lot(ap, 225, 365, "SELL", None, symbol, lot, 1.0, gross=True)
                    nc = leg_pnl_1lot(ac, 225, 365, "SELL", None, symbol, lot, 1.0, gross=False)
                    np_ = leg_pnl_1lot(ap, 225, 365, "SELL", None, symbol, lot, 1.0, gross=False)
                    if None not in (gc, gp, nc, np_):
                        add(f"2b_0DTE_1300_OTM{off_steps}st_NoSL", gc + gp, nc + np_, dstr)

        # 3. Retail AlgoTest Stop-Hunt Sweep Test ("Anti-9:20"!):
        #    When 9:20 ATM CE or PE spikes +35% above its 9:20 price (stopping out retail AlgoTest!),
        #    test BOTH: (A) SHORTING that leg right after the stop sweep (fade!) AND (B) BUYING it (momentum)!
        if ace is not None and ape is not None and not np.isnan(ace[3][5]) and not np.isnan(ape[3][5]):
            for ot_lbl, arr_leg in [("CE", ace), ("PE", ape)]:
                p0 = arr_leg[3][5]
                if p0 < 5.0: continue
                trig_px = p0 * 1.35
                for m in range(6, 300):
                    if arr_leg[3][m] >= trig_px:
                        # Fade (SELL after retail SL sweep) to 15:15 with 50% SL
                        gf = leg_pnl_1lot(arr_leg, m, 360, "SELL", 0.50, symbol, lot, 1.0, gross=True)
                        nf = leg_pnl_1lot(arr_leg, m, 360, "SELL", 0.50, symbol, lot, 1.0, gross=False)
                        add("3_Anti920_FADE_ShortAfter35%Sweep", gf, nf, dstr)
                        # Follow (BUY after retail SL sweep) to 15:15 with 30% SL
                        gb = leg_pnl_1lot(arr_leg, m, 360, "BUY", 0.30, symbol, lot, 1.0, gross=True)
                        nb = leg_pnl_1lot(arr_leg, m, 360, "BUY", 0.30, symbol, lot, 1.0, gross=False)
                        add("3_Anti920_FOLLOW_BuyAfter35%Sweep", gb, nb, dstr)
                        break

        # 4. Synthetic Spot Lead-Lag (`K + CE - PE` minus `Index Spot` at 09:20-14:00):
        #    Check if strong positive/negative basis shock predicts next 30m ATM Call/Put!
        if ace is not None and ape is not None:
            syn = atm5 + ace[3] - ape[3]
            basis = syn - sc
            # Baseline basis from 09:15-09:30
            b0 = np.nanmedian(basis[0:15])
            if not np.isnan(b0):
                thresh = 25.0 if symbol == "NIFTY" else 75.0
                for m in range(20, 315):
                    diff = basis[m] - b0
                    if diff > thresh:
                        ak = nearest_atm(sc[m], step)
                        arr = opt.get((ak, "CE"))
                        if arr is not None:
                            add("4_SynBasis_Surge_LongCE_30m", leg_pnl_1lot(arr, m, m + 30, "BUY", 0.25, symbol, lot, 1.0, True), leg_pnl_1lot(arr, m, m + 30, "BUY", 0.25, symbol, lot, 1.0, False), dstr)
                            add("4_SynBasis_Surge_ShortPE_60m", leg_pnl_1lot(opt.get((ak, "PE")), m, min(360, m + 60), "SELL", 0.35, symbol, lot, 1.0, True) if (ak, "PE") in opt else None, leg_pnl_1lot(opt.get((ak, "PE")), m, min(360, m + 60), "SELL", 0.35, symbol, lot, 1.0, False) if (ak, "PE") in opt else None, dstr)
                        break
                    elif diff < -thresh:
                        ak = nearest_atm(sc[m], step)
                        arr = opt.get((ak, "PE"))
                        if arr is not None:
                            add("4_SynBasis_Drop_LongPE_30m", leg_pnl_1lot(arr, m, m + 30, "BUY", 0.25, symbol, lot, 1.0, True), leg_pnl_1lot(arr, m, m + 30, "BUY", 0.25, symbol, lot, 1.0, False), dstr)
                        break

        # 5. Overnight Gap-Day Option Physics (|Gap| >= 0.45% at 09:15):
        if ace is not None and ape is not None:
            if gap_pct >= 0.45:
                # Gap-Up Fade (Sell ATM CE) vs Continuation (Sell ATM PE)
                add("5_GapUp_SellATM_CE_Fade", leg_pnl_1lot(ace, 5, 360, "SELL", 0.50, symbol, lot, 1.0, True), leg_pnl_1lot(ace, 5, 360, "SELL", 0.50, symbol, lot, 1.0, False), dstr)
                add("5_GapUp_SellATM_PE_Cont", leg_pnl_1lot(ape, 5, 360, "SELL", 0.50, symbol, lot, 1.0, True), leg_pnl_1lot(ape, 5, 360, "SELL", 0.50, symbol, lot, 1.0, False), dstr)
                add("5_GapUp_BuyATM_PE_Fade", leg_pnl_1lot(ape, 5, 360, "BUY", 0.35, symbol, lot, 1.0, True), leg_pnl_1lot(ape, 5, 360, "BUY", 0.35, symbol, lot, 1.0, False), dstr)
            elif gap_pct <= -0.45:
                add("5_GapDown_SellATM_PE_Fade", leg_pnl_1lot(ape, 5, 360, "SELL", 0.50, symbol, lot, 1.0, True), leg_pnl_1lot(ape, 5, 360, "SELL", 0.50, symbol, lot, 1.0, False), dstr)
                add("5_GapDown_SellATM_CE_Cont", leg_pnl_1lot(ace, 5, 360, "SELL", 0.50, symbol, lot, 1.0, True), leg_pnl_1lot(ace, 5, 360, "SELL", 0.50, symbol, lot, 1.0, False), dstr)
                add("5_GapDown_BuyATM_CE_Fade", leg_pnl_1lot(ace, 5, 360, "BUY", 0.35, symbol, lot, 1.0, True), leg_pnl_1lot(ace, 5, 360, "BUY", 0.35, symbol, lot, 1.0, False), dstr)

    for lbl in sorted(B.keys()):
        summarize_vec(lbl, B[lbl][0], B[lbl][1], B[lbl][2])
    print(f"[{symbol}] Physics scan completed in {time.time()-t0:.1f}s")


def main():
    scan_symbol("NIFTY", "2023-07-01")
    scan_symbol("SENSEX", "2024-01-01")


if __name__ == "__main__":
    main()
