"""
intraday_1m_prop_lab.py
-----------------------
Runs ALL 18 Institutional Indian Prop-Desk 1-Minute Intraday Options Strategies
on 100% REAL 1-minute historical NSE NIFTY (3Y: Jul 2023 - Jul 2026) AND
BSE SENSEX (2.5Y: Jan 2024 - Jul 2026) Option Chains (OHLC + Volume + Live 1-min OI).

Single-pass streaming architecture: reads each weekly Parquet once, evaluates
ALL 18 strategies at BOTH 1x Realistic Slippage AND 2x Harsh Slippage, with:
  - Exact minute-by-minute gap-through stop-loss fills
  - Real far-OTM wings purchased from actual 1-min Parquet data for SEBI hedged margin
  - Exact integer lots on Rs 2,00,000 compounding account (zero fractional lots!)
  - Exact Apr-2026 NSE/BSE F&O brokerage, STT, txn, stamp, GST, and 30% FY tax
  - Strict IS (<= Dec 2024) vs Blind OOS (>= Jan 2025, SEBI post-Nov-2024 era!)
"""

import os
import math
import time
import json
import numpy as np
import pandas as pd

from intraday_1m_engine import (
    iter_1m_trading_days, get_lot_size, fno_cost_1m, slip_1m,
    nearest_atm, find_far_wing, INITIAL_CAP, LIQUIDBEES_YIELD,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


# ---------------------------------------------------------------------------
# Minute-by-Minute Reusable Leg & Structure Simulators (Returns Rupee PnL PER LOT)
# ---------------------------------------------------------------------------
def sim_short_leg_1m(arr, m_in: int, m_end: int, sl_pct: float, sym: str, slip_mult: float, lot_sz: int,
                     re_entries: int = 0, force_sl_px_at: dict = None):
    """
    Simulates ONE short option leg minute-by-minute from m_in to m_end.
    Returns (pnl_per_lot, events_list) where events_list records ('SL', m_hit) for Move-to-Cost coordination.
    """
    o, h, l, c, v, oi = arr
    if np.isnan(c[m_in]) or c[m_in] < 2.0:
        return None, []
    e_raw = c[m_in]
    e_px = slip_1m(e_raw, "SELL", sym, slip_mult)
    total_pnl = -fno_cost_1m(e_px, lot_sz, "SELL", sym)
    sl_px = e_raw * (1.0 + sl_pct)
    in_pos = True
    cur_entry_raw = e_raw
    cur_entry_px = e_px
    re_left = re_entries
    events = []

    for m in range(m_in + 1, m_end + 1):
        # Optional external SL override (e.g., Move-to-Cost triggered by opposite leg!)
        if in_pos and force_sl_px_at is not None and m in force_sl_px_at:
            sl_px = min(sl_px, force_sl_px_at[m])

        if in_pos:
            if h[m] >= sl_px:
                # Exact gap-through stop fill + 1.5% stop slip
                raw_x = max(o[m], sl_px) * (1.0 + 0.015 * slip_mult)
                raw_x = min(raw_x, h[m] * (1.0 + 0.01 * slip_mult))
                x_px = slip_1m(raw_x, "BUY", sym, slip_mult)
                total_pnl += (cur_entry_px - x_px) * lot_sz - fno_cost_1m(x_px, lot_sz, "BUY", sym)
                in_pos = False
                events.append(("SL", m))
        else:
            # Re-entry if option price retraces back <= original entry price before 14:30 (m=315)
            if re_left > 0 and m <= min(m_end - 30, 315) and l[m] <= cur_entry_raw:
                raw_re = min(o[m], cur_entry_raw)
                re_px = slip_1m(raw_re, "SELL", sym, slip_mult)
                total_pnl -= fno_cost_1m(re_px, lot_sz, "SELL", sym)
                cur_entry_px = re_px
                sl_px = cur_entry_raw * (1.0 + sl_pct)
                in_pos = True
                re_left -= 1
                events.append(("RE", m))

    if in_pos:
        x_px = slip_1m(c[m_end], "BUY", sym, slip_mult)
        total_pnl += (cur_entry_px - x_px) * lot_sz - fno_cost_1m(x_px, lot_sz, "BUY", sym)
    return total_pnl, events


def sim_straddle_pair_1m(
    day: dict, m_in: int, m_end: int, sl_pct: float, slip_mult: float, lot_sz: int,
    otm_offset: int = 0, hedged: bool = False, move_to_cost: bool = False,
    re_entries: int = 0, re_execute: int = 0, mtm_trail: bool = False,
):
    """
    Exact coupled 1-minute Straddle / Strangle simulator supporting:
      - Real far-OTM wings for SEBI hedged margin
      - Move-to-Cost (when 1 leg hits SL, immediately move other leg's SL to entry price!)
      - Re-Entry (re-enter stopped leg if price returns to entry)
      - Re-Execute (if a leg stops out, close both and open fresh ATM straddle at new spot!)
      - Combined MTM Trailing Profit Lock
    Returns (pnl_per_lot, margin_per_lot) or (None, None).
    """
    sym = day["symbol"]
    step = day["step"]
    opt = day["opt"]
    spot_c = day["spot_c"]

    if np.isnan(spot_c[m_in]):
        return None, None
    atm = nearest_atm(spot_c[m_in], step)
    ce_k = atm + otm_offset
    pe_k = atm - otm_offset
    arr_ce = opt.get((ce_k, "CE"))
    arr_pe = opt.get((pe_k, "PE"))
    if arr_ce is None or arr_pe is None:
        return None, None
    if np.isnan(arr_ce[3][m_in]) or np.isnan(arr_pe[3][m_in]) or arr_ce[3][m_in] < 3.0 or arr_pe[3][m_in] < 3.0:
        return None, None

    # Margin & real far-OTM wing cost if hedged
    wing_pnl = 0.0
    if hedged:
        min_w = 500 if sym == "NIFTY" else 1500
        max_w = 900 if sym == "NIFTY" else 2800
        max_wpx = 20.0 if sym == "NIFTY" else 60.0
        cw_k, cw_in = find_far_wing(opt, ce_k, "CE", m_in, min_w, max_w, step, max_wpx)
        pw_k, pw_in = find_far_wing(opt, pe_k, "PE", m_in, min_w, max_w, step, max_wpx)
        if cw_k is None or pw_k is None:
            return None, None
        cw_out = opt[(cw_k, "CE")][3][m_end]
        pw_out = opt[(pw_k, "PE")][3][m_end]
        for w_in, w_out in [(cw_in, cw_out), (pw_in, pw_out)]:
            e_w = slip_1m(w_in, "BUY", sym, slip_mult)
            wing_pnl -= fno_cost_1m(e_w, lot_sz, "BUY", sym)
            if not np.isnan(w_out) and w_out > 0.30:
                x_w = slip_1m(w_out, "SELL", sym, slip_mult)
                wing_pnl += (x_w - e_w) * lot_sz - fno_cost_1m(x_w, lot_sz, "SELL", sym)
            else:
                wing_pnl -= e_w * lot_sz  # expires near worthless, no exit cost needed if 0-DTE or tiny
        margin_lot = 68_000.0 if sym == "NIFTY" else 65_000.0
    else:
        margin_lot = 150_000.0

    # Fast coupled bar-by-bar loop for CE & PE simultaneously
    ce_o, ce_h, ce_l, ce_c = arr_ce[0], arr_ce[1], arr_ce[2], arr_ce[3]
    pe_o, pe_h, pe_l, pe_c = arr_pe[0], arr_pe[1], arr_pe[2], arr_pe[3]

    ce_raw0 = ce_c[m_in]
    pe_raw0 = pe_c[m_in]
    ce_epx = slip_1m(ce_raw0, "SELL", sym, slip_mult)
    pe_epx = slip_1m(pe_raw0, "SELL", sym, slip_mult)
    pnl = wing_pnl - fno_cost_1m(ce_epx, lot_sz, "SELL", sym) - fno_cost_1m(pe_epx, lot_sz, "SELL", sym)

    ce_open, pe_open = True, True
    ce_sl = ce_raw0 * (1.0 + sl_pct)
    pe_sl = pe_raw0 * (1.0 + sl_pct)
    ce_re_left, pe_re_left = re_entries, re_entries
    re_exec_left = re_execute

    init_credit_rs = (ce_epx + pe_epx) * lot_sz
    peak_mtm = 0.0
    realized = pnl

    for m in range(m_in + 1, m_end + 1):
        ce_hit = ce_open and (ce_h[m] >= ce_sl)
        pe_hit = pe_open and (pe_h[m] >= pe_sl)

        if ce_hit:
            raw_x = min(max(ce_o[m], ce_sl) * (1.0 + 0.015 * slip_mult), ce_h[m] * (1.0 + 0.01 * slip_mult))
            x_px = slip_1m(raw_x, "BUY", sym, slip_mult)
            realized += (ce_epx - x_px) * lot_sz - fno_cost_1m(x_px, lot_sz, "BUY", sym)
            ce_open = False
            if move_to_cost and pe_open:
                pe_sl = min(pe_sl, pe_raw0)

        if pe_hit:
            raw_x = min(max(pe_o[m], pe_sl) * (1.0 + 0.015 * slip_mult), pe_h[m] * (1.0 + 0.01 * slip_mult))
            x_px = slip_1m(raw_x, "BUY", sym, slip_mult)
            realized += (pe_epx - x_px) * lot_sz - fno_cost_1m(x_px, lot_sz, "BUY", sym)
            pe_open = False
            if move_to_cost and ce_open:
                ce_sl = min(ce_sl, ce_raw0)

        # Re-Execute fresh ATM center straddle if either leg hit SL
        if re_exec_left > 0 and (ce_hit or pe_hit) and m <= min(m_end - 45, 300):
            # Close surviving leg too
            if ce_open:
                x_px = slip_1m(ce_c[m], "BUY", sym, slip_mult)
                realized += (ce_epx - x_px) * lot_sz - fno_cost_1m(x_px, lot_sz, "BUY", sym)
                ce_open = False
            if pe_open:
                x_px = slip_1m(pe_c[m], "BUY", sym, slip_mult)
                realized += (pe_epx - x_px) * lot_sz - fno_cost_1m(x_px, lot_sz, "BUY", sym)
                pe_open = False
            new_atm = nearest_atm(spot_c[m], step)
            a_ce = opt.get((new_atm, "CE"))
            a_pe = opt.get((new_atm, "PE"))
            if a_ce is not None and a_pe is not None and not np.isnan(a_ce[3][m]) and not np.isnan(a_pe[3][m]) and a_ce[3][m] > 3 and a_pe[3][m] > 3:
                ce_o, ce_h, ce_l, ce_c = a_ce[0], a_ce[1], a_ce[2], a_ce[3]
                pe_o, pe_h, pe_l, pe_c = a_pe[0], a_pe[1], a_pe[2], a_pe[3]
                ce_raw0, pe_raw0 = ce_c[m], pe_c[m]
                ce_epx = slip_1m(ce_raw0, "SELL", sym, slip_mult)
                pe_epx = slip_1m(pe_raw0, "SELL", sym, slip_mult)
                realized -= fno_cost_1m(ce_epx, lot_sz, "SELL", sym) + fno_cost_1m(pe_epx, lot_sz, "SELL", sym)
                ce_sl = ce_raw0 * (1.0 + sl_pct)
                pe_sl = pe_raw0 * (1.0 + sl_pct)
                ce_open, pe_open = True, True
                re_exec_left -= 1
            continue

        # Re-Entry on stopped individual leg if price retraces <= original entry
        if not ce_open and ce_re_left > 0 and m <= min(m_end - 30, 315) and ce_l[m] <= ce_raw0:
            raw_re = min(ce_o[m], ce_raw0)
            ce_epx = slip_1m(raw_re, "SELL", sym, slip_mult)
            realized -= fno_cost_1m(ce_epx, lot_sz, "SELL", sym)
            ce_sl = ce_raw0 * (1.0 + sl_pct)
            ce_open = True
            ce_re_left -= 1

        if not pe_open and pe_re_left > 0 and m <= min(m_end - 30, 315) and pe_l[m] <= pe_raw0:
            raw_re = min(pe_o[m], pe_raw0)
            pe_epx = slip_1m(raw_re, "SELL", sym, slip_mult)
            realized -= fno_cost_1m(pe_epx, lot_sz, "SELL", sym)
            pe_sl = pe_raw0 * (1.0 + sl_pct)
            pe_open = True
            pe_re_left -= 1

        # Optional combined MTM trailing profit lock
        if mtm_trail and (ce_open or pe_open):
            unreal = (ce_epx - ce_c[m]) * lot_sz if ce_open else 0.0
            unreal += (pe_epx - pe_c[m]) * lot_sz if pe_open else 0.0
            cur_mtm = realized + unreal
            if cur_mtm > peak_mtm:
                peak_mtm = cur_mtm
            if peak_mtm >= init_credit_rs * 0.35 and cur_mtm <= peak_mtm * 0.65:
                if ce_open:
                    x_px = slip_1m(ce_c[m], "BUY", sym, slip_mult)
                    realized += (ce_epx - x_px) * lot_sz - fno_cost_1m(x_px, lot_sz, "BUY", sym)
                    ce_open = False
                if pe_open:
                    x_px = slip_1m(pe_c[m], "BUY", sym, slip_mult)
                    realized += (pe_epx - x_px) * lot_sz - fno_cost_1m(x_px, lot_sz, "BUY", sym)
                    pe_open = False
                break

        if not ce_open and not pe_open and ce_re_left == 0 and pe_re_left == 0:
            break

    if ce_open:
        x_px = slip_1m(ce_c[m_end], "BUY", sym, slip_mult)
        realized += (ce_epx - x_px) * lot_sz - fno_cost_1m(x_px, lot_sz, "BUY", sym)
    if pe_open:
        x_px = slip_1m(pe_c[m_end], "BUY", sym, slip_mult)
        realized += (pe_epx - x_px) * lot_sz - fno_cost_1m(x_px, lot_sz, "BUY", sym)

    return realized, margin_lot


def sim_delta_rolling_fly(day: dict, m_in: int, m_end: int, slip_mult: float, lot_sz: int):
    """P8: Prop-Desk Dynamic Delta-Neutral Rolling Iron Fly (rolls untested leg closer when spot moves >=0.45%)."""
    sym, step, opt, spot_c = day["symbol"], day["step"], day["opt"], day["spot_c"]
    center = nearest_atm(spot_c[m_in], step)
    a_ce, a_pe = opt.get((center, "CE")), opt.get((center, "PE"))
    if a_ce is None or a_pe is None or np.isnan(a_ce[3][m_in]) or np.isnan(a_pe[3][m_in]) or a_ce[3][m_in] < 3 or a_pe[3][m_in] < 3:
        return None, None
    min_w = 500 if sym == "NIFTY" else 1500
    max_w = 900 if sym == "NIFTY" else 2800
    max_wpx = 20.0 if sym == "NIFTY" else 60.0
    cw_k, cw_in = find_far_wing(opt, center, "CE", m_in, min_w, max_w, step, max_wpx)
    pw_k, pw_in = find_far_wing(opt, center, "PE", m_in, min_w, max_w, step, max_wpx)
    if cw_k is None or pw_k is None:
        return None, None

    pnl = 0.0
    for wk, ot, w_in in [(cw_k, "CE", cw_in), (pw_k, "PE", pw_in)]:
        ew = slip_1m(w_in, "BUY", sym, slip_mult)
        pnl -= fno_cost_1m(ew, lot_sz, "BUY", sym)
        wo = opt[(wk, ot)][3][m_end]
        if not np.isnan(wo) and wo > 0.30:
            xw = slip_1m(wo, "SELL", sym, slip_mult)
            pnl += (xw - ew) * lot_sz - fno_cost_1m(xw, lot_sz, "SELL", sym)
        else:
            pnl -= ew * lot_sz

    ce_k, pe_k = center, center
    ce_epx = slip_1m(a_ce[3][m_in], "SELL", sym, slip_mult)
    pe_epx = slip_1m(a_pe[3][m_in], "SELL", sym, slip_mult)
    pnl -= fno_cost_1m(ce_epx, lot_sz, "SELL", sym) + fno_cost_1m(pe_epx, lot_sz, "SELL", sym)
    init_cr = (ce_epx + pe_epx) * lot_sz
    rolls = 0
    margin_lot = 70_000.0 if sym == "NIFTY" else 68_000.0

    for m in range(m_in + 1, m_end + 1):
        sp = spot_c[m]
        ce_now = opt[(ce_k, "CE")][3][m]
        pe_now = opt[(pe_k, "PE")][3][m]
        # Hard combined stop-loss at -0.60 * initial credit
        cur_mtm = pnl + (ce_epx - ce_now + pe_epx - pe_now) * lot_sz
        if cur_mtm <= -init_cr * 0.60:
            x_ce = slip_1m(ce_now, "BUY", sym, slip_mult)
            x_pe = slip_1m(pe_now, "BUY", sym, slip_mult)
            pnl += (ce_epx - x_ce + pe_epx - x_pe) * lot_sz - fno_cost_1m(x_ce, lot_sz, "BUY", sym) - fno_cost_1m(x_pe, lot_sz, "BUY", sym)
            return pnl, margin_lot

        if rolls < 3 and m <= 315:
            # If spot rallied >= 0.45% above pe_k -> roll Put UP to new ATM
            if (sp - pe_k) / sp >= 0.0045:
                new_pk = nearest_atm(sp, step)
                if new_pk > pe_k and (new_pk, "PE") in opt and not np.isnan(opt[(new_pk, "PE")][3][m]) and opt[(new_pk, "PE")][3][m] > 3:
                    x_pe = slip_1m(pe_now, "BUY", sym, slip_mult)
                    pnl += (pe_epx - x_pe) * lot_sz - fno_cost_1m(x_pe, lot_sz, "BUY", sym)
                    pe_k = new_pk
                    pe_epx = slip_1m(opt[(pe_k, "PE")][3][m], "SELL", sym, slip_mult)
                    pnl -= fno_cost_1m(pe_epx, lot_sz, "SELL", sym)
                    rolls += 1
            elif (ce_k - sp) / sp >= 0.0045:
                new_ck = nearest_atm(sp, step)
                if new_ck < ce_k and (new_ck, "CE") in opt and not np.isnan(opt[(new_ck, "CE")][3][m]) and opt[(new_ck, "CE")][3][m] > 3:
                    x_ce = slip_1m(ce_now, "BUY", sym, slip_mult)
                    pnl += (ce_epx - x_ce) * lot_sz - fno_cost_1m(x_ce, lot_sz, "BUY", sym)
                    ce_k = new_ck
                    ce_epx = slip_1m(opt[(ce_k, "CE")][3][m], "SELL", sym, slip_mult)
                    pnl -= fno_cost_1m(ce_epx, lot_sz, "SELL", sym)
                    rolls += 1

    x_ce = slip_1m(opt[(ce_k, "CE")][3][m_end], "BUY", sym, slip_mult)
    x_pe = slip_1m(opt[(pe_k, "PE")][3][m_end], "BUY", sym, slip_mult)
    pnl += (ce_epx - x_ce + pe_epx - x_pe) * lot_sz - fno_cost_1m(x_ce, lot_sz, "BUY", sym) - fno_cost_1m(x_pe, lot_sz, "BUY", sym)
    return pnl, margin_lot


def sim_long_option_trade(arr, m_in: int, m_end: int, sl_pct: float, tp_pct: float, trail_pct: float, sym: str, slip_mult: float, lot_sz: int):
    """Exact 1-min long option trade with initial SL, TP, and peak trailing stop."""
    o, h, l, c = arr[0], arr[1], arr[2], arr[3]
    if np.isnan(c[m_in]) or c[m_in] < 3.0:
        return None, None
    e_raw = c[m_in]
    e_px = slip_1m(e_raw, "BUY", sym, slip_mult)
    cost_in = fno_cost_1m(e_px, lot_sz, "BUY", sym)
    peak = e_raw
    sl_px = e_raw * (1.0 - sl_pct)
    tp_px = e_raw * (1.0 + tp_pct)

    for m in range(m_in + 1, m_end + 1):
        # Conservative: check SL first
        if l[m] <= sl_px:
            raw_x = max(0.05, min(o[m], sl_px) * (1.0 - 0.015 * slip_mult))
            x_px = slip_1m(raw_x, "SELL", sym, slip_mult)
            return (x_px - e_px) * lot_sz - cost_in - fno_cost_1m(x_px, lot_sz, "SELL", sym), e_px * lot_sz
        if h[m] >= tp_px:
            raw_x = max(o[m], tp_px)
            x_px = slip_1m(raw_x, "SELL", sym, slip_mult)
            return (x_px - e_px) * lot_sz - cost_in - fno_cost_1m(x_px, lot_sz, "SELL", sym), e_px * lot_sz
        if h[m] > peak:
            peak = h[m]
            if trail_pct > 0 and peak >= e_raw * 1.25:
                sl_px = max(sl_px, peak * (1.0 - trail_pct))

    x_px = slip_1m(c[m_end], "SELL", sym, slip_mult)
    return (x_px - e_px) * lot_sz - cost_in - fno_cost_1m(x_px, lot_sz, "SELL", sym), e_px * lot_sz


# ---------------------------------------------------------------------------
# Strategy Evaluators on One 1-Minute Trading Day (Returns (pnl_per_lot, margin_or_debit_per_lot, is_buy))
# ---------------------------------------------------------------------------
def eval_day_all_18(day: dict, slip_mult: float, lot_sz: int):
    sym, step, opt = day["symbol"], day["step"], day["opt"]
    so, sh, sl, sc = day["spot_o"], day["spot_h"], day["spot_l"], day["spot_c"]
    dte = day["dte"]
    m_920 = 5    # 09:20 IST
    m_end = 360  # 15:15 IST (safe square-off before 15:30 close!)

    out = {}

    # P1..P12: Straddle / Strangle Prop-Desk Family
    out["P1_920_Strad_25SL_Naked"]   = (*sim_straddle_pair_1m(day, m_920, m_end, 0.25, slip_mult, lot_sz, 0, False, False, 0, 0, False), False)
    out["P2_920_Strad_25SL_MoveCost"]= (*sim_straddle_pair_1m(day, m_920, m_end, 0.25, slip_mult, lot_sz, 0, False, True, 0, 0, False), False)
    out["P3_920_ReEntry_2x_Naked"]   = (*sim_straddle_pair_1m(day, m_920, m_end, 0.25, slip_mult, lot_sz, 0, False, False, 2, 0, False), False)
    out["P4_920_ReExec_Center_2x"]   = (*sim_straddle_pair_1m(day, m_920, m_end, 0.25, slip_mult, lot_sz, 0, False, False, 0, 2, False), False)
    out["P5_Hedged_920_MoveCost"]    = (*sim_straddle_pair_1m(day, m_920, m_end, 0.25, slip_mult, lot_sz, 0, True, True, 0, 0, False), False)
    out["P6_Hedged_ReEntry_2x"]      = (*sim_straddle_pair_1m(day, m_920, m_end, 0.25, slip_mult, lot_sz, 0, True, False, 2, 0, False), False)

    # P7: Staggered 3-Tranche Hedged Straddle (09:20, 10:15, 11:30)
    t_pnls = []
    t_mgn = None
    for mt in (5, 60, 135):
        p_t, m_t = sim_straddle_pair_1m(day, mt, m_end, 0.25, slip_mult, lot_sz, 0, True, True, 0, 0, False)
        if p_t is not None:
            t_pnls.append(p_t)
            t_mgn = m_t
    out["P7_Hedged_Staggered_3Tr"]   = (float(np.mean(t_pnls)), t_mgn, False) if t_pnls else (None, None, False)

    out["P8_DeltaNeutral_RollFly"]   = (*sim_delta_rolling_fly(day, m_920, m_end, slip_mult, lot_sz), False)
    out["P9_0DTE_Hedged_ReEntry2x"]  = out["P6_Hedged_ReEntry_2x"] if dte == 0 else (None, None, False)
    out["P10_0to1DTE_Hedged_MvCost"] = out["P5_Hedged_920_MoveCost"] if dte <= 1 else (None, None, False)

    otm_off = 150 if sym == "NIFTY" else 400
    out["P11_Hedged_Strang_MvCost"]  = (*sim_straddle_pair_1m(day, m_920, m_end, 0.35, slip_mult, lot_sz, otm_off, True, True, 0, 0, False), False)
    out["P12_Hedged_MTM_Trail"]      = (*sim_straddle_pair_1m(day, m_920, m_end, 0.30, slip_mult, lot_sz, 0, True, False, 0, 0, True), False)

    # G1: 0-DTE Afternoon Gamma Blast (13:15 - 15:10 breakout of 12:15-13:15 midday range!)
    g1_res = (None, None, True)
    if dte == 0:
        mid_hi = np.nanmax(sh[180:240])  # 12:15 - 13:14
        mid_lo = np.nanmin(sl[180:240])
        mid_rng = (mid_hi - mid_lo) / sc[239] if sc[239] > 0 else 1.0
        if mid_rng <= 0.006:  # Tight midday compression (< 0.6%)!
            for m in range(241, 340):
                if sc[m] > mid_hi:
                    k = nearest_atm(sc[m], step)
                    arr = opt.get((k, "CE"))
                    if arr is not None:
                        p, deb = sim_long_option_trade(arr, m, 358, 0.30, 1.50, 0.22, sym, slip_mult, lot_sz)
                        g1_res = (p, deb, True)
                    break
                elif sc[m] < mid_lo:
                    k = nearest_atm(sc[m], step)
                    arr = opt.get((k, "PE"))
                    if arr is not None:
                        p, deb = sim_long_option_trade(arr, m, 358, 0.30, 1.50, 0.22, sym, slip_mult, lot_sz)
                        g1_res = (p, deb, True)
                    break
    out["G1_0DTE_GammaBlast_Buy"] = g1_res

    # Precompute 1-min live ATM-band Total CE OI & Total PE OI (for G2 & G3)
    atm0 = nearest_atm(sc[5], step)
    band_ks = [atm0 + j * step for j in range(-6, 7)]
    ce_oi_ts = np.zeros(375, dtype=np.float64)
    pe_oi_ts = np.zeros(375, dtype=np.float64)
    for k in band_ks:
        if (k, "CE") in opt:
            ce_oi_ts += np.nan_to_num(opt[(k, "CE")][5], nan=0.0)
        if (k, "PE") in opt:
            pe_oi_ts += np.nan_to_num(opt[(k, "PE")][5], nan=0.0)

    # G2: Live 1-Min OI Unwinding Short-Covering Momentum Buyer (09:45 - 14:15)
    g2_res = (None, None, True)
    for m in range(30, 300):
        ce_prev, pe_prev = ce_oi_ts[m - 15], pe_oi_ts[m - 15]
        if ce_prev > 0 and pe_prev > 0:
            ce_chg = (ce_oi_ts[m] - ce_prev) / ce_prev
            pe_chg = (pe_oi_ts[m] - pe_prev) / pe_prev
            if ce_chg < -0.02 and pe_chg > 0.02 and sc[m] > np.nanmax(sh[m - 15:m]):
                k = nearest_atm(sc[m], step)
                arr = opt.get((k, "CE"))
                if arr is not None:
                    p, deb = sim_long_option_trade(arr, m, m_end, 0.25, 0.70, 0.18, sym, slip_mult, lot_sz)
                    g2_res = (p, deb, True)
                break
            elif pe_chg < -0.02 and ce_chg > 0.02 and sc[m] < np.nanmin(sl[m - 15:m]):
                k = nearest_atm(sc[m], step)
                arr = opt.get((k, "PE"))
                if arr is not None:
                    p, deb = sim_long_option_trade(arr, m, m_end, 0.25, 0.70, 0.18, sym, slip_mult, lot_sz)
                    g2_res = (p, deb, True)
                break
    out["G2_1Min_OI_Unwind_Buyer"] = g2_res

    # G3: 15-Min ORB + Live OI Confirmation Buyer
    g3_res = (None, None, True)
    orb_hi, orb_lo = np.nanmax(sh[0:15]), np.nanmin(sl[0:15])
    for m in range(16, 260):
        if ce_oi_ts[15] > 0 and pe_oi_ts[15] > 0:
            ce_d = (ce_oi_ts[m] - ce_oi_ts[15]) / ce_oi_ts[15]
            pe_d = (pe_oi_ts[m] - pe_oi_ts[15]) / pe_oi_ts[15]
            if sc[m] > orb_hi and pe_d > ce_d + 0.03:
                k = nearest_atm(sc[m], step)
                arr = opt.get((k, "CE"))
                if arr is not None:
                    p, deb = sim_long_option_trade(arr, m, m_end, 0.25, 0.75, 0.18, sym, slip_mult, lot_sz)
                    g3_res = (p, deb, True)
                break
            elif sc[m] < orb_lo and ce_d > pe_d + 0.03:
                k = nearest_atm(sc[m], step)
                arr = opt.get((k, "PE"))
                if arr is not None:
                    p, deb = sim_long_option_trade(arr, m, m_end, 0.25, 0.75, 0.18, sym, slip_mult, lot_sz)
                    g3_res = (p, deb, True)
                break
    out["G3_15m_ORB_OI_Buyer"] = g3_res

    # G4: 9:16 AM Opening Panic IV-Crush Hedged Straddle (exit 10:45 AM = m=90)
    out["G4_916_OpenSpike_VolCrush"] = (*sim_straddle_pair_1m(day, 1, 90, 0.25, slip_mult, lot_sz, 0, True, True, 0, 0, False), False)

    # G5 & G6: India's Famous Straddle-VWAP Engine (compute live intraday VWAP of ATM CE + PE!)
    g5_res = (None, None, False)
    g6_res = (None, None, True)
    a_ce0 = opt.get((atm0, "CE"))
    a_pe0 = opt.get((atm0, "PE"))
    if a_ce0 is not None and a_pe0 is not None:
        strad_c = a_ce0[3] + a_pe0[3]
        strad_v = np.maximum(1.0, a_ce0[4] + a_pe0[4])
        cum_pv = np.cumsum(np.nan_to_num(strad_c, nan=0.0) * strad_v)
        cum_v = np.cumsum(strad_v)
        svwap = cum_pv / np.maximum(1.0, cum_v)

        # G5: Short Hedged Straddle ONLY when Combined Straddle drops below its VWAP after 09:45!
        for m in range(30, 220):
            if not np.isnan(strad_c[m]) and svwap[m] > 0 and strad_c[m] < svwap[m] * 0.985:
                p, mg = sim_straddle_pair_1m(day, m, m_end, 0.22, slip_mult, lot_sz, 0, True, True, 0, 0, False)
                g5_res = (p, mg, False)
                break

        # G6: Long Directional Breakout when Combined Straddle EXPLODES > +10% above its VWAP!
        for m in range(25, 280):
            if not np.isnan(strad_c[m]) and svwap[m] > 0 and strad_c[m] > svwap[m] * 1.10:
                ot = "CE" if sc[m] >= sc[0] else "PE"
                k = nearest_atm(sc[m], step)
                arr = opt.get((k, ot))
                if arr is not None:
                    p, deb = sim_long_option_trade(arr, m, m_end, 0.25, 0.80, 0.18, sym, slip_mult, lot_sz)
                    g6_res = (p, deb, True)
                break

    out["G5_Straddle_VWAP_Sell"] = g5_res
    out["G6_Straddle_VWAP_BuyBreak"] = g6_res

    return out


# ---------------------------------------------------------------------------
# Exact Integer-Lot Compounding Ledger Simulator (Rs 2,00,000 Start, 30% Tax)
# ---------------------------------------------------------------------------
def compound_integer_lots(name: str, day_records: list, split_date: str = "2025-01-01", risk_pct_buy: float = 0.08):
    """day_records: list of (date_str, pnl_per_lot, margin_or_debit_per_lot, is_buy)"""
    cash = INITIAL_CAP
    fy_pnl = 0.0
    prev_fy = None
    eq_dates, eq_vals, trade_pnls = [], [], []
    daily_pct_map = {}

    for dstr, pnl_lot, cap_lot, is_buy in day_records:
        dt = pd.Timestamp(dstr)
        fy = dt.year if dt.month >= 4 else dt.year - 1
        if prev_fy is not None and fy != prev_fy:
            if fy_pnl > 0:
                cash -= fy_pnl * 0.30
            fy_pnl = 0.0
        prev_fy = fy

        cash += max(0.0, cash) * (LIQUIDBEES_YIELD / 252.0)
        day_rupee = 0.0
        if pnl_lot is not None and cap_lot is not None and cap_lot > 0 and cash > 40_000:
            if is_buy:
                lots = int((cash * risk_pct_buy) // cap_lot)
                if lots == 0 and cap_lot <= cash * (risk_pct_buy * 1.4):
                    lots = 1
                lots = max(0, min(lots, 30))
            else:
                lots = int((cash * 0.85) // cap_lot)
                lots = max(0, min(lots, 35))
            if lots >= 1:
                day_rupee = pnl_lot * lots
                cash = max(1.0, cash + day_rupee)
                fy_pnl += day_rupee
                trade_pnls.append(day_rupee)

        daily_pct_map[dt] = day_rupee / max(1.0, cash - day_rupee)
        eq_dates.append(dt)
        eq_vals.append(cash)

    if fy_pnl > 0 and eq_vals:
        cash = max(1.0, cash - fy_pnl * 0.30)
        eq_vals[-1] = cash

    eq = pd.Series(eq_vals, index=pd.DatetimeIndex(eq_dates))
    split_ts = pd.Timestamp(split_date)

    def m(s):
        if len(s) < 20:
            return 0.0, 0.0, 0.0
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        tot = s.iloc[-1] / s.iloc[0]
        cagr = (tot ** (1.0 / yrs) - 1.0) * 100.0 if (yrs > 0 and tot > 0) else -99.0
        r = s.pct_change().dropna()
        shrp = (r.mean() / r.std() * math.sqrt(252)) if r.std() > 1e-9 else 0.0
        dd = ((s / s.cummax()) - 1.0).min() * 100.0
        return cagr, shrp, dd

    full_c, shrp, dd = m(eq)
    is_c, _, _ = m(eq[eq.index < split_ts])
    oos_c, _, _ = m(eq[eq.index >= split_ts])
    mo = ((1.0 + max(-0.99, full_c / 100.0)) ** (1.0 / 12.0) - 1.0) * 100.0
    m_eq = eq.resample("ME").last().pct_change().dropna() * 100.0
    pos_mo = (m_eq > 0).mean() * 100.0 if len(m_eq) else 0.0
    best_mo = m_eq.max() if len(m_eq) else 0.0
    worst_mo = m_eq.min() if len(m_eq) else 0.0
    n_tr = len(trade_pnls)
    win = (sum(1 for x in trade_pnls if x > 0) / n_tr * 100.0) if n_tr else 0.0
    return {
        "name": name, "mo": mo, "full": full_c, "is": is_c, "oos": oos_c,
        "sharpe": shrp, "dd": dd, "trades": n_tr, "win": win,
        "pos_mo": pos_mo, "best_mo": best_mo, "worst_mo": worst_mo,
        "final": float(eq.iloc[-1]), "eq": eq, "daily_ret": pd.Series(daily_pct_map),
    }


def run_symbol_lab(symbol: str, min_date: str):
    t0 = time.time()
    rec_1x = {}
    rec_2x = {}
    n_days = 0
    for day in iter_1m_trading_days(symbol, min_date=min_date, max_date="2026-07-05"):
        lot_sz = get_lot_size(symbol, day["date"], fixed_current=False)
        r1 = eval_day_all_18(day, slip_mult=1.0, lot_sz=lot_sz)
        r2 = eval_day_all_18(day, slip_mult=2.0, lot_sz=lot_sz)
        for k, val in r1.items():
            rec_1x.setdefault(k, []).append((day["date"], *val))
        for k, val in r2.items():
            rec_2x.setdefault(k, []).append((day["date"], *val))
        n_days += 1
        if n_days % 150 == 0:
            print(f"  [{symbol}] Processed {n_days} trading days ({time.time()-t0:.1f}s)...", flush=True)

    hdr = f"{f'{symbol} 1-Min Prop Strategy':<28} | {'Mo%':>6} | {'Full%':>8} | {'IS%':>7} | {'OOS%':>7} | {'Shrp':>5} | {'MaxDD':>7} | {'Trds':>4} | {'Win':>4} | {'+Mo':>4} | {'2xSlip%':>8}"
    sep = "-" * len(hdr)
    print("\n" + "=" * len(hdr))
    print(f"{symbol} 1-MINUTE INTRADAY PROP-DESK LAB ({n_days} days | IS <= 2024 vs Blind OOS >= 2025 | Real 1m OHLC+OI)")
    print("=" * len(hdr))
    print(hdr); print(sep)

    summaries = {}
    for k in rec_1x.keys():
        s1 = compound_integer_lots(k, rec_1x[k], split_date="2025-01-01")
        s2 = compound_integer_lots(k, rec_2x[k], split_date="2025-01-01")
        summaries[k] = (s1, s2, rec_1x[k], rec_2x[k])
        star = " ★" if (s1["is"] > 15 and s1["oos"] > 15 and s2["full"] > 10) else ""
        print(
            f"{k:<28} | {s1['mo']:>+5.2f}% | {s1['full']:>+7.2f}% | {s1['is']:>+6.1f}% | {s1['oos']:>+6.1f}% | "
            f"{s1['sharpe']:>5.2f} | {s1['dd']:>+6.1f}% | {s1['trades']:>4} | {s1['win']:>3.0f}% | "
            f"{s1['pos_mo']:>3.0f}% | {s2['full']:>+7.2f}%{star}"
        )
    print(f"[{symbol}] Completed {n_days} 1-minute trading days in {time.time()-t0:.1f}s!")
    return summaries


def main():
    n_sum = run_symbol_lab("NIFTY", min_date="2023-07-01")
    s_sum = run_symbol_lab("SENSEX", min_date="2024-01-01")

    # Save raw daily per-lot records for Round 2 deep optimization & Multi-Index/Multi-Engine Stacking!
    save_obj = {
        "NIFTY": {k: {"r1": v[2], "r2": v[3]} for k, v in n_sum.items()},
        "SENSEX": {k: {"r1": v[2], "r2": v[3]} for k, v in s_sum.items()},
    }
    pd.to_pickle(save_obj, os.path.join(DATA_DIR, "intraday_1m_round1_records.pkl"))
    print("Saved raw 1-min daily records -> data/intraday_1m_round1_records.pkl")


if __name__ == "__main__":
    main()
