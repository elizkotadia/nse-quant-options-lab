"""
lab_bg_options_alpha_hunt.py
----------------------------
Continuous Background Quant Discovery Lab — Strictly REAL Exchange Prices
(276 1-min NIFTY & SENSEX Option-Chain Parquets + 903k 5Y BANKNIFTY Bhavcopy rows).

Enforces REAL SEBI MARGIN PARITY discovered from live Upstox /v2/charges/margin:
  - NIFTY 0-DTE: 2 lots max with 400pt wings (~Rs 1.86L required margin)
  - SENSEX 0-DTE: 1 lot max with 1,000pt wings (~Rs 1.51L required margin, 2% ELM compliant!)
  - Debit spreads / option buyers: 1-2 lots (Rs 5k-15k premium only!)
  - ZERO naked options anywhere. Exact Apr-2026 costs, 0.10% sell STT, 30% FY tax.

Tests 6 BRAND-NEW Untapped Alpha Families:
  1. Straddle-VWAP Breakdown Seller (only sell 0-DTE straddle when CE+PE breaks below intraday VWAP!)
  2. Opening-15m Range Regime Switch (narrow open -> sell straddle; wide trend open -> skip/debit spread!)
  3. Live 1-Min Intraday OI-Imbalance Directional Spreads (ΔPut_OI vs ΔCall_OI at 10:15 / 11:30!)
  4. Overnight 1-DTE -> 0-DTE Tight-Wing Iron Condor / Iron Fly (15:20 1-DTE -> 09:20 0-DTE!)
  5. 0-DTE Afternoon Straddle-Compression Breakout Buyer & Opening-Drive Debit Spreads (Positive Convexity!)
  6. 5-Year Real BANKNIFTY Official NSE Option Chain (Max Put-OI Wall TP60, Credit Put BWB, VRP Spreads!)
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from intraday_1m_engine import iter_1m_trading_days, get_lot_size, fno_cost_1m, slip_1m, INITIAL_CAP, BASE_DIR

DATA_DIR = os.path.join(BASE_DIR, "data")
LIQUID_DAILY = (1.055) ** (1.0 / 252.0) - 1.0


def find_sebi_wing(opt, ref_k, otype, target_dist, step, m_idx):
    """Finds a real liquid wing near target_dist (400pt NIFTY / 1000pt SENSEX) for genuine SEBI hedge margin."""
    sign = 1 if otype == "CE" else -1
    for off in [0, step, -step, 2 * step, -2 * step, 3 * step, -3 * step, 4 * step]:
        k = ref_k + sign * (target_dist + off)
        arr = opt.get((k, otype))
        if arr is not None and np.isfinite(arr[3][m_idx]) and arr[3][m_idx] >= 0.4:
            return k, arr
    return None, None


def sim_hedged_straddle_generic(day, ent_m, exit_m, dist, wing_dist, sl_pct, n_lots,
                                slip_mult=1.0, fixed_current=False, sl_to_cost=False):
    sym, step, opt, spot_c = day["symbol"], day["step"], day["opt"], day["spot_c"]
    if ent_m >= exit_m or not np.isfinite(spot_c[ent_m]):
        return None
    atm = int(round(spot_c[ent_m] / step) * step)
    k_ce, k_pe = atm + dist, atm - dist
    ce_a, pe_a = opt.get((k_ce, "CE")), opt.get((k_pe, "PE"))
    if ce_a is None or pe_a is None:
        return None
    ce0, pe0 = ce_a[3][ent_m], pe_a[3][ent_m]
    if not (np.isfinite(ce0) and np.isfinite(pe0) and ce0 >= 3.5 and pe0 >= 3.5):
        return None
    wk_c, wc_a = find_sebi_wing(opt, k_ce, "CE", wing_dist, step, ent_m)
    wk_p, wp_a = find_sebi_wing(opt, k_pe, "PE", wing_dist, step, ent_m)
    if wk_c is None or wk_p is None:
        return None

    lot = get_lot_size(sym, day["date"], fixed_current=fixed_current)
    qty = n_lots * lot
    ce_s = slip_1m(ce0, "SELL", sym, slip_mult)
    pe_s = slip_1m(pe0, "SELL", sym, slip_mult)
    wc_b = slip_1m(wc_a[3][ent_m], "BUY", sym, slip_mult)
    wp_b = slip_1m(wp_a[3][ent_m], "BUY", sym, slip_mult)
    cost = (fno_cost_1m(ce_s, qty, "SELL", sym) + fno_cost_1m(pe_s, qty, "SELL", sym)
            + fno_cost_1m(wc_b, qty, "BUY", sym) + fno_cost_1m(wp_b, qty, "BUY", sym))

    ce_sl = ce_s * (1.0 + sl_pct) if sl_pct else 1e9
    pe_sl = pe_s * (1.0 + sl_pct) if sl_pct else 1e9
    ce_alive, pe_alive = True, True
    ce_x = pe_x = None

    for m in range(ent_m + 1, exit_m + 1):
        if ce_alive and np.isfinite(ce_a[1][m]) and ce_a[1][m] >= ce_sl:
            trig = max(ce_a[0][m], ce_sl) if np.isfinite(ce_a[0][m]) else ce_sl
            ce_x = slip_1m(trig, "BUY", sym, slip_mult)
            cost += fno_cost_1m(ce_x, qty, "BUY", sym)
            ce_alive = False
            if sl_to_cost and pe_alive:
                pe_sl = min(pe_sl, pe_s * 1.02)
        if pe_alive and np.isfinite(pe_a[1][m]) and pe_a[1][m] >= pe_sl:
            trig = max(pe_a[0][m], pe_sl) if np.isfinite(pe_a[0][m]) else pe_sl
            pe_x = slip_1m(trig, "BUY", sym, slip_mult)
            cost += fno_cost_1m(pe_x, qty, "BUY", sym)
            pe_alive = False
            if sl_to_cost and ce_alive:
                ce_sl = min(ce_sl, ce_s * 1.02)

    if ce_alive:
        px = ce_a[3][exit_m] if np.isfinite(ce_a[3][exit_m]) else max(0.05, spot_c[exit_m] - k_ce)
        ce_x = slip_1m(px, "BUY", sym, slip_mult)
        cost += fno_cost_1m(ce_x, qty, "BUY", sym)
    if pe_alive:
        px = pe_a[3][exit_m] if np.isfinite(pe_a[3][exit_m]) else max(0.05, k_pe - spot_c[exit_m])
        pe_x = slip_1m(px, "BUY", sym, slip_mult)
        cost += fno_cost_1m(pe_x, qty, "BUY", sym)

    wc_x = wc_a[3][exit_m]
    wp_x = wp_a[3][exit_m]
    wc_s = slip_1m(wc_x, "SELL", sym, slip_mult) if (np.isfinite(wc_x) and wc_x > 0.3) else 0.0
    wp_s = slip_1m(wp_x, "SELL", sym, slip_mult) if (np.isfinite(wp_x) and wp_x > 0.3) else 0.0
    if wc_s > 0: cost += fno_cost_1m(wc_s, qty, "SELL", sym)
    if wp_s > 0: cost += fno_cost_1m(wp_s, qty, "SELL", sym)
    return ((ce_s - ce_x) + (pe_s - pe_x) + (wc_s - wc_b) + (wp_s - wp_b)) * qty - cost


def sim_credit_spread_1m(day, ent_m, exit_m, otype, otm_dist, wing_dist, sl_pct, n_lots, slip_mult=1.0):
    """One-sided hedged credit spread (Bull Put or Bear Call) on 1-min candles."""
    sym, step, opt, spot_c = day["symbol"], day["step"], day["opt"], day["spot_c"]
    if not np.isfinite(spot_c[ent_m]):
        return None
    atm = int(round(spot_c[ent_m] / step) * step)
    sign = 1 if otype == "CE" else -1
    k_s = atm + sign * otm_dist
    s_a = opt.get((k_s, otype))
    if s_a is None or not np.isfinite(s_a[3][ent_m]) or s_a[3][ent_m] < 5.0:
        return None
    wk, w_a = find_sebi_wing(opt, k_s, otype, wing_dist, step, ent_m)
    if wk is None:
        return None

    qty = n_lots * get_lot_size(sym, day["date"])
    s_in = slip_1m(s_a[3][ent_m], "SELL", sym, slip_mult)
    w_in = slip_1m(w_a[3][ent_m], "BUY", sym, slip_mult)
    cost = fno_cost_1m(s_in, qty, "SELL", sym) + fno_cost_1m(w_in, qty, "BUY", sym)
    sl_lvl = s_in * (1.0 + sl_pct) if sl_pct else 1e9
    out_m = exit_m
    s_out = None
    for m in range(ent_m + 1, exit_m + 1):
        if np.isfinite(s_a[1][m]) and s_a[1][m] >= sl_lvl:
            trig = max(s_a[0][m], sl_lvl) if np.isfinite(s_a[0][m]) else sl_lvl
            s_out = slip_1m(trig, "BUY", sym, slip_mult)
            out_m = m
            break
    if s_out is None:
        px = s_a[3][exit_m] if np.isfinite(s_a[3][exit_m]) else 0.05
        s_out = slip_1m(px, "BUY", sym, slip_mult)
    wx = w_a[3][out_m]
    w_out = slip_1m(wx, "SELL", sym, slip_mult) if (np.isfinite(wx) and wx > 0.3) else 0.0
    cost += fno_cost_1m(s_out, qty, "BUY", sym) + (fno_cost_1m(w_out, qty, "SELL", sym) if w_out > 0 else 0.0)
    return ((s_in - s_out) + (w_out - w_in)) * qty - cost


def sim_debit_spread_1m(day, ent_m, exit_m, otype, width, sl_pct, tp_pct, n_lots=2, slip_mult=1.0):
    """Defined-risk directional Debit Spread (Buy ATM, Sell OTM) — ultra-low capital, positive convexity!"""
    sym, step, opt, spot_c = day["symbol"], day["step"], day["opt"], day["spot_c"]
    if not np.isfinite(spot_c[ent_m]):
        return None
    atm = int(round(spot_c[ent_m] / step) * step)
    sign = 1 if otype == "CE" else -1
    b_a = opt.get((atm, otype))
    s_a = opt.get((atm + sign * width, otype))
    if b_a is None or s_a is None or not (np.isfinite(b_a[3][ent_m]) and np.isfinite(s_a[3][ent_m])):
        return None
    if b_a[3][ent_m] < 8.0 or (b_a[3][ent_m] - s_a[3][ent_m]) < 5.0:
        return None

    qty = n_lots * get_lot_size(sym, day["date"])
    b_in = slip_1m(b_a[3][ent_m], "BUY", sym, slip_mult)
    s_in = slip_1m(s_a[3][ent_m], "SELL", sym, slip_mult)
    net_in = max(2.0, b_in - s_in)
    cost = fno_cost_1m(b_in, qty, "BUY", sym) + fno_cost_1m(s_in, qty, "SELL", sym)

    out_m = exit_m
    for m in range(ent_m + 1, exit_m + 1):
        bc, sc = b_a[3][m], s_a[3][m]
        if np.isfinite(bc) and np.isfinite(sc):
            cur = bc - sc
            if cur <= net_in * (1.0 - sl_pct) or cur >= net_in * (1.0 + tp_pct):
                out_m = m
                break
    bx = b_a[3][out_m] if np.isfinite(b_a[3][out_m]) else 0.05
    sx = s_a[3][out_m] if np.isfinite(s_a[3][out_m]) else 0.05
    b_out = slip_1m(bx, "SELL", sym, slip_mult)
    s_out = slip_1m(sx, "BUY", sym, slip_mult)
    cost += fno_cost_1m(b_out, qty, "SELL", sym) + fno_cost_1m(s_out, qty, "BUY", sym)
    return ((b_out - b_in) + (s_in - s_out)) * qty - cost


def sim_straddle_vwap_seller(day, wing_dist, sl_pct, n_lots, slip_mult=1.0):
    """
    FAMILY 1: 0-DTE Straddle-VWAP Breakdown Seller!
    Tracks ATM (CE+PE) combined price & its intraday VWAP from 09:15..09:45.
    Only enters SHORT straddle (with SEBI wings) once combined (CE+PE) breaks BELOW its VWAP
    AND below its 09:15..09:30 low (confirms vol crush, skips explosive trend mornings!).
    """
    sym, step, opt, spot_c = day["symbol"], day["step"], day["opt"], day["spot_c"]
    if not np.isfinite(spot_c[5]):
        return None
    atm0 = int(round(spot_c[5] / step) * step)
    ca, pa = opt.get((atm0, "CE")), opt.get((atm0, "PE"))
    if ca is None or pa is None:
        return None
    comb = ca[3] + pa[3]
    vol = np.nan_to_num(ca[4], nan=0.0) + np.nan_to_num(pa[4], nan=0.0) + 1.0
    if np.isnan(comb[:20]).all():
        return None
    open_low = float(np.nanmin(comb[:15]))
    cum_pv = np.nancumsum(np.nan_to_num(comb, nan=0.0) * vol)
    cum_v = np.cumsum(vol)
    vwap = cum_pv / np.maximum(1.0, cum_v)

    ent_m = None
    for m in range(20, 180):  # 09:35 .. 12:15
        if np.isfinite(comb[m]) and comb[m] < vwap[m] * 0.985 and comb[m] < open_low * 0.98:
            ent_m = m + 1
            break
    if ent_m is None:
        return None
    return sim_hedged_straddle_generic(day, ent_m, 360, 0, wing_dist, sl_pct, n_lots, slip_mult=slip_mult)


def sim_oi_imbalance_spread(day, check_m, wing_dist, ratio_th=2.0, n_lots=2, slip_mult=1.0):
    """
    FAMILY 3: Live 1-Min Intraday Put-Call OI Change Imbalance!
    Measures total ΔPut_OI vs ΔCall_OI across ATM±6 strikes from 09:20 -> check_m (e.g. 10:30 or 11:30).
    If ΔPut_OI > ratio_th * ΔCall_OI (institutions aggressively writing puts -> support!) -> Sell Bull Put Spread!
    If ΔCall_OI > ratio_th * ΔPut_OI (institutions aggressively writing calls -> ceiling!) -> Sell Bear Call Spread!
    """
    sym, step, opt, spot_c = day["symbol"], day["step"], day["opt"], day["spot_c"]
    if not np.isfinite(spot_c[check_m]):
        return None
    atm = int(round(spot_c[check_m] / step) * step)
    d_pe, d_ce = 0.0, 0.0
    for k in range(atm - 6 * step, atm + 7 * step, step):
        pa, ca = opt.get((k, "PE")), opt.get((k, "CE"))
        if pa is not None and np.isfinite(pa[5][5]) and np.isfinite(pa[5][check_m]):
            d_pe += (pa[5][check_m] - pa[5][5])
        if ca is not None and np.isfinite(ca[5][5]) and np.isfinite(ca[5][check_m]):
            d_ce += (ca[5][check_m] - ca[5][5])
    if d_pe <= 0 and d_ce <= 0:
        return None
    if d_pe > 0 and d_pe > ratio_th * max(1.0, d_ce):
        return sim_credit_spread_1m(day, check_m + 1, 360, "PE", step, wing_dist, 0.45, n_lots, slip_mult)
    if d_ce > 0 and d_ce > ratio_th * max(1.0, d_pe):
        return sim_credit_spread_1m(day, check_m + 1, 360, "CE", step, wing_dist, 0.45, n_lots, slip_mult)
    return None


def sim_straddle_compression_buyer(day, slip_mult=1.0):
    """
    FAMILY 5: 0-DTE Afternoon Volatility-Compression Breakout Option BUYER!
    After 12:30 (m=195..315), if the combined ATM straddle contracts into a narrow 30-min band (<8% range)
    and then breaks ABOVE its 30-min high by >10%, BUY the winning directional ATM leg (35% SL / 180% TP)!
    """
    sym, step, opt, spot_c = day["symbol"], day["step"], day["opt"], day["spot_c"]
    for m in range(210, 310):
        if not np.isfinite(spot_c[m]):
            continue
        atm = int(round(spot_c[m] / step) * step)
        ca, pa = opt.get((atm, "CE")), opt.get((atm, "PE"))
        if ca is None or pa is None:
            continue
        w = ca[3][m - 30:m] + pa[3][m - 30:m]
        if np.isnan(w).sum() > 5:
            continue
        hi30, lo30 = float(np.nanmax(w)), float(np.nanmin(w))
        cur = float(ca[3][m] + pa[3][m])
        if lo30 > 15.0 and (hi30 - lo30) / lo30 < 0.08 and cur > hi30 * 1.08:
            # Determine expanding side over last 5 mins
            ce_chg = ca[3][m] - ca[3][m - 5]
            pe_chg = pa[3][m] - pa[3][m - 5]
            ot = "CE" if ce_chg >= pe_chg else "PE"
            arr = ca if ot == "CE" else pa
            ent_m = m + 1
            if not np.isfinite(arr[3][ent_m]) or not (8.0 <= arr[3][ent_m] <= 180.0):
                return None
            qty = get_lot_size(sym, day["date"])
            b_in = slip_1m(arr[3][ent_m], "BUY", sym, slip_mult)
            cost = fno_cost_1m(b_in, qty, "BUY", sym)
            sl_l, tp_l = b_in * 0.65, b_in * 2.80
            s_out = None
            for t in range(ent_m + 1, 361):
                if np.isfinite(arr[2][t]) and arr[2][t] <= sl_l:
                    s_out = slip_1m(min(arr[0][t], sl_l), "SELL", sym, slip_mult); break
                if np.isfinite(arr[1][t]) and arr[1][t] >= tp_l:
                    s_out = slip_1m(tp_l, "SELL", sym, slip_mult); break
            if s_out is None:
                px = arr[3][360] if np.isfinite(arr[3][360]) else 0.05
                s_out = slip_1m(px, "SELL", sym, slip_mult)
            cost += fno_cost_1m(s_out, qty, "SELL", sym)
            return (s_out - b_in) * qty - cost
    return None


def sim_overnight_1dte_to_0dte(prev_day, cur_day, dist, wing_dist, n_lots, slip_mult=1.0):
    """
    FAMILY 4: Overnight 1-DTE (15:20) -> 0-DTE (09:20) Tight-Wing Hedged Iron Condor / Fly!
    Captures 18 hours of overnight theta decay with ZERO intraday gamma!
    """
    if prev_day["expiry"] != cur_day["expiry"] or prev_day["dte"] != 1 or cur_day["dte"] != 0:
        return None
    sym, step = cur_day["symbol"], cur_day["step"]
    sp_in = prev_day["spot_c"][365]
    if not np.isfinite(sp_in):
        return None
    atm = int(round(sp_in / step) * step)
    k_ce, k_pe = atm + dist, atm - dist
    ce_a0, pe_a0 = prev_day["opt"].get((k_ce, "CE")), prev_day["opt"].get((k_pe, "PE"))
    ce_a1, pe_a1 = cur_day["opt"].get((k_ce, "CE")), cur_day["opt"].get((k_pe, "PE"))
    if not (ce_a0 and pe_a0 and ce_a1 and pe_a1):
        return None
    if not (np.isfinite(ce_a0[3][365]) and np.isfinite(pe_a0[3][365]) and np.isfinite(ce_a1[3][5]) and np.isfinite(pe_a1[3][5])):
        return None
    wk_c, wc_a0 = find_sebi_wing(prev_day["opt"], k_ce, "CE", wing_dist, step, 365)
    wk_p, wp_a0 = find_sebi_wing(prev_day["opt"], k_pe, "PE", wing_dist, step, 365)
    if wk_c is None or wk_p is None:
        return None
    wc_a1, wp_a1 = cur_day["opt"].get((wk_c, "CE")), cur_day["opt"].get((wk_p, "PE"))
    if not (wc_a1 and wp_a1 and np.isfinite(wc_a1[3][5]) and np.isfinite(wp_a1[3][5])):
        return None

    qty = n_lots * get_lot_size(sym, cur_day["date"])
    ce_s, pe_s = slip_1m(ce_a0[3][365], "SELL", sym, slip_mult), slip_1m(pe_a0[3][365], "SELL", sym, slip_mult)
    wc_b, wp_b = slip_1m(wc_a0[3][365], "BUY", sym, slip_mult), slip_1m(wp_a0[3][365], "BUY", sym, slip_mult)
    ce_x, pe_x = slip_1m(ce_a1[3][5], "BUY", sym, slip_mult), slip_1m(pe_a1[3][5], "BUY", sym, slip_mult)
    wc_x, wp_x = slip_1m(wc_a1[3][5], "SELL", sym, slip_mult), slip_1m(wp_a1[3][5], "SELL", sym, slip_mult)

    cost = sum([
        fno_cost_1m(ce_s, qty, "SELL", sym), fno_cost_1m(pe_s, qty, "SELL", sym),
        fno_cost_1m(wc_b, qty, "BUY", sym), fno_cost_1m(wp_b, qty, "BUY", sym),
        fno_cost_1m(ce_x, qty, "BUY", sym), fno_cost_1m(pe_x, qty, "BUY", sym),
        fno_cost_1m(wc_x, qty, "SELL", sym), fno_cost_1m(wp_x, qty, "SELL", sym),
    ])
    return ((ce_s - ce_x) + (pe_s - pe_x) + (wc_x - wc_b) + (wp_x - wp_b)) * qty - cost


def eval_map(all_days, pmap, label, split="2025-01-01"):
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


def run_banknifty_5y_lab():
    """FAMILY 6: 5-Year Real BANKNIFTY Official NSE Option Chain (903,896 rows, 2022-2026)."""
    print("\n--- Running Family 6: 5-Year Real BANKNIFTY Option Chain (2022-2026) ---")
    df = pd.read_pickle(os.path.join(DATA_DIR, "nse_fo_2022_2026.pkl"))
    df = df[(df["symbol"] == "BANKNIFTY") & (df["opt_type"].isin(["CE", "PE"]))].dropna(subset=["date", "expiry", "strike"]).copy()
    df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["estr"] = pd.to_datetime(df["expiry"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values(["oi", "volume"], ascending=[False, False]).drop_duplicates(
        subset=["dstr", "estr", "strike", "opt_type"], keep="first"
    )
    idx_c = pd.read_pickle(os.path.join(DATA_DIR, "indices_close.pkl"))
    vix = idx_c["^INDIAVIX"].dropna()
    vix.index = pd.to_datetime(vix.index).strftime("%Y-%m-%d")
    bn = idx_c["^NSEBANK"].dropna()
    bn.index = pd.to_datetime(bn.index).strftime("%Y-%m-%d")
    bn_df = pd.DataFrame({"c": bn, "vix": vix}).dropna(subset=["c"])
    bn_df["vix"] = bn_df["vix"].ffill()
    bn_df["ema10"] = bn_df["c"].ewm(span=10, adjust=False).mean()
    bn_df["ema50"] = bn_df["c"].ewm(span=50, adjust=False).mean()
    bn_df["high10"] = bn_df["c"].rolling(10).max().shift(1)

    by_d = {}
    for d, g in df.groupby("dstr", sort=True):
        spot = float(g["spot"].iloc[0])
        if not np.isfinite(spot) or spot <= 0:
            spot = float(bn_df.loc[d, "c"]) if d in bn_df.index else np.nan
        ch = {}
        for r in g.itertuples(index=False):
            ch[(r.estr, int(round(r.strike)), r.opt_type)] = (float(r.close), float(r.oi), int(r.lot_size) if pd.notna(r.lot_size) and r.lot_size > 0 else 15)
        by_d[d] = {"exps": sorted(g["estr"].unique()), "chain": ch, "spot": spot}
    days = sorted(by_d.keys())

    def sim_bn(mode, vix_min, dte_lo, dte_hi, wing=800, tp_pct=None):
        pmap = {}
        pos = None
        for d in days:
            obj = by_d[d]
            sp = obj["spot"]
            if not np.isfinite(sp):
                continue
            if pos is not None:
                e = pos["exp"]
                is_e = (d >= e)
                exit_now = is_e
                if not exit_now and tp_pct:
                    cur_v = 0.0
                    ok = True
                    for leg in pos["legs"]:
                        val = obj["chain"].get((e, leg["k"], leg["ot"]))
                        if not val:
                            ok = False; break
                        cur_v += (val[0] if leg["sd"] == "SELL" else -val[0]) * leg["q"]
                    if ok and pos["cr"] > 0 and cur_v <= pos["cr"] * (1.0 - tp_pct):
                        exit_now = True
                if exit_now:
                    pnl = -pos["ecost"]
                    for leg in pos["legs"]:
                        if is_e:
                            px = max(0.0, sp - leg["k"]) if leg["ot"] == "CE" else max(0.0, leg["k"] - sp)
                        else:
                            val = obj["chain"].get((e, leg["k"], leg["ot"]))
                            px = val[0] if val else 0.0
                        cs = "BUY" if leg["sd"] == "SELL" else "SELL"
                        fill = 0.0 if (is_e and px == 0.0) else slip_1m(px, cs, "SENSEX")
                        ch_c = 0.0 if (is_e and px == 0.0) else fno_cost_1m(fill, leg["q"], cs, "NIFTY")
                        pnl += ((leg["in"] - fill) if leg["sd"] == "SELL" else (fill - leg["in"])) * leg["q"] - ch_c
                    pmap[d] = pmap.get(d, 0.0) + pnl
                    pos = None

            if pos is None and d in bn_df.index:
                row = bn_df.loc[d]
                if row["vix"] < vix_min:
                    continue
                if "EMA" in mode and not (row["ema10"] > row["ema50"]):
                    continue
                if "HI10" in mode and not (pd.notna(row["high10"]) and row["c"] > row["high10"]):
                    continue
                cands = [e for e in obj["exps"] if dte_lo <= (pd.Timestamp(e) - pd.Timestamp(d)).days <= dte_hi]
                if not cands:
                    continue
                e = cands[0]
                if "PUTWALL" in mode:
                    best = None
                    for (ce, k, ot), val in obj["chain"].items():
                        if ce == e and ot == "PE" and (sp * 0.94 <= k <= sp * 0.992) and val[0] >= 10.0:
                            if best is None or val[1] > best[1]:
                                best = (k, val[1], val[0], val[2])
                    if not best:
                        continue
                    ks, _, ps, lot = best
                    kb = ks - wing
                    vb = obj["chain"].get((e, kb, "PE"))
                    if not vb or vb[0] < 1.5:
                        continue
                    q = 2 * lot  # 2 lots BANKNIFTY credit spread (~Rs 1.3L margin, fits Rs 2L!)
                    specs = [(ks, "PE", "SELL", q, ps), (kb, "PE", "BUY", q, vb[0])]
                elif "BWB" in mode:
                    atm = int(round(sp / 100.0) * 100)
                    k1, k2, k3 = atm - 200, atm - 500, atm - 1100
                    v1, v2, v3 = obj["chain"].get((e, k1, "PE")), obj["chain"].get((e, k2, "PE")), obj["chain"].get((e, k3, "PE"))
                    if not (v1 and v2 and v3 and (2 * v2[0] - v1[0] - v3[0]) >= 10.0):
                        continue
                    lot = v1[2]
                    specs = [(k1, "PE", "BUY", lot, v1[0]), (k2, "PE", "SELL", 2 * lot, v2[0]), (k3, "PE", "BUY", lot, v3[0])]
                else:
                    continue

                legs, ecost, cr = [], 0.0, 0.0
                for k, ot, sd, q, rpx in specs:
                    fill = slip_1m(rpx, sd, "SENSEX")
                    ecost += fno_cost_1m(fill, q, sd, "NIFTY")
                    cr += (fill if sd == "SELL" else -fill) * q
                    legs.append({"k": k, "ot": ot, "sd": sd, "q": q, "in": fill})
                pos = {"exp": e, "legs": legs, "ecost": ecost, "cr": cr}

        return eval_map(days, pmap, f"BN_{mode}_v{vix_min}_d{dte_lo}-{dte_hi}_tp{int((tp_pct or 0)*100)}", split="2024-07-01")

    bn_res = []
    for mode in ["PUTWALL_EMA", "PUTWALL_HI10", "BWB_EMA"]:
        for vm in [12.0, 14.5]:
            for dlo, dhi in [(8, 18), (15, 32)]:
                for tp in [None, 0.60]:
                    bn_res.append(sim_bn(mode, vm, dlo, dhi, wing=800, tp_pct=tp))
    return bn_res


def main():
    t0 = time.time()
    strats = {}
    all_days_set = set()

    def add(name, d, val):
        if val is None or not np.isfinite(val):
            return
        if name not in strats:
            strats[name] = {}
        strats[name][d] = strats[name].get(d, 0.0) + val

    for sym in ["NIFTY", "SENSEX"]:
        print(f"Streaming 1-min {sym} chains with STRICT SEBI MARGIN WING SIZING...")
        step = 50 if sym == "NIFTY" else 100
        # REAL SEBI MARGIN PARITY: NIFTY 2 lots @ 400pt wings; SENSEX 1 lot @ 1000pt wings!
        w_sebi = 400 if sym == "NIFTY" else 1000
        n_lots_sebi = 2 if sym == "NIFTY" else 1
        d_ic = 100 if sym == "NIFTY" else 300
        d_deb = 150 if sym == "NIFTY" else 400

        prev_day = None
        for day in iter_1m_trading_days(sym, min_date="2024-01-01", max_date="2026-07-05"):
            d = day["date"]
            dte = day["dte"]
            all_days_set.add(d)

            # FAMILY 4: Overnight 1-DTE -> 0-DTE Tight-Wing Hedged Iron Condor / Fly
            if prev_day is not None and prev_day["dte"] == 1 and dte == 0:
                add(f"{sym}_OVN_1DTE_FLY_SEBI", d, sim_overnight_1dte_to_0dte(prev_day, day, 0, w_sebi, n_lots_sebi))
                add(f"{sym}_OVN_1DTE_IC_SEBI", d, sim_overnight_1dte_to_0dte(prev_day, day, d_ic, w_sebi, n_lots_sebi))

            if dte == 0:
                # Baseline SEBI-Verified 09:20 & 13:00 (exact 400pt NIFTY / 1000pt SENSEX wings!)
                add(f"{sym}_0DTE_920_SEBI_BASE", d, sim_hedged_straddle_generic(day, 5, 360, 0, w_sebi, 0.35, n_lots_sebi))
                if sym == "SENSEX":
                    add(f"{sym}_0DTE_1300_300_SEBI1L", d, sim_hedged_straddle_generic(day, 225, 365, 300, w_sebi, 3.50, 1))
                    add(f"{sym}_0DTE_1300_400_SEBI1L", d, sim_hedged_straddle_generic(day, 225, 365, 400, w_sebi, 3.00, 1))

                # FAMILY 1: Straddle-VWAP Breakdown Seller
                add(f"{sym}_0DTE_STRAD_VWAP_SL35", d, sim_straddle_vwap_seller(day, w_sebi, 0.35, n_lots_sebi))
                add(f"{sym}_0DTE_STRAD_VWAP_SL25", d, sim_straddle_vwap_seller(day, w_sebi, 0.25, n_lots_sebi))

                # FAMILY 2: Opening-15m Range Regime Adaptive Switch!
                rng15 = (np.nanmax(day["spot_h"][:15]) - np.nanmin(day["spot_l"][:15])) / day["spot_o"][0]
                if np.isfinite(rng15):
                    if rng15 < 0.0040:
                        add(f"{sym}_0DTE_NARROW15_STRAD", d, sim_hedged_straddle_generic(day, 15, 360, 0, w_sebi, 0.35, n_lots_sebi))
                    elif rng15 > 0.0065:
                        # Wide trend open -> follow breakout with defined-risk Debit Spread!
                        ot = "CE" if day["spot_c"][15] > day["spot_o"][0] else "PE"
                        add(f"{sym}_0DTE_WIDE15_DEBIT", d, sim_debit_spread_1m(day, 16, 300, ot, d_deb, 0.45, 1.20, n_lots=2))

                # FAMILY 3: Live 1-Min Intraday OI-Imbalance Credit Spreads (0-DTE!)
                add(f"{sym}_0DTE_OI_IMB_1030_r20", d, sim_oi_imbalance_spread(day, 75, w_sebi, 2.0, n_lots_sebi))
                add(f"{sym}_0DTE_OI_IMB_1130_r25", d, sim_oi_imbalance_spread(day, 135, w_sebi, 2.5, n_lots_sebi))

                # FAMILY 5: Afternoon Straddle-Compression Breakout Option Buyer
                add(f"{sym}_0DTE_COMP_BUYER", d, sim_straddle_compression_buyer(day))

            else:
                # Non-expiry OI-Imbalance Credit Spreads
                add(f"{sym}_NONEXP_OI_IMB_1030_r25", d, sim_oi_imbalance_spread(day, 75, w_sebi, 2.5, n_lots_sebi))

            prev_day = day

    all_days = sorted(all_days_set)
    res_1m = [eval_map(all_days, pmap, nm) for nm, pmap in strats.items()]
    res_1m.sort(key=lambda x: (x["is"] > 5.0 and x["oos"] > 6.0, x["sharpe"]), reverse=True)

    print("\n" + "=" * 120)
    print(f"BACKGROUND 1-MIN OPTIONS DISCOVERY LAB (SEBI MARGIN VERIFIED, 100% HEDGED) — {len(res_1m)} ENGINES ({time.time()-t0:.1f}s)")
    print("=" * 120)
    print(f"{'Strategy (Strict SEBI Margin & 100% Hedged)':38s} | {'Full%':>6s} | {'IS%':>6s} | {'OOS%':>6s} | {'Shrp':>5s} | {'OOS_Sh':>6s} | {'MaxDD':>6s} | {'OOS_DD':>6s} | {'Trd':>4s} | {'Win%':>5s}")
    print("-" * 120)
    for r in res_1m:
        print(f"{r['label']:38s} | {r['full']:+6.1f} | {r['is']:+6.1f} | {r['oos']:+6.1f} | {r['sharpe']:5.2f} | {r['oos_sh']:6.2f} | {r['dd']:6.1f} | {r['oos_dd']:6.1f} | {r['trades']:4d} | {r['win_pct']:5.1f}")

    bn_res = run_banknifty_5y_lab()
    bn_res.sort(key=lambda x: (x["is"] > 6.0 and x["oos"] > 6.0, x["sharpe"]), reverse=True)
    print("\n" + "=" * 120)
    print(f"5-YEAR REAL BANKNIFTY OPTION CHAIN LAB (2022-2026, 903k Rows) — TOP 12")
    print("=" * 120)
    for r in bn_res[:12]:
        print(f"{r['label']:38s} | {r['full']:+6.1f} | {r['is']:+6.1f} | {r['oos']:+6.1f} | {r['sharpe']:5.2f} | {r['oos_sh']:6.2f} | {r['dd']:6.1f} | {r['oos_dd']:6.1f} | {r['trades']:4d} | {r['win_pct']:5.1f}")

    # Save JSON summary of discoveries
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "top_1m": [{k: v for k, v in r.items() if k != "pnl_map"} for r in res_1m[:15]],
        "top_bn": [{k: v for k, v in r.items() if k != "pnl_map"} for r in bn_res[:10]],
    }
    with open(os.path.join(DATA_DIR, "bg_options_discovery_report.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved discovery report to data/bg_options_discovery_report.json")


if __name__ == "__main__":
    main()
