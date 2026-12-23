"""
deep_hunt_synpanic_and_0dte.py
------------------------------
1. Forensic Trade-Level Inspection of `A1_SynPanic` in Blind OOS (2025-2026) at
   Delay 1, Delay 2, and Delay 3 minutes (prints exact real trades: date, time,
   spot, basis shock, strike, entry price, exit price, PnL — 100% transparent!).
2. Explores expanded strictly-causal Delay-1 Synthetic-Basis variants:
   - Put-Panic vs Call-Panic vs Both-Sides
   - Rolling 30-min baseline vs Morning 09:15-09:30 baseline
   - Multi-trigger per day (up to 3 non-overlapping 30m windows)
   - Hold windows: 15m, 30m, 45m, 60m
3. Tests causal Risk Guards on SENSEX `13:00 OTM3 Deep-Wing` (wide 300% SL / 250% SL /
   Tight 500pt Iron Condor wing vs 1200pt deep wing / Skipping >1.2% trend-day mornings!)
   to slash Max DD from -39% down to < -20% while keeping +40% to +70% CAGR!
"""

import os
import math
import time
import numpy as np
import pandas as pd

from intraday_1m_engine import (
    iter_1m_trading_days, get_lot_size, fno_cost_1m, slip_1m, nearest_atm,
)
from intraday_1m_prop_lab import compound_integer_lots
from audit_and_scale_1m_winners import sim_0dte_deep_wing, find_deep_cheap_wing

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


def sim_syn_panic_advanced(
    day, thresh: float, hold_mins: int, sl_pct: float, slip_mult: float, lot_sz: int,
    delay_bars: int = 1, side_mode: str = "put", baseline_mode: str = "morning",
    max_trades_day: int = 1, use_deep_wing: bool = False, log_trades: list = None,
):
    """
    Strictly causal Delay-`delay_bars` Synthetic-Basis Panic Harvester.
    side_mode: 'put' (sell PE on basis drop), 'call' (sell CE on basis spike), 'both'
    baseline_mode: 'morning' (median 09:15-09:30) or 'rolling30' (median [m-35 : m-5])
    """
    sym, step, opt, sc = day["symbol"], day["step"], day["opt"], day["spot_c"]
    atm0 = nearest_atm(sc[5], step)
    a_ce0, a_pe0 = opt.get((atm0, "CE")), opt.get((atm0, "PE"))
    if a_ce0 is None or a_pe0 is None:
        return None, None
    syn = atm0 + a_ce0[3] - a_pe0[3]
    basis = syn - sc
    if np.isnan(basis[0:15]).all():
        return None, None
    b_morn = float(np.nanmedian(basis[0:15]))

    total_pnl = 0.0
    n_done = 0
    next_allowed_m = 20 if baseline_mode == "morning" else 40
    margin_lot = 58_000.0 if use_deep_wing else 115_000.0

    m = next_allowed_m
    while m < 315 and n_done < max_trades_day:
        if np.isnan(basis[m]):
            m += 1
            continue
        if baseline_mode == "morning":
            ref_b = b_morn
        else:
            win = basis[m - 35 : m - 5]
            if np.isnan(win).all():
                m += 1
                continue
            ref_b = float(np.nanmedian(win))

        diff = basis[m] - ref_b
        trig_ot = None
        if side_mode in ("put", "both") and diff < -thresh:
            trig_ot = "PE"
        elif side_mode in ("call", "both") and diff > thresh:
            trig_ot = "CE"

        if trig_ot is None:
            m += 1
            continue

        m_exec = m + delay_bars
        if m_exec >= 340:
            break
        sk = nearest_atm(sc[m_exec], step)
        a_s = opt.get((sk, trig_ot))
        if a_s is None or np.isnan(a_s[3][m_exec]) or a_s[3][m_exec] < 4.0:
            m += 5
            continue

        m_end = min(360, m_exec + hold_mins)
        raw_in = a_s[3][m_exec]
        se = slip_1m(raw_in, "SELL", sym, slip_mult)
        t_pnl = -fno_cost_1m(se, lot_sz, "SELL", sym)

        if use_deep_wing:
            min_d = 450 if sym == "NIFTY" else 1200
            wk, a_w = find_deep_cheap_wing(opt, sk, trig_ot, m_exec, step, max_px=5.0 if sym == "NIFTY" else 15.0, min_dist=min_d)
            if a_w is not None:
                ew = slip_1m(a_w[3][m_exec], "BUY", sym, slip_mult)
                xw = slip_1m(a_w[3][m_end], "SELL", sym, slip_mult) if not np.isnan(a_w[3][m_end]) else 0.0
                t_pnl += (xw - ew) * lot_sz - fno_cost_1m(ew, lot_sz, "BUY", sym) - fno_cost_1m(xw, lot_sz, "SELL", sym)

        sl_px = raw_in * (1.0 + sl_pct)
        exit_m = m_end
        hit_sl = False
        for t in range(m_exec + 1, m_end + 1):
            if a_s[1][t] >= sl_px:
                exit_m = t
                hit_sl = True
                break

        sx_raw = min(max(a_s[0][exit_m], sl_px) * (1.0 + 0.015 * slip_mult), a_s[1][exit_m] * 1.01) if hit_sl else a_s[3][exit_m]
        sx = slip_1m(sx_raw, "BUY", sym, slip_mult)
        t_pnl += (se - sx) * lot_sz - fno_cost_1m(sx, lot_sz, "BUY", sym)

        if log_trades is not None and day["date"] >= "2025-01-01" and len(log_trades) < 15:
            hh_m, mm_m = divmod(9 * 60 + 15 + m_exec, 60)
            hh_x, mm_x = divmod(9 * 60 + 15 + exit_m, 60)
            log_trades.append(
                f"  {day['date']} {hh_m:02d}:{mm_m:02d}->{hh_x:02d}:{mm_x:02d} | {sym} {sk}{trig_ot} | "
                f"BasisDiff={diff:>+5.1f} | Spot {sc[m_exec]:.0f}->{sc[exit_m]:.0f} | "
                f"Opt {raw_in:.1f}->{sx_raw:.1f} ({'SL' if hit_sl else 'TIME'}) | Net1Lot: ₹{t_pnl:>+7,.0f}"
            )

        total_pnl += t_pnl
        n_done += 1
        m = exit_m + 15  # 15-min cooldown before any next trigger

    if n_done == 0:
        return None, None
    return total_pnl, margin_lot


def main():
    t0 = time.time()
    sample_oos_logs = []

    # 1. NIFTY SynPanic Deep Exploration (strictly Delay >= 1!)
    n_r1, n_r2, n_rc = {}, {}, {}
    for day in iter_1m_trading_days("NIFTY", "2023-07-01", "2026-07-05"):
        dstr = day["date"]
        lh = get_lot_size("NIFTY", dstr, False)
        lc = get_lot_size("NIFTY", dstr, True)

        def ev_n(sm, lsz, do_log=False):
            lg = sample_oos_logs if do_log else None
            return {
                "SP_Put_D1_Th25_30m_1x":      (*sim_syn_panic_advanced(day, 25, 30, 0.40, sm, lsz, 1, "put", "morning", 1, False, lg), False),
                "SP_Put_D3_Th25_30m_1x":      (*sim_syn_panic_advanced(day, 25, 30, 0.40, sm, lsz, 3, "put", "morning", 1, False), False),
                "SP_Put_D1_Th20_30m_3x":      (*sim_syn_panic_advanced(day, 20, 30, 0.40, sm, lsz, 1, "put", "morning", 3, False), False),
                "SP_Put_D1_Th25_30m_3x":      (*sim_syn_panic_advanced(day, 25, 30, 0.40, sm, lsz, 1, "put", "morning", 3, False), False),
                "SP_Put_D1_Th25_45m_2x":      (*sim_syn_panic_advanced(day, 25, 45, 0.40, sm, lsz, 1, "put", "morning", 2, False), False),
                "SP_Put_D1_Roll30_Th20_3x":   (*sim_syn_panic_advanced(day, 20, 30, 0.40, sm, lsz, 1, "put", "rolling30", 3, False), False),
                "SP_Call_D1_Th25_30m_1x":     (*sim_syn_panic_advanced(day, 25, 30, 0.40, sm, lsz, 1, "call", "morning", 1, False), False),
                "SP_Both_D1_Th25_30m_3x":     (*sim_syn_panic_advanced(day, 25, 30, 0.40, sm, lsz, 1, "both", "morning", 3, False), False),
                "SP_Both_D1_Roll30_Th20_3x":  (*sim_syn_panic_advanced(day, 20, 30, 0.40, sm, lsz, 1, "both", "rolling30", 3, False), False),
                "SP_Put_D1_Th25_3x_DeepWg":   (*sim_syn_panic_advanced(day, 25, 30, 0.40, sm, lsz, 1, "put", "morning", 3, True), False),
                "SP_Both_D1_Th25_3x_DeepWg":  (*sim_syn_panic_advanced(day, 25, 30, 0.40, sm, lsz, 1, "both", "morning", 3, True), False),
            }

        d1, d2, dc = ev_n(1.0, lh, do_log=True), ev_n(2.0, lh), ev_n(1.0, lc)
        for k in d1:
            n_r1.setdefault(k, []).append((dstr, *d1[k]))
            n_r2.setdefault(k, []).append((dstr, *d2[k]))
            n_rc.setdefault(k, []).append((dstr, *dc[k]))

    print("\n=== FORENSIC AUDIT: FIRST 15 REAL BLIND-OOS TRADES (2025-2026) OF NIFTY SynPanic (Delay 1 Min) ===")
    for line in sample_oos_logs:
        print(line)

    hdr = f"{'NIFTY SynPanic Variants (Strict Delay>=1)':<41} | {'Mo%':>6} | {'Full%':>8} | {'IS%':>7} | {'OOS%':>7} | {'Shrp':>5} | {'MaxDD':>7} | {'Trd':>3} | {'Win':>4} | {'2xSlip%':>8} | {'CurLot%':>8}"
    print("\n" + "=" * len(hdr)); print(hdr); print("-" * len(hdr))
    for k in n_r1:
        s1 = compound_integer_lots(k, n_r1[k], "2025-01-01")
        s2 = compound_integer_lots(k, n_r2[k], "2025-01-01")
        sc_ = compound_integer_lots(k, n_rc[k], "2025-01-01")
        print(
            f"{k:<41} | {s1['mo']:>+5.2f}% | {s1['full']:>+7.2f}% | {s1['is']:>+6.1f}% | {s1['oos']:>+6.1f}% | "
            f"{s1['sharpe']:>5.2f} | {s1['dd']:>+6.1f}% | {s1['trades']:>3} | {s1['win']:>3.0f}% | "
            f"{s2['full']:>+7.2f}% | {sc_['full']:>+7.2f}%"
        )

    # 2. SENSEX 0-DTE Tail-Risk Guard & AM+PM Relay Optimization (slashing -39% DD while keeping high CAGR!)
    s_r1, s_r2, s_rc = {}, {}, {}
    for day in iter_1m_trading_days("SENSEX", "2024-01-01", "2026-07-05"):
        dstr, dte = day["date"], day["dte"]
        lh = get_lot_size("SENSEX", dstr, False)
        lc = get_lot_size("SENSEX", dstr, True)
        sc = day["spot_c"]
        # Strictly causal morning move 09:15 -> 12:59 (known BEFORE 13:00 entry!)
        morn_move_pct = abs(sc[224] / sc[0] - 1.0) * 100.0 if (sc[0] > 0 and not np.isnan(sc[224])) else 0.0
        morn_range_pct = (np.nanmax(day["spot_h"][:225]) - np.nanmin(day["spot_l"][:225])) / sc[0] * 100.0 if sc[0] > 0 else 0.0

        def ev_s(sm, lsz):
            out = {}
            if dte == 0:
                out["SX_1300_OTM3_DeepWg_NoSL"]        = (*sim_0dte_deep_wing(day, 225, 365, 300, None, sm, lsz, True, 4.0, 60_000.0), False)
                out["SX_1300_OTM3_DeepWg_250SL"]       = (*sim_0dte_deep_wing(day, 225, 365, 300, 2.50, sm, lsz, True, 4.0, 60_000.0), False)
                out["SX_1300_OTM3_DeepWg_350SL"]       = (*sim_0dte_deep_wing(day, 225, 365, 300, 3.50, sm, lsz, True, 4.0, 60_000.0), False)
                out["SX_1300_OTM3_SkipBigTrend1.2%"]   = (*sim_0dte_deep_wing(day, 225, 365, 300, None, sm, lsz, True, 4.0, 60_000.0), False) if morn_move_pct < 1.2 else (None, None, False)
                out["SX_1300_OTM3_SkipWildRng1.5%"]    = (*sim_0dte_deep_wing(day, 225, 365, 300, None, sm, lsz, True, 4.0, 60_000.0), False) if morn_range_pct < 1.5 else (None, None, False)
                out["SX_1300_OTM4_DeepWg_NoSL"]        = (*sim_0dte_deep_wing(day, 225, 365, 400, None, sm, lsz, True, 4.0, 60_000.0), False)
                # SENSEX AM+PM Relay: 09:30->12:55 ATM Straddle 40% SL + 13:00->15:20 OTM3 NoSL!
                p_am, _ = sim_0dte_deep_wing(day, 15, 220, 0, 0.40, sm, lsz, True, 5.0, 78_000.0)
                p_pm, _ = sim_0dte_deep_wing(day, 225, 365, 300, None, sm, lsz, True, 4.0, 78_000.0)
                if p_am is not None and p_pm is not None:
                    out["SX_2Stage_930Strad_1300OTM3NoSL"] = (p_am + p_pm, 78_000.0, False)
                else:
                    out["SX_2Stage_930Strad_1300OTM3NoSL"] = (p_pm, 78_000.0, False) if p_pm is not None else (None, None, False)
            else:
                for k_e in [
                    "SX_1300_OTM3_DeepWg_NoSL", "SX_1300_OTM3_DeepWg_250SL", "SX_1300_OTM3_DeepWg_350SL",
                    "SX_1300_OTM3_SkipBigTrend1.2%", "SX_1300_OTM3_SkipWildRng1.5%",
                    "SX_1300_OTM4_DeepWg_NoSL", "SX_2Stage_930Strad_1300OTM3NoSL",
                ]:
                    out[k_e] = (None, None, False)
            return out

        d1, d2, dc = ev_s(1.0, lh), ev_s(2.0, lh), ev_s(1.0, lc)
        for k in d1:
            s_r1.setdefault(k, []).append((dstr, *d1[k]))
            s_r2.setdefault(k, []).append((dstr, *d2[k]))
            s_rc.setdefault(k, []).append((dstr, *dc[k]))

    hdr2 = f"{'SENSEX 0-DTE Tail-Guard & AM+PM Relay':<41} | {'Mo%':>6} | {'Full%':>8} | {'IS%':>7} | {'OOS%':>7} | {'Shrp':>5} | {'MaxDD':>7} | {'Trd':>3} | {'Win':>4} | {'2xSlip%':>8} | {'CurLot%':>8}"
    print("\n" + "=" * len(hdr2)); print(hdr2); print("-" * len(hdr2))
    for k in s_r1:
        s1 = compound_integer_lots(k, s_r1[k], "2025-01-01")
        s2 = compound_integer_lots(k, s_r2[k], "2025-01-01")
        sc_ = compound_integer_lots(k, s_rc[k], "2025-01-01")
        print(
            f"{k:<41} | {s1['mo']:>+5.2f}% | {s1['full']:>+7.2f}% | {s1['is']:>+6.1f}% | {s1['oos']:>+6.1f}% | "
            f"{s1['sharpe']:>5.2f} | {s1['dd']:>+6.1f}% | {s1['trades']:>3} | {s1['win']:>3.0f}% | "
            f"{s2['full']:>+7.2f}% | {sc_['full']:>+7.2f}%"
        )

    pd.to_pickle({"NIFTY_SP": (n_r1, n_r2, n_rc), "SENSEX_0DTE": (s_r1, s_r2, s_rc)}, os.path.join(DATA_DIR, "deep_hunt_1m.pkl"))
    print(f"\nDone in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
