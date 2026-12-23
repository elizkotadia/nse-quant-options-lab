"""
test_real_chain_stack.py
------------------------
Final clean audit combining the 3 REAL NSE Option-Chain discoveries:
  - Exact Put-Wall Strike Placement (R1)
  - Rich Real 25D Put IV Skew > 2.0 (R2)
  - Real IV Term-Structure Inversion > 0.5 (R6)

AND verifies the REAL Single-Ledger SEBI 50:50 Triple-Engine Stack
(65% Quiet-Accumulation Equities + 35% LiquidBees + 100% REAL NSE Bhavcopy
Option-Chain Trades — ZERO Black-Scholes anywhere!) across 2022-2026.
"""

import os
import math
import numpy as np
import pandas as pd

from option_chain_lab import (
    FO_PKL, FEAT_NIFTY_PKL, RealOptionChainDB,
    run_real_option_backtest, calc_metrics, INITIAL_CAP, OOS_SPLIT,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


def make_bp_putwall(dt, row, db, width=500.0, tp=0.55, sl=2.2):
    exp = db.pick_expiry(dt, 7, 15)
    if exp is None:
        return None
    target = (
        row["put_wall"]
        if (pd.notna(row["put_wall_dist"]) and 0.8 <= row["put_wall_dist"] <= 3.2)
        else row["spot"] * 0.980
    )
    sk = db.nearest_liquid_strike(dt, exp, target, "PE")
    if sk is None:
        return None
    lk = db.nearest_liquid_strike(dt, exp, sk - width, "PE")
    if lk is None or lk >= sk:
        return None
    return {
        "expiry": exp,
        "legs": [(sk, "PE", "SELL", 1), (lk, "PE", "BUY", 1)],
        "margin_per_lot": max(50_000.0, (sk - lk) * 75),
        "width": sk - lk,
        "tp_pct": tp,
        "sl_mult": sl,
        "exit_dte": 1,
    }


def main():
    fo = pd.read_pickle(FO_PKL)
    feat_n = pd.read_pickle(FEAT_NIFTY_PKL)
    db_n = RealOptionChainDB(fo, "NIFTY")

    # 4 clean, non-overfit combinations of our 3 proven signals
    def c1_putwall_vix145(dt, row, db):
        if pd.isna(row["ema50"]) or pd.isna(row["vix"]): return None
        if not (row["ema10"] > row["ema50"] and row["vix"] >= 14.5): return None
        return make_bp_putwall(dt, row, db)

    def c2_putwall_skew_vix14(dt, row, db):
        if pd.isna(row["ema50"]) or pd.isna(row["vix"]) or pd.isna(row["iv_skew"]): return None
        if not (row["ema10"] > row["ema50"] and row["vix"] >= 14.0 and row["iv_skew"] > 2.0): return None
        return make_bp_putwall(dt, row, db)

    def c3_putwall_terminv(dt, row, db):
        if pd.isna(row["ema50"]) or pd.isna(row["iv_term_slope"]): return None
        if not (row["spot"] > row["ema50"] and row["iv_term_slope"] > 0.5): return None
        return make_bp_putwall(dt, row, db)

    def c4_putwall_vix_or_terminv(dt, row, db):
        """Enter Put-Wall Bull Put in Uptrend whenever EITHER VIX>=14.5 OR Real Term-Structure Inverted (>0.5)."""
        if pd.isna(row["ema50"]): return None
        if not (row["ema10"] > row["ema50"]): return None
        cond_vix = pd.notna(row["vix"]) and row["vix"] >= 14.5
        cond_ti = pd.notna(row["iv_term_slope"]) and row["iv_term_slope"] > 0.5
        if not (cond_vix or cond_ti): return None
        return make_bp_putwall(dt, row, db)

    combos = [
        ("C1_PutWall_VIX14.5", c1_putwall_vix145),
        ("C2_PutWall_RichSkew_VIX14", c2_putwall_skew_vix14),
        ("C3_PutWall_TermInv", c3_putwall_terminv),
        ("C4_PutWall_VIX_OR_TermInv", c4_putwall_vix_or_terminv),
    ]

    print("=" * 124)
    print("REAL NSE OPTION-CHAIN FINALISTS (2022-2026 | 100% REAL BHAVCOPY PRICES, COSTS, 30% TAX)")
    print("=" * 124)
    print(f"{'Strategy':<27} | {'Full%':>7} | {'IS%':>7} | {'OOS%':>7} | {'Shrp':>5} | {'DD%':>6} | {'Trd':>3} | {'Win':>4} | {'2xSlp':>7} | {'T+1%':>7} | {'75Lot':>7}")
    print("-" * 124)

    saved_res = {}
    for name, fn in combos:
        r = run_real_option_backtest(db_n, feat_n, fn, name, slip_mult=1.0)
        r2 = run_real_option_backtest(db_n, feat_n, fn, name, slip_mult=2.0)
        rt1 = run_real_option_backtest(db_n, feat_n, fn, name, slip_mult=1.0, entry_delay_1d=True)
        r75 = run_real_option_backtest(db_n, feat_n, fn, name, slip_mult=1.0, use_fixed_current_lot=True)
        saved_res[name] = (r, r2, rt1, r75)
        print(
            f"{name:<27} | {r['full_cagr']:>+6.2f}% | {r['is_cagr']:>+6.2f}% | {r['oos_cagr']:>+6.2f}% | "
            f"{r['sharpe']:>5.2f} | {r['max_dd']:>+5.1f}% | {r['trades']:>3} | {r['win_rate']:>3.0f}% | "
            f"{r2['full_cagr']:>+6.2f}% | {rt1['full_cagr']:>+6.2f}% | {r75['full_cagr']:>+6.2f}%"
        )

    # Now compute the EXACT REAL-PRICE COMBINED PLEDGED STACK (2022-2026):
    # Re-use Quiet-Accumulation 63d daily equity curve from ohlc_inventions / test_quiet_accum_audit
    try:
        from alpha_research import load_250
        from ohlc_inventions import run_factor_portfolio
        from test_quiet_accum_audit import make_quiet_accum
        c, o, v, equities = load_250()
        h = pd.read_pickle(os.path.join(DATA_DIR, "high_250.pkl")).reindex(index=c.index, columns=c.columns)
        l = pd.read_pickle(os.path.join(DATA_DIR, "low_250.pkl")).reindex(index=c.index, columns=c.columns)
        qa_scores = make_quiet_accum(c[equities], h[equities], l[equities], v[equities], lb=63)
        qa_eq, _ = run_factor_portfolio(
            "QA63", qa_scores, c, o, v, equities,
            top_n=5, exit_rank=15, rebal_freq="2W", daily_breadth_shield=True
        )
        qa_eq = qa_eq[qa_eq.index >= pd.Timestamp("2022-01-03")]
        qa_ret = qa_eq.pct_change().fillna(0.0)

        print("\n" + "=" * 100)
        print("REAL-PRICE PLEDGED STACK AUDIT (2022-2026): 65% QA-63 Equities + 35% LiquidBees + REAL NSE Options")
        print("  (Options P&L scaled by 70% collateral capacity after 12.5% equity haircut & SEBI 50:50 rule)")
        print("=" * 100)
        qa_m = calc_metrics(qa_eq)
        print(f"Standalone 100% QA-63 Equities (2022-2026)  | Full: {qa_m['cagr']:>+6.2f}% | Shrp: {qa_m['sharpe']:>4.2f} | MaxDD: {qa_m['max_dd']:>+5.1f}%")

        for name in ["C1_PutWall_VIX14.5", "C2_PutWall_RichSkew_VIX14", "C4_PutWall_VIX_OR_TermInv"]:
            opt_eq = saved_res[name][0]["eq"]
            opt_eq_2x = saved_res[name][1]["eq"]
            common = qa_ret.index.intersection(opt_eq.index)
            # Excess return of options over the 5.5% LiquidBees already included inside opt_eq
            opt_excess = opt_eq.reindex(common).pct_change().fillna(0.0) - (0.055 / 252.0)
            opt_excess_2x = opt_eq_2x.reindex(common).pct_change().fillna(0.0) - (0.055 / 252.0)
            # 65% QA-63 + 35% LiquidBees (5.5% post-tax ~3.85%) + 70% pledged real options overlay
            base_ret = 0.65 * qa_ret.reindex(common) + 0.35 * (0.0385 / 252.0)
            comb_ret = base_ret + 0.70 * opt_excess
            comb_ret_2x = base_ret + 0.70 * opt_excess_2x
            comb_eq = INITIAL_CAP * (1.0 + comb_ret).cumprod()
            comb_eq_2x = INITIAL_CAP * (1.0 + comb_ret_2x).cumprod()
            cm = calc_metrics(comb_eq)
            cm_is = calc_metrics(comb_eq[comb_eq.index < OOS_SPLIT])
            cm_oos = calc_metrics(comb_eq[comb_eq.index >= OOS_SPLIT])
            cm_2x = calc_metrics(comb_eq_2x)
            print(
                f"65% QA-63 + 35% Liq + {name:<25} | Full: {cm['cagr']:>+6.2f}% (IS {cm_is['cagr']:>+5.1f}% / OOS {cm_oos['cagr']:>+5.1f}%) | "
                f"Shrp: {cm['sharpe']:>4.2f} | DD: {cm['max_dd']:>+5.1f}% | 2xSlip: {cm_2x['cagr']:>+5.1f}%"
            )
    except Exception as e:
        print(f"Note: Pledged stack check skipped ({e})")


if __name__ == "__main__":
    main()
