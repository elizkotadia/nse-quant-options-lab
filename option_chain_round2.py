"""
option_chain_round2.py
----------------------
Round 2 Real NSE Option-Chain Strategy Hunt (2022-2026, 2.26M real Bhavcopy rows).
Exploits ONLY the 4 signals proven statistically significant in Part 0:
  1. Rich Put Skew (25D Put IV - 25D Call IV > 2.5, t=+2.70)
  2. OI Wall Asymmetry (Put Wall OI > Call Wall OI, t=+2.19)
  3. IV Term-Structure Inversion (Near IV > Far IV, t=+1.99)
  4. High PCR Momentum (PCR OI > 1.15-1.25 = Put writers defending floor, t=+1.86)
  5. VIX >= 14-15 / Real VRP > 1.5% (so credit collected actually pays for tail risk!)

Tests ALL 4 payoff geometries on 100% REAL NSE prices:
  - Bull Put Credit Spreads (strictly filtered by real Option-Chain regime)
  - Bull Call Debit Spreads (fixed risk, uncapped vs gap-down blowups)
  - Skew-Funded Bullish Risk-Reversals (Sell OTM Put Spread -> Buy OTM Call Spread!)
  - Multi-Signal High-Conviction Option-Chain Composite

Every winner is audited on:
  - Full 2022-2026 | IS (2022 - Jun 2024) | Blind OOS (Jul 2024 - Dec 2026)
  - 2x Harsh Slippage | Strict T+1 Delayed Entry | Fixed 75-Lot (2026 regime)
"""

import os
import math
import time
import numpy as np
import pandas as pd

from option_chain_lab import (
    FO_PKL, FEAT_NIFTY_PKL, RealOptionChainDB,
    run_real_option_backtest, INITIAL_CAP, OOS_SPLIT,
)


def build_round2_strategies():
    strats = []

    def make_bp(dt, db, spot, min_dte, max_dte, short_k, width=500.0, tp=0.55, sl=2.2, exit_dte=1):
        exp = db.pick_expiry(dt, min_dte, max_dte)
        if exp is None:
            return None
        sk = db.nearest_liquid_strike(dt, exp, short_k, "PE")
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
            "exit_dte": exit_dte,
        }

    def make_bull_call_debit(dt, db, spot, min_dte, max_dte, long_k, width=400.0, risk_pct=0.06, tp=0.70, sl=0.50, exit_dte=1):
        exp = db.pick_expiry(dt, min_dte, max_dte)
        if exp is None:
            return None
        lk = db.nearest_liquid_strike(dt, exp, long_k, "CE")
        if lk is None:
            return None
        sk = db.nearest_liquid_strike(dt, exp, lk + width, "CE")
        if sk is None or sk <= lk:
            return None
        return {
            "expiry": exp,
            "legs": [(lk, "CE", "BUY", 1), (sk, "CE", "SELL", 1)],
            "margin_per_lot": 0.0,
            "is_debit": True,
            "risk_pct": risk_pct,
            "tp_pct": tp,
            "sl_mult": sl,
            "exit_dte": exit_dte,
        }

    # --- GROUP 1: HIGH-CONVICTION OPTION-CHAIN BULL PUT SPREADS ---

    # R1: Plan C (EMA10>50 & VIX>=15) + Real Put-Wall Strike Placement
    def r1_planc_putwall(dt, row, db):
        if pd.isna(row["ema50"]) or pd.isna(row["vix"]):
            return None
        if not (row["ema10"] > row["ema50"] and row["vix"] >= 14.5):
            return None
        target = row["put_wall"] if (pd.notna(row["put_wall_dist"]) and 0.8 <= row["put_wall_dist"] <= 3.2) else row["spot"] * 0.980
        return make_bp(dt, db, row["spot"], 7, 15, target, width=500.0, tp=0.55, sl=2.2)

    # R2: Rich Put Skew (>2.5) + VIX >= 14 + Uptrend (EMA10>50)
    def r2_skew_vix_bp(dt, row, db):
        if pd.isna(row["iv_skew"]) or pd.isna(row["vix"]) or pd.isna(row["ema50"]):
            return None
        if not (row["ema10"] > row["ema50"] and row["vix"] >= 14.0 and row["iv_skew"] > 2.5):
            return None
        return make_bp(dt, db, row["spot"], 7, 15, row["spot"] * 0.980, width=500.0, tp=0.55, sl=2.2)

    # R3: High PCR Momentum (>1.10) + Put Wall > Call Wall (Wall Asym > 0) + VIX >= 13.5
    def r3_pcr_wall_momentum_bp(dt, row, db):
        if pd.isna(row["pcr_oi_near"]) or pd.isna(row["wall_asym"]) or pd.isna(row["vix"]):
            return None
        if not (row["pcr_oi_near"] > 1.10 and row["wall_asym"] > 0 and row["vix"] >= 13.5):
            return None
        return make_bp(dt, db, row["spot"], 7, 15, row["spot"] * 0.980, width=500.0, tp=0.55, sl=2.2)

    # R4: Real VRP > 2.0% + VIX >= 14 + Uptrend (EMA10>50)
    def r4_vrp_vix_bp(dt, row, db):
        if pd.isna(row["vrp_real"]) or pd.isna(row["vix"]) or pd.isna(row["ema50"]):
            return None
        if not (row["ema10"] > row["ema50"] and row["vix"] >= 14.0 and row["vrp_real"] > 2.0):
            return None
        return make_bp(dt, db, row["spot"], 7, 15, row["spot"] * 0.980, width=500.0, tp=0.55, sl=2.2)

    # R5: Real VRP > 2.0% + Rich Put Skew > 2.0 + Spot > EMA50 (Pure Option-Chain Vol Edge!)
    def r5_vrp_skew_bp(dt, row, db):
        if pd.isna(row["vrp_real"]) or pd.isna(row["iv_skew"]) or pd.isna(row["ema50"]):
            return None
        if not (row["spot"] > row["ema50"] and row["vrp_real"] > 2.0 and row["iv_skew"] > 2.0):
            return None
        return make_bp(dt, db, row["spot"], 7, 15, row["spot"] * 0.980, width=500.0, tp=0.55, sl=2.2)

    # R6: Term Inversion (>0.5) + Spot > EMA50 (Event/Panic Vol Crush in Uptrend)
    def r6_terminv_uptrend_bp(dt, row, db):
        if pd.isna(row["iv_term_slope"]) or pd.isna(row["ema50"]):
            return None
        if not (row["spot"] > row["ema50"] and row["iv_term_slope"] > 0.5):
            return None
        return make_bp(dt, db, row["spot"], 7, 15, row["spot"] * 0.975, width=500.0, tp=0.55, sl=2.2)

    # R7: Tighter 300pt Hedge Bull Put (higher capital efficiency on Rs 2L!) with VIX>=15 & EMA10>50
    def r7_planc_tight300_bp(dt, row, db):
        if pd.isna(row["ema50"]) or pd.isna(row["vix"]):
            return None
        if not (row["ema10"] > row["ema50"] and row["vix"] >= 15.0):
            return None
        return make_bp(dt, db, row["spot"], 7, 15, row["spot"] * 0.980, width=300.0, tp=0.60, sl=2.2)

    # R8: Composite Option-Chain Score >= 2 of 4 (Skew>2.5, WallAsym>0, TermInv>0.5, VRP>2.0) + EMA10>50 + VIX>=13.5
    def r8_composite_chain_bp(dt, row, db):
        if pd.isna(row["ema50"]) or pd.isna(row["vix"]):
            return None
        if not (row["ema10"] > row["ema50"] and row["vix"] >= 13.5):
            return None
        score = 0
        if pd.notna(row["iv_skew"]) and row["iv_skew"] > 2.5: score += 1
        if pd.notna(row["wall_asym"]) and row["wall_asym"] > 0: score += 1
        if pd.notna(row["iv_term_slope"]) and row["iv_term_slope"] > 0.5: score += 1
        if pd.notna(row["vrp_real"]) and row["vrp_real"] > 2.0: score += 1
        if score < 2:
            return None
        return make_bp(dt, db, row["spot"], 7, 15, row["spot"] * 0.980, width=500.0, tp=0.55, sl=2.2)

    # --- GROUP 2: DIRECTIONAL BULL CALL DEBIT SPREADS (USING PROVEN t>2.0 SIGNALS!) ---

    # R9: High PCR (>1.15) + Wall Asym > 0 -> Bull Call Debit Spread (ATM to +400)
    def r9_pcr_wall_bull_call(dt, row, db):
        if pd.isna(row["pcr_oi_near"]) or pd.isna(row["wall_asym"]):
            return None
        if not (row["pcr_oi_near"] > 1.15 and row["wall_asym"] > 0):
            return None
        return make_bull_call_debit(dt, db, row["spot"], 7, 16, row["spot"], width=400.0, risk_pct=0.08, tp=0.65, sl=0.45)

    # R10: Rich Put Skew (>3.0) + Spot > EMA20 -> Bull Call Debit Spread
    def r10_skew_bull_call(dt, row, db):
        if pd.isna(row["iv_skew"]) or pd.isna(row["ema20"]):
            return None
        if not (row["iv_skew"] > 3.0 and row["spot"] > row["ema20"]):
            return None
        return make_bull_call_debit(dt, db, row["spot"], 7, 16, row["spot"], width=400.0, risk_pct=0.08, tp=0.65, sl=0.45)

    # R11: IV Term Inversion (>1.0) -> Bull Call Debit Spread (Panic bounce!)
    def r11_terminv_bull_call(dt, row, db):
        if pd.isna(row["iv_term_slope"]):
            return None
        if row["iv_term_slope"] <= 1.0:
            return None
        return make_bull_call_debit(dt, db, row["spot"], 7, 16, row["spot"], width=400.0, risk_pct=0.08, tp=0.70, sl=0.45)

    # R12: Composite Chain Score >= 2 -> Bull Call Debit Spread (Fixed-Risk Directional!)
    def r12_composite_bull_call(dt, row, db):
        score = 0
        if pd.notna(row["iv_skew"]) and row["iv_skew"] > 2.5: score += 1
        if pd.notna(row["wall_asym"]) and row["wall_asym"] > 0: score += 1
        if pd.notna(row["iv_term_slope"]) and row["iv_term_slope"] > 0.8: score += 1
        if pd.notna(row["pcr_oi_near"]) and row["pcr_oi_near"] > 1.20: score += 1
        if score < 2:
            return None
        return make_bull_call_debit(dt, db, row["spot"], 7, 16, row["spot"], width=400.0, risk_pct=0.08, tp=0.65, sl=0.45)

    # --- GROUP 3: SKEW-FUNDED BULLISH RISK-REVERSAL (Sell 2% OTM Put Spread + Buy 1% OTM Call Spread!) ---
    def make_risk_rev(dt, db, spot, min_dte, max_dte, width=400.0):
        exp = db.pick_expiry(dt, min_dte, max_dte)
        if exp is None:
            return None
        psk = db.nearest_liquid_strike(dt, exp, spot * 0.980, "PE")
        if psk is None:
            return None
        plk = db.nearest_liquid_strike(dt, exp, psk - width, "PE")
        clk = db.nearest_liquid_strike(dt, exp, spot * 1.005, "CE")
        if plk is None or clk is None or plk >= psk:
            return None
        csk = db.nearest_liquid_strike(dt, exp, clk + width, "CE")
        if csk is None or csk <= clk:
            return None
        return {
            "expiry": exp,
            "legs": [
                (psk, "PE", "SELL", 1), (plk, "PE", "BUY", 1),
                (clk, "CE", "BUY", 1), (csk, "CE", "SELL", 1),
            ],
            "margin_per_lot": max(55_000.0, (psk - plk) * 75),
            "width": psk - plk,
            "is_debit": True,
            "risk_pct": 0.15,
            "tp_pct": 1.20,
            "sl_mult": 1.50,
            "exit_dte": 1,
        }

    # R13: Skew-Funded Risk Reversal (Sell Overpriced Put Spread to Buy Cheap Call Spread when Skew > 2.5 & Wall Asym > 0!)
    def r13_skew_risk_reversal(dt, row, db):
        if pd.isna(row["iv_skew"]) or pd.isna(row["wall_asym"]):
            return None
        if not (row["iv_skew"] > 2.5 and row["wall_asym"] > 0):
            return None
        return make_risk_rev(dt, db, row["spot"], 7, 16, width=400.0)

    # R14: Monthly High-Conviction Bull Put (18-32 DTE, VIX>=15 & EMA10>50 & Real VRP > 1.5)
    def r14_monthly_vix_vrp_bp(dt, row, db):
        if pd.isna(row["ema50"]) or pd.isna(row["vix"]) or pd.isna(row["vrp_real"]):
            return None
        if not (row["ema10"] > row["ema50"] and row["vix"] >= 14.5 and row["vrp_real"] > 1.5):
            return None
        return make_bp(dt, db, row["spot"], 18, 34, row["spot"] * 0.970, width=600.0, tp=0.50, sl=2.2, exit_dte=2)

    # R15: Pure Real-VIX>=16 & Spot>EMA50 Panic-Vol-Seller (No complex indicator — just sell fear in uptrends!)
    def r15_vix16_uptrend_bp(dt, row, db):
        if pd.isna(row["ema50"]) or pd.isna(row["vix"]):
            return None
        if not (row["spot"] > row["ema50"] and row["vix"] >= 16.0):
            return None
        return make_bp(dt, db, row["spot"], 7, 16, row["spot"] * 0.975, width=500.0, tp=0.55, sl=2.2)

    # R16: High-PCR (>1.20) + Put-Wall Put-Credit (Hold to 1 DTE, strict trend)
    def r16_high_pcr_uptrend_bp(dt, row, db):
        if pd.isna(row["pcr_oi_near"]) or pd.isna(row["ema50"]):
            return None
        if not (row["pcr_oi_near"] > 1.15 and row["ema10"] > row["ema50"]):
            return None
        return make_bp(dt, db, row["spot"], 7, 15, row["spot"] * 0.980, width=500.0, tp=0.55, sl=2.2)

    return [
        ("R1_PlanC_PutWall_VIX14.5", r1_planc_putwall),
        ("R2_RichSkew_VIX14_BP", r2_skew_vix_bp),
        ("R3_PCR1.1_WallAsym_BP", r3_pcr_wall_momentum_bp),
        ("R4_RealVRP_VIX14_BP", r4_vrp_vix_bp),
        ("R5_RealVRP_RichSkew_BP", r5_vrp_skew_bp),
        ("R6_TermInv_Uptrend_BP", r6_terminv_uptrend_bp),
        ("R7_PlanC_Tight300_VIX15", r7_planc_tight300_bp),
        ("R8_Composite2of4_VIX13.5", r8_composite_chain_bp),
        ("R9_PCR_Wall_BullCallDebit", r9_pcr_wall_bull_call),
        ("R10_RichSkew_BullCallDebit", r10_skew_bull_call),
        ("R11_TermInv_BullCallDebit", r11_terminv_bull_call),
        ("R12_Composite_BullCallDeb", r12_composite_bull_call),
        ("R13_Skew_RiskReversal", r13_skew_risk_reversal),
        ("R14_Monthly_VIX_VRP_BP", r14_monthly_vix_vrp_bp),
        ("R15_VIX16_FearSeller_BP", r15_vix16_uptrend_bp),
        ("R16_HighPCR_Uptrend_BP", r16_high_pcr_uptrend_bp),
    ]


def main():
    t0 = time.time()
    fo = pd.read_pickle(FO_PKL)
    feat_n = pd.read_pickle(FEAT_NIFTY_PKL)
    db_n = RealOptionChainDB(fo, "NIFTY")

    strats = build_round2_strategies()
    print("\n" + "=" * 126)
    print("ROUND 2: REAL NSE OPTION-CHAIN PAYOFFS & COMBINED PROVEN SIGNALS (2022-2026 | REAL PRICES, COSTS & 30% TAX)")
    print("         IS = Jan 2022 - Jun 2024  |  Blind OOS = Jul 2024 - Dec 2026  |  Audited on 2x Slip, T+1 Delay, 75-Lot")
    print("=" * 126)
    hdr = f"{'Strategy':<27} | {'Full%':>7} | {'IS%':>7} | {'OOS%':>7} | {'Shrp':>5} | {'DD%':>6} | {'Trd':>3} | {'Win':>4} | {'2xSlp':>7} | {'T+1%':>7} | {'75Lot':>7}"
    print(hdr)
    print("-" * 126)

    for name, fn in strats:
        r = run_real_option_backtest(db_n, feat_n, fn, name, slip_mult=1.0)
        r2 = run_real_option_backtest(db_n, feat_n, fn, name, slip_mult=2.0)
        rt1 = run_real_option_backtest(db_n, feat_n, fn, name, slip_mult=1.0, entry_delay_1d=True)
        r75 = run_real_option_backtest(db_n, feat_n, fn, name, slip_mult=1.0, use_fixed_current_lot=True)
        flag = "  <-- PASS!" if (r["is_cagr"] > 5 and r["oos_cagr"] > 5 and rt1["full_cagr"] > 5 and r2["full_cagr"] > 5) else ""
        print(
            f"{name:<27} | {r['full_cagr']:>+6.2f}% | {r['is_cagr']:>+6.2f}% | {r['oos_cagr']:>+6.2f}% | "
            f"{r['sharpe']:>5.2f} | {r['max_dd']:>+5.1f}% | {r['trades']:>3} | {r['win_rate']:>3.0f}% | "
            f"{r2['full_cagr']:>+6.2f}% | {rt1['full_cagr']:>+6.2f}% | {r75['full_cagr']:>+6.2f}%{flag}"
        )

    print(f"\nDone in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
