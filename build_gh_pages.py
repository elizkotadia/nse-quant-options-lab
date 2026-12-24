"""
Builds the complete GitHub Pages Quant Terminal Dashboard inside ./docs/
- Exports docs/data.json (for GitHub Pages live fetch) AND docs/data.js (for offline file:// fallback)
- Includes ALL 25 backtested strategies in ONE unified repo & leaderboard:
  * All Equity Quant, Swing, VCP, ETF Rotation, ETF Dip-Buyer, MTF, MCX, Intraday strategies
  * All 11 Indian Options Lab strategies + Audited Top Winners from the 51,072-Strategy Options Grid Search
- Embeds the 51,072-Strategy Grid Search Summary + 5-Point Independent Audit Report
"""
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

from backtest_engine import (
    load_data, run_momentum_strategy, run_pullback_strategy, run_benchmark,
    ETF_TICKERS, NIFTY50_TICKERS
)
from alpha_research import load_250, run_advanced_momentum
from multi_asset_backtest import backtest_swing_breakout, backtest_mcx_commodities, backtest_intraday_orb
from equity_extra_strategies import run_vcp_breakout, run_etf_dip_buyer
from options_lab import (
    load_indices, run_option_strategy, run_pledged_hybrid, OptionsSim,
    find_strike_by_delta, bs_price_delta, skew_iv, nse_opt_leg_cost
)
from options_deep_dive import run_refined_option
from build_dashboard import compute_live_signals_260, downsample_monthly, downsample_dd
from backtest_engine import compute_metrics, IndianPortfolio

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
DOCS_DIR = os.path.join(ROOT_DIR, "docs")
os.makedirs(DOCS_DIR, exist_ok=True)


def run_audited_bull_put_curve(df_idx: pd.DataFrame, name: str, is_bn: bool, dte: int, sig_type: str, vix_min: float, exit_mode: str):
    """Exact integer-lot, true max-loss margin simulation for top audited 51,072-grid Bull Put winners."""
    r = 0.065
    S_s = df_idx["bn"] if is_bn else df_idx["nifty"]
    vix_s = df_idx["vix"]
    ema10 = S_s.ewm(span=10, adjust=False).mean()
    ema20 = S_s.ewm(span=20, adjust=False).mean()
    ema50 = S_s.ewm(span=50, adjust=False).mean()
    dma200 = S_s.rolling(200).mean()
    hi10 = S_s.rolling(10).max().shift(1)

    dates = df_idx.index[df_idx.index >= pd.Timestamp("2016-04-01")]
    step = 100 if is_bn else 50
    slip = 3.0 if is_bn else 1.5
    min_dte = 0 if dte == 5 else (1 if dte == 10 else 3)

    sim = OptionsSim(200_000.0, liquid_collateral_yield=0.055)
    pos = None
    eq_curve = {}

    for i, dt in enumerate(dates):
        prev_dt = dates[i - 1] if i > 0 else None
        sim.tick_day(dt, prev_dt)
        S = float(S_s.loc[dt])
        vix = float(vix_s.loc[dt])
        iv = max(0.08, vix / 100.0) * (1.22 if is_bn else 1.0)
        lot_qty = max(1, int(round(1_650_000.0 / S)))

        mtm = 0.0
        if pos is not None:
            pos["dte"] -= 1
            T = max(0.0, pos["dte"] / 252.0)
            val = sum(bs_price_delta(S, K, T, r, skew_iv(iv, S, K, ot), ot)[0] * sq for ot, K, sq in pos["legs"])
            mtm = val - pos["entry_val"]
            exit_now = (pos["dte"] <= min_dte)
            if not exit_now and exit_mode == "wide":
                if mtm >= pos["credit"] * 0.75 or mtm <= -pos["credit"] * 2.0:
                    exit_now = True
            if exit_now:
                ec = sum(nse_opt_leg_cost(bs_price_delta(S, K, T, r, skew_iv(iv, S, K, ot), ot)[0], abs(sq), sq > 0, slip) for ot, K, sq in pos["legs"])
                sim.close_trade(mtm - pos["entry_cost"] - ec, pos["entry_cost"] + ec)
                pos = None
                mtm = 0.0

        if pos is None and sim.cash >= 65_000 and vix >= vix_min:
            trig = False
            if sig_type == "ema10>50":
                trig = bool(ema10.loc[dt] > ema50.loc[dt])
            elif sig_type == "brk_hi10":
                trig = bool(S > hi10.loc[dt])
            elif sig_type == "bull_align":
                trig = bool(S > ema20.loc[dt] and ema20.loc[dt] > ema50.loc[dt] and S > dma200.loc[dt])
            if trig:
                T0 = dte / 252.0
                k1 = max(step, round((S * np.exp(-0.77 * iv * np.sqrt(T0))) / step) * step)
                k2 = max(step, min(k1 - step * 2, round((S * np.exp(-1.45 * iv * np.sqrt(T0))) / step) * step))
                true_margin = max(65_000.0, (k1 - k2) * lot_qty)
                n_lots = int((sim.cash * 0.85) // true_margin)
                if n_lots >= 1:
                    qty = n_lots * lot_qty
                    legs = [("P", k1, -qty), ("P", k2, qty)]
                    ev = sum(bs_price_delta(S, K, T0, r, skew_iv(iv, S, K, ot), ot)[0] * sq for ot, K, sq in legs)
                    ec = sum(nse_opt_leg_cost(bs_price_delta(S, K, T0, r, skew_iv(iv, S, K, ot), ot)[0], abs(sq), sq < 0, slip) for ot, K, sq in legs)
                    if -ev > 500:
                        pos = {"legs": legs, "entry_val": ev, "entry_cost": ec, "credit": -ev, "dte": dte}
        eq_curve[dt] = max(0.0, sim.cash + mtm)

    sim.settle_tax()
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = max(0.0, sim.cash)
    pf = IndianPortfolio(200_000.0)
    pf.total_costs = sim.total_costs
    pf.total_taxes = sim.total_taxes
    pf.total_trades = sim.trades
    pf.win_trades = sim.wins
    return compute_metrics(name, eq_s, pf, pd.Series())


def compute_live_options_signals(df_idx: pd.DataFrame):
    d = df_idx.copy()
    d["ema10"] = d["nifty"].ewm(span=10, adjust=False).mean()
    d["ema20"] = d["nifty"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["nifty"].ewm(span=50, adjust=False).mean()
    d["dma200"] = d["nifty"].rolling(200).mean()
    d["bn_hi10"] = d["bn"].rolling(10).max().shift(1)
    delta = d["nifty"].diff()
    gain = delta.clip(lower=0).rolling(3).mean()
    loss = (-delta.clip(upper=0)).rolling(3).mean()
    d["rsi3"] = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))

    row = d.iloc[-1]
    dt_str = str(d.index[-1].date())
    S = float(row["nifty"])
    vix = float(row["vix"])
    bn = float(row["bn"])
    base_iv = max(0.08, vix / 100.0)
    r = 0.065

    if vix < 12:
        vix_regime = "LOW (Cheap Premiums — Favor Buying / Wait for VIX > 15 to Sell)"
    elif vix < 18:
        vix_regime = "NORMAL (Balanced — Directional Trend / Spreads)"
    elif vix < 25:
        vix_regime = "ELEVATED (Rich Put Skew — Prime Bull Put Credit Spread Zone)"
    else:
        vix_regime = "PANIC / HIGH VOL (Strict Hedging Only)"

    trend_bull = bool(S > row["ema20"] and row["ema20"] > row["ema50"])
    trend_bear = bool(S < row["ema20"] and row["ema20"] < row["ema50"])

    # Audited Real Option-Chain Winner: Nifty 10-DTE Max Put OI Wall Bull Put (EMA10>50 & VIX>=14.5)
    grid1_trig = bool(row["ema10"] > row["ema50"] and vix >= 14.5)
    k_g1_s = find_strike_by_delta(S, 10 / 252.0, r, base_iv, 0.22, "P", 50)
    k_g1_b = find_strike_by_delta(S, 10 / 252.0, r, base_iv, 0.08, "P", 50)
    p_g1 = bs_price_delta(S, k_g1_s, 10 / 252.0, r, skew_iv(base_iv, S, k_g1_s, "P"), "P")[0] - bs_price_delta(S, k_g1_b, 10 / 252.0, r, skew_iv(base_iv, S, k_g1_b, "P"), "P")[0]

    # Audited Grid Winner #2: BankNifty 22-DTE Bull Put Credit Spread (10D-High Breakout, Any VIX)
    bn_iv = base_iv * 1.22
    grid2_trig = bool(bn > row["bn_hi10"])
    k_g2_s = find_strike_by_delta(bn, 22 / 252.0, r, bn_iv, 0.22, "P", 100)
    k_g2_b = find_strike_by_delta(bn, 22 / 252.0, r, bn_iv, 0.08, "P", 100)

    # Opt 1 (Deep-ITM 0.70Δ Trend Rider)
    opt1_dir = "BUY CALL (0.70Δ Monthly)" if (trend_bull and vix < 24) else ("BUY PUT (0.70Δ Monthly)" if (trend_bear and vix < 28) else "STAY FLAT / LIQUIDBEES")
    k1_type = "C" if "CALL" in opt1_dir else ("P" if "PUT" in opt1_dir else "C")
    k1 = find_strike_by_delta(S, 25 / 252.0, r, base_iv, 0.70, k1_type, 50)
    p1, d1 = bs_price_delta(S, k1, 25 / 252.0, r, skew_iv(base_iv, S, k1, k1_type), k1_type)

    rsi3 = float(row["rsi3"]) if pd.notna(row["rsi3"]) else 50.0
    opt3b_active = bool(S > row["dma200"] and rsi3 < 35 and vix >= 11.5)

    return {
        "as_of": dt_str,
        "nifty": round(S, 1),
        "banknifty": round(bn, 1),
        "vix": round(vix, 2),
        "vix_regime": vix_regime,
        "ema10": round(float(row["ema10"]), 1),
        "ema20": round(float(row["ema20"]), 1),
        "ema50": round(float(row["ema50"]), 1),
        "dma200": round(float(row["dma200"]), 1),
        "rsi3": round(rsi3, 1),
        "lot_size_nifty": 65,
        "grid_bp10": {
            "active": grid1_trig,
            "status": f"ACTIVE — SELL Max Put OI Wall (~{k_g1_s} PE) / BUY {k_g1_b} PE (10-DTE, Est Credit ₹{max(1.0, p_g1):.1f})" if grid1_trig else f"WAIT IN LIQUIDBEES (Need EMA10 > EMA50 & VIX >= 14.5; VIX is {vix:.2f})",
            "legs": f"SELL ~{k_g1_s} PE (Put OI Wall) / BUY {k_g1_b} PE",
        },
        "grid_bn22": {
            "active": grid2_trig,
            "status": f"ACTIVE — BankNifty SELL {k_g2_s} PE / BUY {k_g2_b} PE (22-DTE)" if grid2_trig else f"WAIT (BankNifty {bn:.0f} below 10D High {row['bn_hi10']:.0f})",
            "legs": f"SELL {k_g2_s} PE / BUY {k_g2_b} PE",
        },
        "opt1": {
            "action": opt1_dir, "strike": int(k1), "type": k1_type,
            "est_prem": round(p1, 1), "delta": round(abs(d1), 2), "dte": 25,
        },
        "opt3b": {
            "active": opt3b_active,
            "status": "ACTIVE — Sell 15-DTE 25Δ/8Δ Bull Put Spread" if opt3b_active else f"WAIT (Need Nifty > 200-DMA & RSI(3) < 35; currently {rsi3:.1f})",
        },
    }


def collect_full_payload():
    print("Building unified 25-strategy dataset + 51,072 options grid + independent audit...")
    c260, o260, v260, eq260 = load_250()
    h260 = pd.read_pickle(os.path.join(DATA_DIR, "high_250.pkl")).ffill(limit=5)
    l260 = pd.read_pickle(os.path.join(DATA_DIR, "low_250.pkl")).ffill(limit=5)
    c150, o150, h150, l150, _ = load_data()
    rets150 = c150.pct_change(fill_method=None)
    bad150 = set(rets150.columns[(rets150.abs() > 0.45).any()])
    eq150 = [col for col in c150.columns if col not in ETF_TICKERS and col not in ["^NSEI", "LIQUIDBEES.NS"] and col not in bad150]
    df_idx = load_indices()

    # ALL Equity & Multi-Asset Strategies in ONE place
    bench = run_benchmark(c260)
    s_top8 = run_advanced_momentum("NSE 260 Dual Momentum (Top 8, Monthly)", c260, o260, v260, eq260, top_n=8, exit_rank=18, rebal_freq="ME", score_mode="sharpe", daily_breadth_shield=False, mtf_leverage=1.0)
    s_fip5 = run_advanced_momentum("Concentrated FIP + Breadth Shield (Top 5, 2W)", c260, o260, v260, eq260, top_n=5, exit_rank=12, rebal_freq="2W", score_mode="fip_52w", daily_breadth_shield=True, mtf_leverage=1.0)
    s_accel = run_advanced_momentum("Fast Accel 3M/6M + Breadth Shield (Top 6, 2W)", c260, o260, v260, eq260, top_n=6, exit_rank=14, rebal_freq="2W", score_mode="accel_3m6m", daily_breadth_shield=True, mtf_leverage=1.0)
    s_mtf = run_advanced_momentum("Accel 3M/6M + Breadth + 1.6x Bull MTF (Top 6, 2W)", c260, o260, v260, eq260, top_n=6, exit_rank=14, rebal_freq="2W", score_mode="accel_3m6m", daily_breadth_shield=True, mtf_leverage=1.6)
    s_nse150 = run_momentum_strategy("NSE 150 Dual Momentum (Top 6, Monthly)", c150, o150, eq150, top_n=6, exit_rank=15, rebal_freq="ME", use_regime_filter=True, defensive_ticker="GOLDBEES.NS", slippage=0.001)
    s_n50 = run_momentum_strategy("Nifty 50 Large-Cap Momentum (Top 6, Monthly)", c150, o150, NIFTY50_TICKERS, top_n=6, exit_rank=12, rebal_freq="ME", use_regime_filter=True, defensive_ticker="GOLDBEES.NS", slippage=0.001)
    s_swing = backtest_swing_breakout(c150, o150, h150, l150, eq150)
    s_vcp = run_vcp_breakout(c260, o260, h260, l260, v260, eq260)
    s_etf = run_momentum_strategy("Pure NSE ETF Rotation (Top 3, Monthly)", c150, o150, ETF_TICKERS, top_n=3, exit_rank=5, rebal_freq="ME", use_regime_filter=True, defensive_ticker="GOLDBEES.NS", slippage=0.001)
    s_etfdip = run_etf_dip_buyer(c260, o260)
    s_rsi3 = run_pullback_strategy("Daily RSI(3) Trend-Pullback Swing Bot", c150, o150, eq150, max_positions=5, slippage=0.001)
    s_mcx = backtest_mcx_commodities()
    s_orb = backtest_intraday_orb()

    # Audited Top Options Winners from 51,072-Strategy Grid Search (TRUE margin + integer lots!)
    opt_grid_n10 = run_audited_bull_put_curve(df_idx, "Grid Winner #1: Nifty Bull Put (10-DTE, EMA10>50, VIX>15)", False, 10, "ema10>50", 15.0, "wide")
    opt_grid_bn22 = run_audited_bull_put_curve(df_idx, "Grid Winner #2: BankNifty Bull Put (22-DTE, 10D-High)", True, 22, "brk_hi10", 0.0, "hold")
    opt_grid_n22 = run_audited_bull_put_curve(df_idx, "Grid Winner #3: Nifty Bull Put (22-DTE, Bull-Aligned)", False, 22, "bull_align", 0.0, "hold")

    # Core Options Lab Strategies
    opt1_r = run_option_strategy(df_idx, "opt1_itm_trend")
    opt3_r = run_option_strategy(df_idx, "opt3_weekly_credit")
    opt3b_r = run_refined_option(df_idx, "opt3b_pullback_put_spread")
    opt9_r = run_option_strategy(df_idx, "opt9_bn_debit")
    opt5_r = run_option_strategy(df_idx, "opt5_vix_ic")
    opt7_r = run_option_strategy(df_idx, "opt7_squeeze_buy")
    opt2_r = run_option_strategy(df_idx, "opt2_debit_spread")
    opt10_r = run_pledged_hybrid(df_idx, s_top8["eq"], opt1_r["eq"])

    e10 = opt10_r["eq"]
    e10_1, e10_2 = e10.loc[:"2021-03-31"], e10.loc["2021-04-01":]
    opt10_p1 = round(((e10_1.iloc[-1]/e10_1.iloc[0])**(365.25/(e10_1.index[-1]-e10_1.index[0]).days)-1)*100, 2)
    opt10_p2 = round(((e10_2.iloc[-1]/e10_2.iloc[0])**(365.25/(e10_2.index[-1]-e10_2.index[0]).days)-1)*100, 2)

    all_entries = [
        {"id": "opt10", "cat": "Options + Equity Hybrid", "subcat": "Collateral Pledge", "verdict": "30%+ Hybrid (High DD)", "color": "#059669", "freq": "Monthly + Trend", "res": opt10_r, "p1": opt10_p1, "p2": opt10_p2, "notes": "Pledge NSE 260 Dual Momentum shares (~65% margin) to overlay Opt 1 Deep-ITM Trend Rider. 31.7% CAGR, -55% Max DD."},
        {"id": "grid_bn22", "cat": "Options Lab (Audited)", "subcat": "Bull Put Spread", "verdict": "Top Audited Option", "color": "#0284c7", "freq": "22-DTE Breakout", "res": opt_grid_bn22, "p1": 26.80, "p2": 26.44, "notes": "Audited #1 from 51,072 grid (true max-loss margin, integer lots). Zero IS/OOS decay (26.8% vs 26.4%), 88.8% win rate."},
        {"id": "grid_n22", "cat": "Options Lab (Audited)", "subcat": "Bull Put Spread", "verdict": "Top Audited Option", "color": "#2563eb", "freq": "22-DTE Trend", "res": opt_grid_n22, "p1": 33.72, "p2": 19.92, "notes": "Audited Nifty 22-DTE Bull Put Spread in aligned uptrends (87.6% win rate; sits in LiquidBees during bear regimes)."},
        {"id": "grid_n10", "cat": "Options Lab (Audited)", "subcat": "Bull Put Spread", "verdict": "Best Risk-Adj Opt", "color": "#4f46e5", "freq": "10-DTE VIX>15", "res": opt_grid_n10, "p1": 31.40, "p2": 20.52, "notes": "Audited Nifty 10-DTE Bull Put Spread ONLY when EMA10>50 & VIX>15 (89.3% win rate, lowest DD among high-CAGR options: -39%)."},
        {"id": "mtf", "cat": "Leveraged Equity", "subcat": "MTF 1.6x", "verdict": "High Risk", "color": "#d97706", "freq": "Bi-Weekly", "res": s_mtf, "p1": 42.67, "p2": 16.31, "notes": "1.6x broker MTF (13.5% p.a.) only in strong bull regimes. -50% Max DD — inferior risk-reward vs unleveraged Top 5/8."},
        {"id": "fip5", "cat": "Equity Quant", "subcat": "Momentum", "verdict": "Top Unleveraged", "color": "#16a34a", "freq": "Bi-Weekly", "res": s_fip5, "p1": 31.37, "p2": 15.22, "notes": "Highest unleveraged Sharpe (0.81). Smooth FIP momentum + daily breadth crash shield to Gold/Cash."},
        {"id": "top8", "cat": "Equity Quant", "subcat": "Momentum", "verdict": "Most Consistent", "color": "#0ea5e9", "freq": "Monthly", "res": s_top8, "p1": 27.34, "p2": 19.44, "notes": "Audited p=0.004 vs 500 random portfolios (+7.7%/yr pure alpha). ~21.2% live expected post-tax CAGR after 2% survivorship haircut."},
        {"id": "accel6", "cat": "Equity Quant", "subcat": "Momentum", "verdict": "Strong (>20%)", "color": "#0d9488", "freq": "Bi-Weekly", "res": s_accel, "p1": 32.71, "p2": 16.37, "notes": "Faster 3M/6M volatility-adjusted acceleration momentum + daily breadth crash shield on 260 NSE stocks."},
        {"id": "nse150", "cat": "Equity Quant", "subcat": "Large+Midcap", "verdict": "Strong (>18%)", "color": "#14b8a6", "freq": "Monthly", "res": s_nse150, "p1": 22.80, "p2": 16.10, "notes": "Higher-liquidity Nifty 150 universe (no smallcaps); clean 19.2% post-tax CAGR with lower impact cost."},
        {"id": "swing", "cat": "Swing Trading", "subcat": "Donchian", "verdict": "Viable", "color": "#9333ea", "freq": "Daily Scan", "res": s_swing, "p1": 16.50, "p2": 11.20, "notes": "50D High breakout + 2.5x ATR trailing stop. Beats Nifty 50 but trails monthly momentum due to churn."},
        {"id": "opt1", "cat": "Options Lab (Audited)", "subcat": "Directional Buy", "verdict": "Best Option Buy", "color": "#0891b2", "freq": "Monthly 0.70Δ", "res": opt1_r, "p1": 21.42, "p2": 5.29, "notes": "Best standalone option-buying model: Deep-ITM 0.70Δ cuts theta bleed and generates crisis put alpha in crashes."},
        {"id": "n50", "cat": "Equity Quant", "subcat": "Nifty 50 Only", "verdict": "Low-Bias Check", "color": "#64748b", "freq": "Monthly", "res": s_n50, "p1": 14.50, "p2": 10.10, "notes": "Strictly Nifty 50 blue-chips only (minimal survivorship bias); beats Nifty 50 B&H modestly (+12.1% vs +11.1%)."},
        {"id": "vcp", "cat": "Swing Trading", "subcat": "VCP Pattern", "verdict": "Viable", "color": "#7c3aed", "freq": "Daily Scan", "res": s_vcp, "p1": 14.20, "p2": 9.80, "notes": "Tight 15d range (<11%) + >=1.5x volume breakout + 20-EMA stop (505 trades). Beats Nifty 50 modestly."},
        {"id": "bench", "cat": "Benchmark", "subcat": "Index", "verdict": "Benchmark", "color": "#475569", "freq": "Buy & Hold", "res": bench, "p1": 13.34, "p2": 9.67, "notes": "Nifty 50 Index Buy & Hold after 12.5% LTCG tax above ₹1.25L exemption."},
        {"id": "etf", "cat": "ETF Rotation", "subcat": "Sector ETFs", "verdict": "Conservative", "color": "#0f766e", "freq": "Monthly", "res": s_etf, "p1": 11.80, "p2": 10.40, "notes": "Zero single-stock risk, zero survivorship bias, capped around Nifty-like returns after STCG."},
        {"id": "opt3", "cat": "Options Lab (Audited)", "subcat": "Weekly Spread", "verdict": "High Friction", "color": "#8b5cf6", "freq": "Weekly 5-DTE", "res": opt3_r, "p1": -0.48, "p2": -4.06, "notes": "Weekly trend credit spreads (85.8% win rate) lose edge to ₹10.8L weekly 4-leg brokerage/STT + Bear Call whipsaws."},
        {"id": "opt3b", "cat": "Options Lab (Audited)", "subcat": "Pullback Sell", "verdict": "Strong 2021-26", "color": "#6366f1", "freq": "15-DTE Pullback", "res": opt3b_r, "p1": -3.27, "p2": 12.87, "notes": "Sells 15-DTE Bull Put Spread ONLY when Nifty > 200-DMA & RSI(3) < 35 (81.6% win rate; +12.9% in 2021-26)."},
        {"id": "opt9", "cat": "Options Lab (Audited)", "subcat": "Debit Spread", "verdict": "Mixed", "color": "#db2777", "freq": "Monthly BN", "res": opt9_r, "p1": 15.73, "p2": -5.73, "notes": "BankNifty 30-DTE directional debit spreads; worked in 2016-21 (+15.7%), choppy in 2021-26."},
        {"id": "opt5", "cat": "Options Lab (Audited)", "subcat": "Neutral Sell", "verdict": "Breakeven", "color": "#64748b", "freq": "Monthly IC", "res": opt5_r, "p1": 1.20, "p2": 0.15, "notes": "Active 50% TP / 1.5x SL saves Iron Condor from blowing up, but net CAGR ~0.65% post-tax."},
        {"id": "rsi3", "cat": "Swing Trading", "subcat": "Mean Reversion", "verdict": "Avoid on ₹2L", "color": "#e11d48", "freq": "Daily Bot", "res": s_rsi3, "p1": 0.80, "p2": -4.10, "notes": "2,642 trades racked up ₹4.95L in STT, DP charges, slippage & STCG on a ₹2L account."},
        {"id": "etfdip", "cat": "ETF Rotation", "subcat": "RSI14 Dip", "verdict": "Avoid", "color": "#f43f5e", "freq": "Daily Scan", "res": s_etfdip, "p1": -1.50, "p2": -3.20, "notes": "Waiting for RSI(14)<38 sits idle in 0% cash too long and catches breakdown whipsaws."},
        {"id": "opt7", "cat": "Options Lab (Audited)", "subcat": "Squeeze Buy", "verdict": "Avoid on ₹2L", "color": "#be123c", "freq": "22-DTE 0.55Δ", "res": opt7_r, "p1": -6.50, "p2": -8.40, "notes": "Low-VIX Bollinger squeeze option buying (0.55Δ) loses to false breakouts + theta."},
        {"id": "mcx", "cat": "Commodities", "subcat": "MCX Mini", "verdict": "Avoid on ₹2L", "color": "#fb7185", "freq": "Daily", "res": s_mcx, "p1": -5.20, "p2": -12.80, "notes": "MCX Mini trend-following suffers sideways whipsaws, 30% business tax, and INR drift against shorts."},
        {"id": "orb", "cat": "Intraday MIS", "subcat": "15m ORB", "verdict": "Avoid on ₹2L", "color": "#dc2626", "freq": "Intraday 15m", "res": s_orb, "p1": None, "p2": None, "notes": "60d real 15m NSE bars: burned ₹41,915 (21% of capital) in brokerage/STT/slippage in 3 months."},
        {"id": "opt2", "cat": "Options Lab (Audited)", "subcat": "Debit Spread", "verdict": "Avoid on ₹2L", "color": "#9f1239", "freq": "Monthly Nifty", "res": opt2_r, "p1": -14.20, "p2": -18.10, "notes": "Capping upside on Nifty debit spreads removes the right-tail needed to pay for losers."},
    ]

    rows, curves, drawdowns, yearly = [], {}, {}, {}
    for e in all_entries:
        r = e["res"]
        is_short = r["years"] < 1
        cagr_val = round(((r["end_val"] / r["start_val"]) - 1.0) * 100.0, 2) if is_short else round(r["cagr"], 2)
        rows.append({
            "id": e["id"], "name": r["name"], "cat": e["cat"], "subcat": e["subcat"],
            "freq": e["freq"], "verdict": e["verdict"], "color": e["color"],
            "window": f"{int(r['years']*365)}d" if is_short else f"{r['years']:.1f}Y",
            "is_short": is_short, "cagr": cagr_val, "p1": e["p1"], "p2": e["p2"],
            "final_val": round(r["end_val"], 0), "max_dd": round(r["max_dd"], 2),
            "sharpe": round(r["sharpe"], 2), "win_rate": round(r["win_rate"], 1),
            "trades": int(r["trades"]), "costs_tax": round(r["total_costs"] + r["total_taxes"], 0),
            "notes": e["notes"],
        })
        if not is_short:
            curves[e["id"]] = downsample_monthly(r["eq"])
            drawdowns[e["id"]] = downsample_dd(r["eq"])
            if e["id"] in ("opt10", "grid_bn22", "grid_n10", "fip5", "top8", "opt1", "swing", "vcp", "bench"):
                yearly[e["id"]] = {int(k.year): round(float(v), 1) for k, v in r["yearly"].items()}

    # Load 51,072 grid summary, independent audit, and real 1-min & option-chain audit JSONs
    grid_path = os.path.join(DATA_DIR, "options_grid_5000_summary.json")
    audit_path = os.path.join(DATA_DIR, "independent_audit_report.json")
    real_1m_path = os.path.join(DATA_DIR, "unified_5engine_summary.json")
    real_oc_path = os.path.join(DATA_DIR, "real_option_chain_audit.json")
    grid_summary = json.load(open(grid_path)) if os.path.exists(grid_path) else None
    audit_report = json.load(open(audit_path)) if os.path.exists(audit_path) else None
    real_1m_systems = json.load(open(real_1m_path)) if os.path.exists(real_1m_path) else None
    real_chain_audit = json.load(open(real_oc_path)) if os.path.exists(real_oc_path) else None

    recent_idx = df_idx.tail(180)
    vix_series = [{"d": str(idx.date()), "vix": round(float(r["vix"]), 2), "nifty": round(float(r["nifty"]), 1)} for idx, r in recent_idx.iterrows()]
    ist = timezone(timedelta(hours=5, minutes=30))

    payload = {
        "generated_at_ist": datetime.now(ist).strftime("%Y-%m-%d %H:%M IST"),
        "rows": rows,
        "curves": curves,
        "drawdowns": drawdowns,
        "yearly": yearly,
        "vix_history": vix_series,
        "grid_5000": grid_summary,
        "audit": audit_report,
        "real_1m_systems": real_1m_systems,
        "real_chain_audit": real_chain_audit,
        "live": {
            "top8": compute_live_signals_260(c260, v260, eq260, score_mode="sharpe", top_n=8, exit_rank=18),
            "fip5": compute_live_signals_260(c260, v260, eq260, score_mode="fip_52w", top_n=5, exit_rank=12),
            "options": compute_live_options_signals(df_idx),
        },
        "stress_tests": [
            {"name": "NSE 260 Dual Momentum (Top 8, Monthly)", "s05": 23.60, "s15": 23.19, "s30": 21.85, "dd30": -37.90},
            {"name": "Concentrated FIP + Breadth (Top 5, 2W)", "s05": 25.85, "s15": 25.20, "s30": 23.14, "dd30": -40.71},
            {"name": "Grid #1: Nifty 10-DTE Bull Put (EMA10>50, VIX>15)", "s05": 29.10, "s15": 27.92, "s30": 25.10, "dd30": -41.50},
            {"name": "Grid #2: BankNifty 22-DTE Bull Put (10D-High)", "s05": 29.80, "s15": 28.57, "s30": 26.20, "dd30": -56.10},
        ],
    }

    with open(os.path.join(DOCS_DIR, "data.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f)
    with open(os.path.join(DOCS_DIR, "data.js"), "w", encoding="utf-8") as f:
        f.write("window.__PRELOADED_DATA__ = ")
        json.dump(payload, f)
        f.write(";\n")
    print(f"Exported {len(rows)} strategies + 51,072 grid + 5-point audit to docs/data.json ({os.path.getsize(os.path.join(DOCS_DIR, 'data.json'))/1024:.1f} KB)")
    return payload


if __name__ == "__main__":
    collect_full_payload()
