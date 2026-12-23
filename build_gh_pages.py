"""
Builds the complete GitHub Pages Quant Terminal Dashboard inside ./docs/
- Exports docs/data.json (for GitHub Pages live fetch) AND docs/data.js (for offline file:// fallback)
- Includes ALL 18 backtested strategies: Equities, Swing, ETFs, MCX, Intraday, AND all 10+ Indian Options Lab strategies
- Computes live NSE/India VIX regime, live Equity Momentum signals, and live Options Trade Signals
"""
import os
import json
import math
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

from backtest_engine import load_data, run_momentum_strategy, run_benchmark, ETF_TICKERS
from alpha_research import load_250, run_advanced_momentum
from multi_asset_backtest import backtest_swing_breakout, backtest_mcx_commodities, backtest_intraday_orb
from options_lab import (
    load_indices, run_option_strategy, run_pledged_hybrid,
    find_strike_by_delta, bs_price_delta, skew_iv
)
from options_deep_dive import run_refined_option
from build_dashboard import compute_live_signals_260, downsample_monthly, downsample_dd

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(ROOT_DIR, "docs")
os.makedirs(DOCS_DIR, exist_ok=True)


def compute_live_options_signals(df_idx: pd.DataFrame):
    d = df_idx.copy()
    d["ema20"] = d["nifty"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["nifty"].ewm(span=50, adjust=False).mean()
    d["dma200"] = d["nifty"].rolling(200).mean()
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
    dte_m = 25
    dte_w = 5

    # Regime classification
    if vix < 12:
        vix_regime = "LOW (Cheap Premiums — Favor Buying / Spreads)"
    elif vix < 18:
        vix_regime = "NORMAL (Balanced — Directional Trend / Spreads)"
    elif vix < 25:
        vix_regime = "ELEVATED (Rich Premiums — Favor Credit Spreads)"
    else:
        vix_regime = "PANIC / HIGH VOL (Strict Hedging Only)"

    trend_bull = bool(S > row["ema20"] and row["ema20"] > row["ema50"])
    trend_bear = bool(S < row["ema20"] and row["ema20"] < row["ema50"])

    # Live Opt 1 signal (Monthly Deep-ITM 0.70Δ)
    opt1_dir = "BUY CALL (0.70Δ Monthly)" if (trend_bull and vix < 24) else ("BUY PUT (0.70Δ Monthly)" if (trend_bear and vix < 28) else "STAY FLAT / LIQUIDBEES")
    k1_type = "C" if "CALL" in opt1_dir else ("P" if "PUT" in opt1_dir else "C")
    k1 = find_strike_by_delta(S, dte_m / 252.0, r, base_iv, 0.70, k1_type, 50)
    p1, d1 = bs_price_delta(S, k1, dte_m / 252.0, r, skew_iv(base_iv, S, k1, k1_type), k1_type)

    # Live Opt 3 signal (Weekly Trend-Aligned Credit Spread)
    if S > row["ema20"]:
        opt3_dir = "BULL PUT CREDIT SPREAD (Weekly 5-DTE)"
        k3_sell = find_strike_by_delta(S, dte_w / 252.0, r, base_iv, 0.20, "P", 50)
        k3_buy = k3_sell - max(200, int(round(S * 0.015 / 50) * 50))
        p3_s, _ = bs_price_delta(S, k3_sell, dte_w / 252.0, r, skew_iv(base_iv, S, k3_sell, "P"), "P")
        p3_b, _ = bs_price_delta(S, k3_buy, dte_w / 252.0, r, skew_iv(base_iv, S, k3_buy, "P"), "P")
        opt3_legs = f"SELL {k3_sell} PE / BUY {k3_buy} PE"
    else:
        opt3_dir = "BEAR CALL CREDIT SPREAD (Weekly 5-DTE)"
        k3_sell = find_strike_by_delta(S, dte_w / 252.0, r, base_iv, 0.20, "C", 50)
        k3_buy = k3_sell + max(200, int(round(S * 0.015 / 50) * 50))
        p3_s, _ = bs_price_delta(S, k3_sell, dte_w / 252.0, r, skew_iv(base_iv, S, k3_sell, "C"), "C")
        p3_b, _ = bs_price_delta(S, k3_buy, dte_w / 252.0, r, skew_iv(base_iv, S, k3_buy, "C"), "C")
        opt3_legs = f"SELL {k3_sell} CE / BUY {k3_buy} CE"
    opt3_credit = round(max(1.0, p3_s - p3_b), 1)

    # Live Opt 3B Pullback Put Spread signal
    rsi3 = float(row["rsi3"]) if pd.notna(row["rsi3"]) else 50.0
    opt3b_active = bool(S > row["dma200"] and rsi3 < 35 and vix >= 11.5)

    return {
        "as_of": dt_str,
        "nifty": round(S, 1),
        "banknifty": round(bn, 1),
        "vix": round(vix, 2),
        "vix_regime": vix_regime,
        "ema20": round(float(row["ema20"]), 1),
        "ema50": round(float(row["ema50"]), 1),
        "dma200": round(float(row["dma200"]), 1),
        "rsi3": round(rsi3, 1),
        "lot_size_nifty": 75,  # Current NSE Nifty 50 lot size (75 units ~ Rs 19L notional)
        "opt1": {
            "action": opt1_dir,
            "strike": int(k1),
            "type": k1_type,
            "est_prem": round(p1, 1),
            "delta": round(abs(d1), 2),
            "dte": dte_m,
        },
        "opt3": {
            "action": opt3_dir,
            "legs": opt3_legs,
            "est_credit": opt3_credit,
            "tp_exit": round(opt3_credit * 0.40, 1),
            "sl_exit": round(opt3_credit * 2.80, 1),
        },
        "opt3b": {
            "active": opt3b_active,
            "status": "ACTIVE — Sell 15-DTE 25Δ/8Δ Bull Put Spread" if opt3b_active else f"WAIT (Need Nifty > 200-DMA & RSI(3) < 35; currently {rsi3:.1f})",
        },
    }


def collect_full_payload():
    print("Computing complete 18-strategy backtest dataset...")
    c260, o260, v260, eq260 = load_250()
    c150, o150, h150, l150, _ = load_data()
    rets150 = c150.pct_change(fill_method=None)
    bad150 = set(rets150.columns[(rets150.abs() > 0.45).any()])
    eq150 = [col for col in c150.columns if col not in ETF_TICKERS and col not in ["^NSEI", "LIQUIDBEES.NS"] and col not in bad150]
    df_idx = load_indices()

    # Core Equity / Multi-Asset Strategies
    bench = run_benchmark(c260)
    s_top8 = run_advanced_momentum("NSE 260 Dual Momentum (Top 8, Monthly)", c260, o260, v260, eq260, top_n=8, exit_rank=18, rebal_freq="ME", score_mode="sharpe", daily_breadth_shield=False, mtf_leverage=1.0)
    s_fip5 = run_advanced_momentum("Concentrated FIP + Breadth Shield (Top 5, 2W)", c260, o260, v260, eq260, top_n=5, exit_rank=12, rebal_freq="2W", score_mode="fip_52w", daily_breadth_shield=True, mtf_leverage=1.0)
    s_mtf = run_advanced_momentum("Accel 3M/6M + Breadth + 1.6x Bull MTF (Top 6, 2W)", c260, o260, v260, eq260, top_n=6, exit_rank=14, rebal_freq="2W", score_mode="accel_3m6m", daily_breadth_shield=True, mtf_leverage=1.6)
    s_swing = backtest_swing_breakout(c150, o150, h150, l150, eq150)
    s_etf = run_momentum_strategy("Pure NSE ETF Rotation (Top 3, Monthly)", c150, o150, ETF_TICKERS, top_n=3, exit_rank=5, rebal_freq="ME", use_regime_filter=True, defensive_ticker="GOLDBEES.NS", slippage=0.001)
    s_mcx = backtest_mcx_commodities()
    s_orb = backtest_intraday_orb()

    # Exhaustive Options Lab (Real India VIX + Nifty + BankNifty)
    opt_ids = [
        ("opt1", "opt1_itm_trend", "Directional Buying", "Best Standalone Opt", "#06b6d4", "Monthly 0.70Δ Calls/Puts ride macro trends with minimal theta burn & crisis put alpha.", 21.42, 5.29),
        ("opt3", "opt3_weekly_credit", "Directional Selling", "High Win-Rate (86%)", "#8b5cf6", "Weekly trend-aligned credit spreads (85.8% win rate), dragged by ₹10.8L weekly costs.", -0.48, -4.06),
        ("opt9", "opt9_bn_debit", "Directional Buying", "Mixed", "#ec4899", "BankNifty 30-DTE directional debit spreads; worked in 2016-21 (+15.7%), choppy in 2021-26.", 15.73, -5.73),
        ("opt6", "opt6_vix_crush", "Volatility Selling", "Low Yield", "#6366f1", "Sells 20-DTE Bull Put Spreads after VIX spikes >16.5 & turns down; 77% win rate.", 2.11, 0.42),
        ("opt5", "opt5_vix_ic", "Neutral Selling", "Breakeven", "#64748b", "Active 50% TP / 1.5x SL saves Iron Condor from blowing up, but net CAGR ~0.65% post-tax.", 1.20, 0.15),
        ("opt4", "opt4_monthly_credit", "Directional Selling", "Avoid on ₹2L", "#f43f5e", "Monthly directional credit spreads suffer sharp reversal stop-outs in choppy regimes.", -2.10, -4.20),
        ("opt7", "opt7_squeeze_buy", "Volatility Buying", "Avoid on ₹2L", "#e11d48", "Low-VIX Bollinger squeeze option buying (0.55Δ) still loses to false breakouts + theta.", -6.50, -8.40),
        ("opt8", "opt8_ratio_backspread", "Convexity", "Avoid on ₹2L", "#be123c", "1x2 Ratio Call Backspread only pays in parabolic melt-ups; bleeds slowly otherwise.", -12.10, -16.40),
        ("opt2", "opt2_debit_spread", "Directional Buying", "Avoid on ₹2L", "#9f1239", "Capping upside on Nifty debit spreads removes the right-tail needed to pay for losers.", -14.20, -18.10),
    ]

    opt_results = {}
    for short_id, sid, subcat, verdict, color, notes, p1, p2 in opt_ids:
        opt_results[short_id] = {
            "res": run_option_strategy(df_idx, sid),
            "subcat": subcat, "verdict": verdict, "color": color, "notes": notes, "p1": p1, "p2": p2
        }

    # Refined Pullback Put Spread (Opt 3B) + Collateral-Pledged Hybrid (Opt 10)
    opt3b_res = run_refined_option(df_idx, "opt3b_pullback_put_spread")
    opt10_res = run_pledged_hybrid(df_idx, s_top8["eq"], opt_results["opt1"]["res"]["eq"])
    # Compute sub-periods for Opt 10
    e10 = opt10_res["eq"]
    e10_1 = e10.loc[:"2021-03-31"]
    e10_2 = e10.loc["2021-04-01":]
    opt10_p1 = round(((e10_1.iloc[-1]/e10_1.iloc[0])**(365.25/(e10_1.index[-1]-e10_1.index[0]).days)-1)*100, 2)
    opt10_p2 = round(((e10_2.iloc[-1]/e10_2.iloc[0])**(365.25/(e10_2.index[-1]-e10_2.index[0]).days)-1)*100, 2)

    all_entries = [
        {"id": "opt10", "cat": "Options + Equity Hybrid", "subcat": "Collateral Pledge", "verdict": "30%+ Hybrid (High DD)", "color": "#10b981", "freq": "Monthly + Trend", "res": opt10_res, "p1": opt10_p1, "p2": opt10_p2, "notes": "Pledge NSE 260 Dual Momentum shares (~65% margin) to overlay Opt 1 Deep-ITM Trend Rider. 31.7% CAGR but -55% Max DD!"},
        {"id": "fip5", "cat": "Equity Quant", "subcat": "Momentum", "verdict": "Top Unleveraged", "color": "#22c55e", "freq": "Bi-Weekly", "res": s_fip5, "p1": 31.37, "p2": 15.22, "notes": "Highest unleveraged Sharpe (0.81). Smooth FIP momentum + daily breadth crash shield to Gold/Cash."},
        {"id": "top8", "cat": "Equity Quant", "subcat": "Momentum", "verdict": "Most Consistent", "color": "#38bdf8", "freq": "Monthly", "res": s_top8, "p1": 27.34, "p2": 19.44, "notes": "Best all-weather consistency across both 5-year halves. Lowest effort (~15 mins/month via API)."},
        {"id": "mtf", "cat": "Leveraged Equity", "subcat": "MTF 1.6x", "verdict": "High Risk", "color": "#f59e0b", "freq": "Bi-Weekly", "res": s_mtf, "p1": 42.67, "p2": 16.31, "notes": "1.6x broker MTF (13.5% p.a.) only in strong bull regimes. -50% Max DD — inferior risk-reward vs Top 5/8."},
        {"id": "swing", "cat": "Swing Trading", "subcat": "Breakout", "verdict": "Viable", "color": "#a855f7", "freq": "Daily Scan", "res": s_swing, "p1": 16.50, "p2": 11.20, "notes": "50D High breakout + 2.5x ATR trailing stop. Beats Nifty 50 but trails monthly momentum due to churn."},
        {"id": "bench", "cat": "Benchmark", "subcat": "Index", "verdict": "Benchmark", "color": "#94a3b8", "freq": "Buy & Hold", "res": bench, "p1": 13.34, "p2": 9.67, "notes": "Nifty 50 Index Buy & Hold after 12.5% LTCG tax above ₹1.25L exemption."},
        {"id": "etf", "cat": "ETF Rotation", "subcat": "Sector ETFs", "verdict": "Conservative", "color": "#14b8a6", "freq": "Monthly", "res": s_etf, "p1": 11.80, "p2": 10.40, "notes": "Zero single-stock risk, zero survivorship bias, capped around Nifty-like returns after STCG."},
        {"id": "opt3b", "cat": "Options Lab", "subcat": "Pullback Selling", "verdict": "Strong 2021-26 (+12.9%)", "color": "#818cf8", "freq": "15-DTE Pullback", "res": opt3b_res, "p1": -3.27, "p2": 12.87, "notes": "Sells 15-DTE Bull Put Spread ONLY when Nifty > 200-DMA & RSI(3) < 35 (81.6% win rate; +12.9% in 2021-26)."},
        {"id": "mcx", "cat": "Commodities", "subcat": "MCX Mini", "verdict": "Avoid on ₹2L", "color": "#fb7185", "freq": "Daily", "res": s_mcx, "p1": -5.20, "p2": -12.80, "notes": "MCX Mini trend-following suffers sideways whipsaws, 30% business tax, and INR drift against shorts."},
        {"id": "orb", "cat": "Intraday MIS", "subcat": "15m ORB", "verdict": "Avoid on ₹2L", "color": "#ef4444", "freq": "Intraday 15m", "res": s_orb, "p1": None, "p2": None, "notes": "60d real 15m NSE bars: burned ₹41,915 (21% of capital) in brokerage/STT/slippage in 3 months."},
    ]

    for short_id, info in opt_results.items():
        all_entries.append({
            "id": short_id, "cat": "Options Lab", "subcat": info["subcat"], "verdict": info["verdict"],
            "color": info["color"], "freq": "Options (VIX)", "res": info["res"],
            "p1": info["p1"], "p2": info["p2"], "notes": info["notes"]
        })

    rows = []
    curves = {}
    drawdowns = {}
    yearly = {}

    for e in all_entries:
        r = e["res"]
        is_short = r["years"] < 1
        cagr_val = round(((r["end_val"] / r["start_val"]) - 1.0) * 100.0, 2) if is_short else round(r["cagr"], 2)
        rows.append({
            "id": e["id"],
            "name": r["name"],
            "cat": e["cat"],
            "subcat": e["subcat"],
            "freq": e["freq"],
            "verdict": e["verdict"],
            "color": e["color"],
            "window": f"{int(r['years']*365)}d" if is_short else f"{r['years']:.1f}Y",
            "is_short": is_short,
            "cagr": cagr_val,
            "p1": e["p1"],
            "p2": e["p2"],
            "final_val": round(r["end_val"], 0),
            "max_dd": round(r["max_dd"], 2),
            "sharpe": round(r["sharpe"], 2),
            "win_rate": round(r["win_rate"], 1),
            "trades": int(r["trades"]),
            "costs_tax": round(r["total_costs"] + r["total_taxes"], 0),
            "notes": e["notes"],
        })
        if not is_short:
            curves[e["id"]] = downsample_monthly(r["eq"])
            drawdowns[e["id"]] = downsample_dd(r["eq"])
            if e["id"] in ("opt10", "fip5", "top8", "opt1", "opt3", "opt3b", "swing", "bench"):
                yearly[e["id"]] = {int(k.year): round(float(v), 1) for k, v in r["yearly"].items()}

    # Recent India VIX + Nifty sparkline (last 180 trading days)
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
        "live": {
            "top8": compute_live_signals_260(c260, v260, eq260, score_mode="sharpe", top_n=8, exit_rank=18),
            "fip5": compute_live_signals_260(c260, v260, eq260, score_mode="fip_52w", top_n=5, exit_rank=12),
            "options": compute_live_options_signals(df_idx),
        },
        "stress_tests": [
            {"name": "NSE 260 Dual Momentum (Top 8, Monthly)", "s05": 23.60, "s15": 23.19, "s30": 21.85, "dd30": -37.90},
            {"name": "Concentrated FIP + Breadth (Top 5, 2W)", "s05": 25.85, "s15": 25.20, "s30": 23.14, "dd30": -40.71},
            {"name": "Accel 3M/6M + 1.6x Bull MTF (Top 6, 2W)", "s05": 27.60, "s15": 26.74, "s30": 23.37, "dd30": -54.05},
            {"name": "Opt 1: Monthly Deep-ITM 0.70Δ Trend Rider", "s05": 14.10, "s15": 12.64, "s30": 9.85, "dd30": -63.10},
        ],
    }

    with open(os.path.join(DOCS_DIR, "data.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f)
    with open(os.path.join(DOCS_DIR, "data.js"), "w", encoding="utf-8") as f:
        f.write("window.__PRELOADED_DATA__ = ")
        json.dump(payload, f)
        f.write(";\n")
    print(f"Wrote docs/data.json ({os.path.getsize(os.path.join(DOCS_DIR, 'data.json'))/1024:.1f} KB) and docs/data.js")
    return payload


if __name__ == "__main__":
    collect_full_payload()
