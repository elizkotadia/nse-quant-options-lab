"""
Final clean validation & chart for the winning Dual Momentum Strategy:
- Top 8 stocks, Exit Rank 18, Monthly Rebalance, Nifty 200-DMA Regime Filter -> GOLDBEES
- Fixes Yahoo Finance's 1-day ETF split glitch on 2019-12-19/20
- Outputs slippage stress test, sub-period walk-forward, calendar-year breakdown, and equity chart.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from backtest_engine import load_data, run_momentum_strategy, run_benchmark, ETF_TICKERS

OUT_DIR = "/Users/eliz.kotadia/.gemini/antigravity/scratch/indian_algo_backtest/output"
os.makedirs(OUT_DIR, exist_ok=True)


def clean_etf_glitch(df: pd.DataFrame) -> pd.DataFrame:
    """Fix Yahoo Finance's known 1-day split glitch on Nippon ETFs (Dec 19-20, 2019)."""
    df = df.copy()
    for t in ["GOLDBEES.NS", "NIFTYBEES.NS", "BANKBEES.NS", "PSUBNKBEES.NS"]:
        if t in df.columns:
            rets = df[t].pct_change(fill_method=None)
            bad = rets.abs() > 0.50
            if bad.any():
                # Mask the single-day glitch and linearly interpolate
                glitch_idx = df.index[bad]
                for idx in glitch_idx:
                    pos = df.index.get_loc(idx)
                    if pos > 0 and pos < len(df) - 1:
                        prev_v = df[t].iloc[pos - 1]
                        next_v = df[t].iloc[pos + 1]
                        if abs(next_v / prev_v - 1.0) < 0.15:
                            df.iloc[pos, df.columns.get_loc(t)] = (prev_v + next_v) / 2.0
    return df


def main():
    close, open_, high, low, vol = load_data()
    close = clean_etf_glitch(close)
    open_ = clean_etf_glitch(open_)

    # Remove stocks with >45% single-day corporate-action data glitches
    rets = close.pct_change(fill_method=None)
    bad_tickers = set(rets.columns[(rets.abs() > 0.45).any()])
    all_equities = [
        c for c in close.columns
        if c not in ETF_TICKERS and c not in ["^NSEI", "LIQUIDBEES.NS"] and c not in bad_tickers
    ]

    # Run winning config: Top 8, Exit 18, Monthly, Nifty 200-DMA -> GOLDBEES
    res = run_momentum_strategy(
        "Dual Momentum (Top 8, Exit 18, Monthly)",
        close, open_, all_equities,
        top_n=8, exit_rank=18, rebal_freq="ME",
        use_regime_filter=True, defensive_ticker="GOLDBEES.NS",
        trailing_stop_pct=None, slippage=0.001
    )
    bench = run_benchmark(close)

    print("=== WINNING STRATEGY: DUAL MOMENTUM (TOP 8, EXIT 18, MONTHLY) ===")
    print(f"Start Capital : Rs {res['start_val']:,.0f} (2016-04-01)")
    print(f"Final Value   : Rs {res['end_val']:,.0f} ({close.index[-1].date()})  [vs Nifty 50: Rs {bench['end_val']:,.0f}]")
    print(f"Post-Tax CAGR : {res['cagr']:.2f}%  [vs Nifty 50: {bench['cagr']:.2f}%]")
    print(f"Max Drawdown  : {res['max_dd']:.2f}%  [vs Nifty 50: {bench['max_dd']:.2f}%]")
    print(f"Sharpe Ratio  : {res['sharpe']:.2f}  | Sortino: {res['sortino']:.2f} | Calmar: {res['calmar']:.2f}")
    print(f"Total Trades  : {res['trades']} (~{res['trades']/res['years']:.1f}/year) | Win Rate: {res['win_rate']:.1f}%")
    print(f"Total Costs   : Rs {res['total_costs']:,.0f} (STT + Stamp + Exch/SEBI/GST + DP + 0.10% Slippage)")
    print(f"Total Taxes   : Rs {res['total_taxes']:,.0f} (Indian FY STCG 20% + LTCG 12.5%)")

    print("\n=== SLIPPAGE STRESS TEST (TOP 8, EXIT 18, MONTHLY) ===")
    for slip in [0.0005, 0.001, 0.002, 0.003]:
        r = run_momentum_strategy(
            f"Slip {slip*100:.2f}%", close, open_, all_equities,
            top_n=8, exit_rank=18, rebal_freq="ME",
            use_regime_filter=True, defensive_ticker="GOLDBEES.NS",
            trailing_stop_pct=None, slippage=slip
        )
        print(f"Slippage {slip*100:.2f}%/leg -> Post-Tax CAGR: {r['cagr']:.2f}% | Max DD: {r['max_dd']:.2f}% | Final: Rs {r['end_val']:,.0f}")

    print("\n=== SUB-PERIOD WALK-FORWARD (5-YEAR SPLITS) ===")
    for label, s_dt, e_dt in [
        ("Period 1 (2016-04 to 2021-03)", "2016-04-01", "2021-03-31"),
        ("Period 2 (2021-04 to 2026-12)", "2021-04-01", "2026-12-31"),
        ("Full 10.7Y (2016-04 to 2026-12)", "2016-04-01", "2026-12-31"),
    ]:
        c_sub = close.loc[:e_dt]
        o_sub = open_.loc[:e_dt]
        r_s = run_momentum_strategy(
            label, c_sub, o_sub, all_equities, start_date=s_dt,
            top_n=8, exit_rank=18, rebal_freq="ME",
            use_regime_filter=True, defensive_ticker="GOLDBEES.NS",
            trailing_stop_pct=None, slippage=0.001
        )
        r_b = run_benchmark(c_sub, start_date=s_dt)
        print(f"{label:<32} | Strategy: {r_s['cagr']:>6.2f}% CAGR (DD {r_s['max_dd']:>6.2f}%) | Nifty 50: {r_b['cagr']:>6.2f}% CAGR (DD {r_b['max_dd']:>6.2f}%)")

    print("\n=== CALENDAR YEAR POST-TAX RETURNS (%) ===")
    yr_df = pd.DataFrame({
        "Dual Momentum (Top 8)": res["yearly"],
        "Nifty 50 (B&H)": bench["yearly"],
    })
    yr_df.index = yr_df.index.year
    print(yr_df.round(1).to_string())

    # Plot updated chart
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw={"height_ratios": [3, 1.2]}, sharex=True)
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#475569")
        ax.spines["bottom"].set_color("#475569")
        ax.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")

    eq_s = res["eq"] / 1e5
    eq_b = bench["eq"] / 1e5

    ax1.plot(eq_s.index, eq_s, color="#22c55e", linewidth=2.2, label=f"Dual Momentum (Top 8, Monthly) — {res['cagr']:.2f}% Post-Tax CAGR (Rs {res['end_val']/1e5:.2f}L)")
    ax1.plot(eq_b.index, eq_b, color="#94a3b8", linewidth=1.6, linestyle="--", label=f"Nifty 50 Buy & Hold — {bench['cagr']:.2f}% Post-Tax CAGR (Rs {bench['end_val']/1e5:.2f}L)")
    ax1.set_title("Rs 2,00,000 Programmatic Strategy Backtest (Net of STT, DP, Slippage & Indian FY Taxes)", color="#f8fafc", fontsize=12, fontweight="bold", pad=12)
    ax1.set_ylabel("Portfolio Value (Rs Lakhs)", color="#cbd5e1")
    ax1.legend(loc="upper left", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")

    dd_s = (res["eq"] / res["eq"].cummax() - 1.0) * 100
    dd_b = (bench["eq"] / bench["eq"].cummax() - 1.0) * 100
    ax2.fill_between(dd_s.index, dd_s, 0, color="#ef4444", alpha=0.35, label=f"Strategy Drawdown (Max {res['max_dd']:.1f}%)")
    ax2.plot(dd_b.index, dd_b, color="#94a3b8", linewidth=1.0, alpha=0.8, label=f"Nifty 50 Drawdown (Max {bench['max_dd']:.1f}%)")
    ax2.set_ylabel("Drawdown (%)", color="#cbd5e1")
    ax2.legend(loc="lower left", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")

    plt.tight_layout()
    chart_path = os.path.join(OUT_DIR, "backtest_equity_curve.png")
    plt.savefig(chart_path, dpi=150)
    print(f"\nSaved chart to: {chart_path}")


if __name__ == "__main__":
    main()
