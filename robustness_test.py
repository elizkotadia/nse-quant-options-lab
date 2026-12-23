"""
Data quality audit + Robustness, Sensitivity, Out-of-Sample, and Stress Tests
for the top-performing Dual Momentum programmatic strategy.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from backtest_engine import (
    load_data, run_momentum_strategy, run_benchmark,
    ETF_TICKERS, NIFTY50_TICKERS, DATA_DIR
)

OUT_DIR = "/Users/eliz.kotadia/.gemini/antigravity/scratch/indian_algo_backtest/output"
os.makedirs(OUT_DIR, exist_ok=True)


def audit_data(close):
    print("=== DATA QUALITY AUDIT ===")
    nifty = close["^NSEI"].dropna()
    print(f"Nifty 50 start ({nifty.index[0].date()}): {nifty.iloc[0]:.1f} | end ({nifty.index[-1].date()}): {nifty.iloc[-1]:.1f}")
    # Check for suspicious single-day returns (> 40% or < -40%) in equities
    rets = close.pct_change(fill_method=None)
    anomalies = (rets.abs() > 0.40).sum()
    anomalies = anomalies[anomalies > 0]
    print(f"Tickers with >40% single-day jumps (possible unadjusted splits/corporate actions): {len(anomalies)}")
    if len(anomalies) > 0:
        for t in anomalies.index[:10]:
            bad_dates = rets.index[rets[t].abs() > 0.40]
            vals = [f"{d.date()} ({rets.loc[d, t]*100:+.1f}%)" for d in bad_dates[:3]]
            print(f"  {t}: {', '.join(vals)}")
    # Check 2025-2026 Nifty behavior
    n25 = nifty.loc["2025-01-01":]
    print(f"Nifty 2025-2026: start={n25.iloc[0]:.1f}, max={n25.max():.1f} ({n25.idxmax().date()}), min={n25.min():.1f} ({n25.idxmin().date()}), end={n25.iloc[-1]:.1f}")
    print()


def main():
    close, open_, high, low, vol = load_data()
    audit_data(close)

    # Filter out any ticker with >45% single-day unadjusted split anomaly to keep backtest 100% clean
    rets = close.pct_change(fill_method=None)
    bad_tickers = set(rets.columns[(rets.abs() > 0.45).any()])
    all_equities = [
        c for c in close.columns
        if c not in ETF_TICKERS and c not in ["^NSEI", "LIQUIDBEES.NS"] and c not in bad_tickers
    ]
    print(f"Clean universe after removing {len(bad_tickers)} anomaly tickers: {len(all_equities)} equities\n")

    # 1. Parameter Sensitivity Grid (proving it's NOT overfit to one magic setting)
    print("=== 1. PARAMETER SENSITIVITY (CLEAN UNIVERSE, 2016-2026, POST-TAX & POST-COST) ===")
    print(f"{'Top N':>5} | {'Exit':>4} | {'Freq':>4} | {'TSL':>5} | {'Post-Tax CAGR':>13} | {'Max DD':>8} | {'Sharpe':>6} | {'Calmar':>6} | {'Final Value':>12}")
    print("-" * 82)
    best_res = None
    for top_n, exit_r in [(5, 12), (6, 15), (8, 18), (10, 20)]:
        for freq, tsl in [("ME", None), ("ME", 0.15), ("2W", 0.12)]:
            r = run_momentum_strategy(
                f"N={top_n},E={exit_r},{freq},TSL={tsl}",
                close, open_, all_equities,
                top_n=top_n, exit_rank=exit_r, rebal_freq=freq,
                use_regime_filter=True, defensive_ticker="GOLDBEES.NS",
                trailing_stop_pct=tsl, slippage=0.001
            )
            tsl_s = f"{int(tsl*100)}%" if tsl else "None"
            print(f"{top_n:>5d} | {exit_r:>4d} | {freq:>4s} | {tsl_s:>5s} | {r['cagr']:>12.2f}% | {r['max_dd']:>7.2f}% | {r['sharpe']:>6.2f} | {r['calmar']:>6.2f} | Rs{r['end_val']:>9,.0f}")
            if top_n == 6 and exit_r == 15 and freq == "ME" and tsl == 0.15:
                best_res = r

    # 2. Slippage & Cost Stress Test on recommended config (Top 6, Exit 15, Monthly, 15% TSL)
    print("\n=== 2. SLIPPAGE STRESS TEST (Top 6, Exit 15, Monthly, 15% TSL) ===")
    for slip in [0.0005, 0.001, 0.002, 0.003]:
        r = run_momentum_strategy(
            f"Slippage {slip*100:.2f}%", close, open_, all_equities,
            top_n=6, exit_rank=15, rebal_freq="ME",
            use_regime_filter=True, defensive_ticker="GOLDBEES.NS",
            trailing_stop_pct=0.15, slippage=slip
        )
        print(f"Slippage {slip*100:.2f}%/leg -> Post-Tax CAGR: {r['cagr']:.2f}% | Max DD: {r['max_dd']:.2f}% | Final: Rs {r['end_val']:,.0f} | Costs+Tax: Rs {r['total_costs']+r['total_taxes']:,.0f}")

    # 3. Walk-Forward / Sub-Period Split (In-Sample 2016-2021 vs Out-of-Sample 2021-2026)
    print("\n=== 3. SUB-PERIOD ROBUSTNESS (5-YEAR SPLITS) ===")
    for label, s_dt, e_dt in [
        ("Period 1 (2016-04 to 2021-03)", "2016-04-01", "2021-03-31"),
        ("Period 2 (2021-04 to 2026-12)", "2021-04-01", "2026-12-31"),
        ("Full 10.7Y (2016-04 to 2026-12)", "2016-04-01", "2026-12-31"),
    ]:
        c_sub = close.loc[:e_dt]
        o_sub = open_.loc[:e_dt]
        r_strat = run_momentum_strategy(
            label, c_sub, o_sub, all_equities, start_date=s_dt,
            top_n=6, exit_rank=15, rebal_freq="ME",
            use_regime_filter=True, defensive_ticker="GOLDBEES.NS",
            trailing_stop_pct=0.15, slippage=0.001
        )
        r_bench = run_benchmark(c_sub, start_date=s_dt)
        print(f"{label:<32} | Strategy: {r_strat['cagr']:>6.2f}% CAGR (DD {r_strat['max_dd']:>6.2f}%) | Nifty 50: {r_bench['cagr']:>6.2f}% CAGR (DD {r_bench['max_dd']:>6.2f}%)")

    # 4. Generate Equity Curve + Drawdown Chart
    bench = run_benchmark(close)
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

    eq_s = best_res["eq"] / 1e5  # in Lakhs
    eq_b = bench["eq"] / 1e5

    ax1.plot(eq_s.index, eq_s, color="#22c55e", linewidth=2.0, label=f"Dual Momentum (Top 6, 15% TSL) — {best_res['cagr']:.1f}% Post-Tax CAGR (₹{best_res['end_val']/1e5:.2f}L)")
    ax1.plot(eq_b.index, eq_b, color="#94a3b8", linewidth=1.6, linestyle="--", label=f"Nifty 50 Buy & Hold — {bench['cagr']:.1f}% Post-Tax CAGR (₹{bench['end_val']/1e5:.2f}L)")
    ax1.set_title("₹2,00,000 Programmatic Strategy Backtest (Net of Brokerage, STT, DP, Slippage & Indian FY Taxes)", color="#f8fafc", fontsize=12, fontweight="bold", pad=12)
    ax1.set_ylabel("Portfolio Value (₹ Lakhs)", color="#cbd5e1")
    ax1.legend(loc="upper left", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")

    dd_s = (best_res["eq"] / best_res["eq"].cummax() - 1.0) * 100
    dd_b = (bench["eq"] / bench["eq"].cummax() - 1.0) * 100
    ax2.fill_between(dd_s.index, dd_s, 0, color="#ef4444", alpha=0.35, label=f"Strategy DD (Max {best_res['max_dd']:.1f}%)")
    ax2.plot(dd_b.index, dd_b, color="#94a3b8", linewidth=1.0, alpha=0.8, label=f"Nifty 50 DD (Max {bench['max_dd']:.1f}%)")
    ax2.set_ylabel("Drawdown (%)", color="#cbd5e1")
    ax2.legend(loc="lower left", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")

    plt.tight_layout()
    chart_path = os.path.join(OUT_DIR, "backtest_equity_curve.png")
    plt.savefig(chart_path, dpi=150)
    print(f"\nSaved chart to: {chart_path}")


if __name__ == "__main__":
    main()
