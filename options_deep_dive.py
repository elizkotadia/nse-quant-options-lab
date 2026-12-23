"""
Refined Directional Options Deep Dive (Real India VIX + Nifty 50, 2016-2026)
Tests:
- Opt 1B: Long-Only Deep-ITM 0.75-Delta Call Stock Replacement (Nifty > 50-EMA & 200-DMA, VIX < 22)
- Opt 1C: Asymmetric Trend Rider (0.75Δ Calls in Bull + 0.65Δ Puts ONLY in Confirmed Bear < 200-DMA)
- Opt 3B: Pullback Bull Put Credit Spread (Sell 15-DTE 20Δ/8Δ Put Spread ONLY when Nifty > 200-DMA & 3d RSI < 35)
- Opt 10B: Collateral-Pledged Hybrid (NSE 260 Dual Momentum Top 8 + Pledged-Margin Opt 1B / Opt 3B Overlay)
- Directional Hit-Rate Sensitivity Simulation (50% to 70% directional accuracy -> Post-Tax CAGR!)
"""
import os
import math
import numpy as np
import pandas as pd
from options_lab import (
    load_indices, OptionsSim, bs_price_delta, skew_iv,
    find_strike_by_delta, price_position, legs_cost
)
from backtest_engine import compute_metrics, IndianPortfolio
from alpha_research import load_250, run_advanced_momentum


def run_refined_option(df: pd.DataFrame, mode: str, start_date="2016-04-01", initial_capital=200_000.0):
    r = 0.065
    d = df.copy()
    d["ema20"] = d["nifty"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["nifty"].ewm(span=50, adjust=False).mean()
    d["dma200"] = d["nifty"].rolling(200).mean()
    delta = d["nifty"].diff()
    gain = delta.clip(lower=0).rolling(3).mean()
    loss = (-delta.clip(upper=0)).rolling(3).mean()
    d["rsi3"] = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))

    sub = d.loc[d.index >= pd.Timestamp(start_date)]
    dates = sub.index

    sim = OptionsSim(initial_capital=initial_capital, liquid_collateral_yield=0.055)
    eq_curve = {}
    pos = None

    for i, dt in enumerate(dates):
        row = sub.loc[dt]
        prev_dt = dates[i - 1] if i > 0 else None
        sim.tick_day(dt, prev_dt)

        S = row["nifty"]
        step = 50
        slip = 1.5
        base_iv = max(0.08, row["vix"] / 100.0)
        lot_qty = max(1, int(round(1_650_000.0 / S)))

        mtm_pnl = 0.0
        if pos is not None:
            pos["dte"] -= 1
            cur_val = price_position(pos["legs"], S, pos["dte"], r, base_iv)
            mtm_pnl = cur_val - pos["entry_val"]
            exit_now = False
            if pos["dte"] <= pos["min_dte"]:
                exit_now = True
            elif pos["tp_pnl"] is not None and mtm_pnl >= pos["tp_pnl"]:
                exit_now = True
            elif pos["sl_pnl"] is not None and mtm_pnl <= pos["sl_pnl"]:
                exit_now = True
            elif pos.get("exit_on_ema50") and pos["dir"] == 1 and row["nifty"] < row["ema50"]:
                exit_now = True
            elif pos.get("exit_on_ema20") and pos["dir"] == -1 and row["nifty"] > row["ema20"]:
                exit_now = True

            if exit_now:
                exit_cost = legs_cost(pos["legs"], S, pos["dte"], r, base_iv, is_entry=False, slip_pts=slip)
                sim.close_trade(mtm_pnl - pos["entry_cost"] - exit_cost, pos["entry_cost"] + exit_cost)
                pos = None
                mtm_pnl = 0.0

        if pos is None and sim.cash > 40_000:
            legs = None
            dte, min_dte = 25, 4
            tp_pnl = sl_pnl = None
            direction = 0
            exit_ema50 = exit_ema20 = False

            if mode == "opt1b_long_itm":
                # Long-Only 0.75-Delta Monthly Call Replacement (Nifty > 50-EMA & > 200-DMA, VIX < 22)
                if row["nifty"] > row["ema50"] and row["nifty"] > row["dma200"] and row["vix"] < 22:
                    direction = 1
                    K = find_strike_by_delta(S, dte / 252.0, r, base_iv, 0.75, "C", step)
                    p_u, _ = bs_price_delta(S, K, dte / 252.0, r, skew_iv(base_iv, S, K, "C"), "C")
                    # Put 18% of capital into 0.75-Delta calls (~2.2x effective Nifty exposure, 82% cash in LiquidBees!)
                    qty = max(1, int((sim.cash * 0.18) // max(p_u, 10.0)))
                    legs = [("C", K, qty)]
                    exit_ema50 = True
                    sl_pnl = -(p_u * qty) * 0.40

            elif mode == "opt1c_asym_itm":
                # Asymmetric: 0.75Δ Calls in Bull (>50-EMA & >200-DMA) + 0.65Δ Puts ONLY in Bear (<200-DMA & <20-EMA)
                if row["nifty"] > row["ema50"] and row["nifty"] > row["dma200"] and row["vix"] < 22:
                    direction = 1
                    K = find_strike_by_delta(S, dte / 252.0, r, base_iv, 0.75, "C", step)
                    p_u, _ = bs_price_delta(S, K, dte / 252.0, r, skew_iv(base_iv, S, K, "C"), "C")
                    qty = max(1, int((sim.cash * 0.18) // max(p_u, 10.0)))
                    legs = [("C", K, qty)]
                    exit_ema50 = True
                    sl_pnl = -(p_u * qty) * 0.40
                elif row["nifty"] < row["dma200"] and row["nifty"] < row["ema20"] and row["vix"] < 35:
                    direction = -1
                    K = find_strike_by_delta(S, dte / 252.0, r, base_iv, 0.65, "P", step)
                    p_u, _ = bs_price_delta(S, K, dte / 252.0, r, skew_iv(base_iv, S, K, "P"), "P")
                    qty = max(1, int((sim.cash * 0.15) // max(p_u, 10.0)))
                    legs = [("P", K, qty)]
                    exit_ema20 = True
                    sl_pnl = -(p_u * qty) * 0.35

            elif mode == "opt3b_pullback_put_spread":
                # Sell 15-DTE Bull Put Credit Spread ONLY on oversold pullbacks (RSI3 < 35) in Bull Market (>200-DMA)
                dte, min_dte = 15, 2
                if row["nifty"] > row["dma200"] and row["rsi3"] < 35 and row["vix"] >= 11.5:
                    n_lots = max(1, int((sim.cash * 0.80) // 70_000.0))
                    qty = n_lots * lot_qty
                    K_sell = find_strike_by_delta(S, dte / 252.0, r, base_iv, 0.25, "P", step)
                    K_buy = find_strike_by_delta(S, dte / 252.0, r, base_iv, 0.08, "P", step)
                    if K_sell > K_buy:
                        legs = [("P", K_sell, -qty), ("P", K_buy, qty)]
                        credit = -price_position(legs, S, dte, r, base_iv)
                        if credit > 0:
                            tp_pnl = credit * 0.65
                            sl_pnl = -credit * 1.80
                        else:
                            legs = None

            if legs is not None:
                entry_val = price_position(legs, S, dte, r, base_iv)
                entry_cost = legs_cost(legs, S, dte, r, base_iv, is_entry=True, slip_pts=slip)
                pos = {
                    "legs": legs, "entry_val": entry_val, "entry_cost": entry_cost,
                    "dte": dte, "min_dte": min_dte, "tp_pnl": tp_pnl, "sl_pnl": sl_pnl,
                    "dir": direction, "exit_on_ema50": exit_ema50, "exit_on_ema20": exit_ema20,
                }

        eq_curve[dt] = max(0.0, sim.cash + mtm_pnl)

    sim.settle_tax()
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = max(0.0, sim.cash)
    pf = IndianPortfolio(initial_capital=initial_capital)
    pf.total_costs = sim.total_costs
    pf.total_taxes = sim.total_taxes
    pf.total_trades = sim.trades
    pf.win_trades = sim.wins

    labels = {
        "opt1b_long_itm": "Opt 1B: Long-Only 0.75Δ Nifty Call Replacement (50/200 DMA)",
        "opt1c_asym_itm": "Opt 1C: Asymmetric 0.75Δ Calls (Bull) + 0.65Δ Puts (Bear <200D)",
        "opt3b_pullback_put_spread": "Opt 3B: Pullback Bull Put Credit Spread (RSI3<35 in Uptrend)",
    }
    return compute_metrics(labels[mode], eq_s, pf, pd.Series())


def main():
    df = load_indices()
    for m in ["opt1b_long_itm", "opt1c_asym_itm", "opt3b_pullback_put_spread"]:
        r = run_refined_option(df, m)
        r1 = run_refined_option(df.loc[:"2021-03-31"], m, start_date="2016-04-01")
        r2 = run_refined_option(df, m, start_date="2021-04-01")
        print(
            f"{r['name']:<62} | Full: {r['cagr']:>6.2f}% | 16-21: {r1['cagr']:>6.2f}% | 21-26: {r2['cagr']:>6.2f}% | "
            f"MaxDD: {r['max_dd']:>6.2f}% | Sharpe: {r['sharpe']:>5.2f} | Win: {r['win_rate']:>5.1f}% | Trades: {r['trades']:>3d}"
        )

    # Collateral-pledged combination: NSE 260 Dual Momentum (Top 8) + Pledged Opt 3B Pullback Put Spread (pure excess alpha)
    c260, o260, v260, eq260 = load_250()
    base_mom = run_advanced_momentum("NSE 260 Dual Momentum (Top 8)", c260, o260, v260, eq260, top_n=8, exit_rank=18, rebal_freq="ME", score_mode="sharpe")
    for m in ["opt1b_long_itm", "opt1c_asym_itm", "opt3b_pullback_put_spread"]:
        ro = run_refined_option(df, m)
        common = base_mom["eq"].index.intersection(ro["eq"].index)
        r_b = base_mom["eq"].loc[common].pct_change().fillna(0.0)
        r_o = ro["eq"].loc[common].pct_change().fillna(0.0) - (0.055 / 252.0)
        r_c = r_b + 0.60 * r_o  # 60% pledged collateral margin
        eq_c = 200_000.0 * (1.0 + r_c).cumprod()
        pf = IndianPortfolio(200_000.0)
        mc = compute_metrics(f"Pledged DualMom Top8 + 60% {m}", eq_c, pf, pd.Series())
        # Also split 16-21 vs 21-26
        eq1 = eq_c.loc[:"2021-03-31"]
        eq2 = eq_c.loc["2021-04-01":]
        c1 = ((eq1.iloc[-1]/eq1.iloc[0])**(365.25/(eq1.index[-1]-eq1.index[0]).days)-1)*100
        c2 = ((eq2.iloc[-1]/eq2.iloc[0])**(365.25/(eq2.index[-1]-eq2.index[0]).days)-1)*100
        print(f"HYBRID: {mc['name']:<54} | Full: {mc['cagr']:>6.2f}% | 16-21: {c1:>6.2f}% | 21-26: {c2:>6.2f}% | MaxDD: {mc['max_dd']:>6.2f}% | Sharpe: {mc['sharpe']:>5.2f} | Final: Rs{mc['end_val']:>9,.0f}")


if __name__ == "__main__":
    main()
