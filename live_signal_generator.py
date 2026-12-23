"""
Live Monthly Signal Generator for Indian Programmatic Execution (NSE)
Run on the last trading day of each month after 3:30 PM IST.
Generates exact target holdings & integer share quantities for Rs 2,00,000 capital
ready to dispatch via Zerodha Kite Connect / Dhan / Fyers / Angel One API.
"""
import os
import numpy as np
import pandas as pd
from backtest_engine import load_data, ETF_TICKERS

CAPITAL = 200_000.0
TOP_N = 8
EXIT_RANK = 18


def generate_live_signals(capital=CAPITAL, top_n=TOP_N):
    close, _, _, _, _ = load_data()
    rets = close.pct_change(fill_method=None)
    bad_tickers = set(rets.columns[(rets.abs() > 0.45).any()])
    universe = [
        c for c in close.columns
        if c not in ETF_TICKERS and c not in ["^NSEI", "LIQUIDBEES.NS"] and c not in bad_tickers
    ]

    c_u = close[universe]
    dt = close.index[-1]

    nifty = close["^NSEI"]
    nifty_now = nifty.loc[dt]
    nifty_dma200 = nifty.rolling(200, min_periods=180).mean().loc[dt]
    gold_now = close["GOLDBEES.NS"].loc[dt]
    gold_dma200 = close["GOLDBEES.NS"].rolling(200, min_periods=180).mean().loc[dt]

    print(f"=== LIVE SIGNAL REPORT ({dt.date()}) | Capital: Rs {capital:,.0f} ===")
    print(f"Nifty 50: {nifty_now:.1f} vs 200-DMA: {nifty_dma200:.1f} -> Regime: {'BULL (Equity)' if nifty_now > nifty_dma200 else 'BEAR (Defensive)'}")
    print(f"GOLDBEES: {gold_now:.2f} vs 200-DMA: {gold_dma200:.2f}")
    print()

    if nifty_now < nifty_dma200:
        if gold_now > gold_dma200:
            qty = int((capital * 0.98) // gold_now)
            print(f"DEFENSIVE ALLOCATION: Buy {qty} shares of GOLDBEES.NS (~Rs {qty*gold_now:,.0f})")
        else:
            print("DEFENSIVE ALLOCATION: Hold 100% in LIQUIDBEES / Cash")
        return

    dma200 = c_u.rolling(200, min_periods=180).mean().loc[dt]
    dma50 = c_u.rolling(50, min_periods=45).mean().loc[dt]
    ret6m = c_u.pct_change(126, fill_method=None).loc[dt]
    ret12m = c_u.pct_change(252, fill_method=None).loc[dt]
    vol6m = (c_u.pct_change(fill_method=None).rolling(126, min_periods=100).std() * np.sqrt(252)).loc[dt]
    vol12m = (c_u.pct_change(fill_method=None).rolling(252, min_periods=200).std() * np.sqrt(252)).loc[dt]
    min_1d_20 = c_u.pct_change(fill_method=None).rolling(20).min().loc[dt]

    score = 0.5 * (ret6m / vol6m.replace(0, np.nan)) + 0.5 * (ret12m / vol12m.replace(0, np.nan))

    elig = []
    for t in universe:
        cv = c_u.loc[dt, t]
        if (
            pd.notna(cv) and pd.notna(dma200[t]) and pd.notna(dma50[t])
            and cv > dma200[t] and cv > dma50[t]
            and pd.notna(ret6m[t]) and ret6m[t] > 0
            and pd.notna(score[t])
            and (pd.isna(min_1d_20[t]) or min_1d_20[t] > -0.15)
        ):
            elig.append((t, score[t], ret6m[t] * 100, ret12m[t] * 100, cv))

    elig.sort(key=lambda x: x[1], reverse=True)
    slot_val = (capital * 0.98) / top_n

    print(f"Top {top_n} Target Positions (~Rs {slot_val:,.0f} per stock; Hold existing positions if ranked <= {EXIT_RANK}):")
    print(f"{'Rank':>4} | {'Ticker':<14} | {'Score':>6} | {'6M Ret':>7} | {'12M Ret':>7} | {'Close':>9} | {'Qty':>5} | {'Alloc':>10}")
    print("-" * 80)
    for idx, (t, sc, r6, r12, price) in enumerate(elig[:top_n], 1):
        qty = int(slot_val // price)
        print(f"{idx:>4d} | {t:<14} | {sc:>6.2f} | {r6:>6.1f}% | {r12:>6.1f}% | Rs{price:>7.1f} | {qty:>5d} | Rs{qty*price:>8,.0f}")


if __name__ == "__main__":
    generate_live_signals()
