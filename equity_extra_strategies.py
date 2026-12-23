"""
Additional Equity Strategies (so EVERY strategy discussed lives in this single repo & dashboard):
1. VCP Breakout Swing (Volatility Contraction Pattern: tight 15d range + >=1.5x vol breakout + 20-EMA TSL)
2. ETF RSI(14) Mean-Reversion Dip-Buyer (Liquid NSE ETFs > 200-DMA, buy RSI<38, exit RSI>68)
"""
import os
import numpy as np
import pandas as pd
from backtest_engine import IndianPortfolio, compute_metrics, ETF_TICKERS
from alpha_research import load_250


def run_vcp_breakout(c, o, h, l, v, universe, start_date="2016-04-01", initial_capital=200_000.0):
    """Volatility Contraction Pattern (VCP) Swing Breakout on 260 NSE Stocks."""
    valid_u = [t for t in universe if t in c.columns]
    cu, hu, lu, vu = c[valid_u], h[valid_u], l[valid_u], v[valid_u]

    dma200 = cu.rolling(200, min_periods=180).mean()
    dma50 = cu.rolling(50, min_periods=45).mean()
    ema20 = cu.ewm(span=20, adjust=False).mean()
    # 15-day contraction tightness before today: (max_high_15 - min_low_15) / close < 10%
    hi15 = hu.rolling(15).max().shift(1)
    lo15 = lu.rolling(15).min().shift(1)
    tightness = (hi15 - lo15) / cu.shift(1).replace(0, np.nan)
    hi20 = hu.rolling(20).max().shift(1)
    vol20 = vu.rolling(20).mean().shift(1)
    adv_inr = (cu * vu).rolling(20).mean()
    ret6m = cu.pct_change(126, fill_method=None)

    nifty = c["^NSEI"]
    nifty_dma50 = nifty.rolling(50, min_periods=45).mean()

    dates = c.index[c.index >= pd.Timestamp(start_date)]
    pf = IndianPortfolio(initial_capital=initial_capital, slippage=0.0015)
    eq_curve = {}
    max_pos = 5
    entry_px = {}
    pending_sells, pending_buys = [], []

    for dt in dates:
        o_p, c_p = o.loc[dt], c.loc[dt]
        pf.check_fy_rollover(dt, o_p)

        for t in pending_sells:
            pf.sell_all(t, o_p.get(t, c_p.get(t, np.nan)), dt)
            entry_px.pop(t, None)
        if pending_buys:
            slot = (pf.equity(o_p) * 0.98) / max_pos
            for t in pending_buys:
                if len(pf.holdings) >= max_pos:
                    break
                p = o_p.get(t, c_p.get(t, np.nan))
                if pd.notna(p) and p > 0:
                    pf.buy(t, slot, p, dt)
                    if pf.qty(t) > 0:
                        entry_px[t] = p

        pending_sells, pending_buys = [], []
        eq_curve[dt] = pf.equity(c_p)

        # Exits: close < 20-EMA OR hard -7% stop-loss
        for t in list(pf.holdings.keys()):
            cp = c_p.get(t, np.nan)
            e20 = ema20.loc[dt, t]
            ep = entry_px.get(t, cp)
            if pd.isna(cp):
                continue
            if (pd.notna(e20) and cp < e20) or (cp < ep * 0.93):
                pending_sells.append(t)

        # Entries: Nifty > 50-DMA, Stock > 50 & 200 DMA, tight 15d range < 11%, breakout > 20d High on >= 1.5x avg vol
        open_slots = max_pos - (len(pf.holdings) - len(pending_sells))
        if open_slots > 0 and pd.notna(nifty.loc[dt]) and pd.notna(nifty_dma50.loc[dt]) and nifty.loc[dt] > nifty_dma50.loc[dt]:
            cands = []
            for t in valid_u:
                if t in pf.holdings:
                    continue
                cp = cu.loc[dt, t]
                if (
                    pd.notna(cp) and pd.notna(dma200.loc[dt, t]) and pd.notna(dma50.loc[dt, t])
                    and cp > dma200.loc[dt, t] and cp > dma50.loc[dt, t]
                    and pd.notna(tightness.loc[dt, t]) and tightness.loc[dt, t] < 0.11
                    and pd.notna(hi20.loc[dt, t]) and cp > hi20.loc[dt, t]
                    and pd.notna(vol20.loc[dt, t]) and vol20.loc[dt, t] > 0 and vu.loc[dt, t] >= 1.5 * vol20.loc[dt, t]
                    and pd.notna(adv_inr.loc[dt, t]) and adv_inr.loc[dt, t] > 5e7
                    and pd.notna(ret6m.loc[dt, t]) and ret6m.loc[dt, t] > 0
                ):
                    cands.append((t, ret6m.loc[dt, t]))
            cands.sort(key=lambda x: x[1], reverse=True)
            pending_buys = [t for t, _ in cands[:open_slots]]

    pf.settle_fy_tax(c.loc[dates[-1]], dates[-1])
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = pf.equity(c.loc[dates[-1]])
    return compute_metrics("VCP Tight-Range Volume Breakout (NSE 260, CNC)", eq_s, pf, c.loc[dates[-1]])


def run_etf_dip_buyer(c, o, start_date="2016-04-01", initial_capital=200_000.0):
    """Conservative ETF RSI(14) Mean-Reversion Dip-Buyer in Uptrend."""
    etfs = [t for t in ETF_TICKERS if t in c.columns]
    cu = c[etfs]
    dma200 = cu.rolling(200, min_periods=180).mean()
    delta = cu.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi14 = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))

    dates = c.index[c.index >= pd.Timestamp(start_date)]
    pf = IndianPortfolio(initial_capital=initial_capital, slippage=0.001)
    eq_curve = {}
    max_pos = 4
    pending_sells, pending_buys = [], []

    for dt in dates:
        o_p, c_p = o.loc[dt], c.loc[dt]
        pf.check_fy_rollover(dt, o_p)

        for t in pending_sells:
            pf.sell_all(t, o_p.get(t, c_p.get(t, np.nan)), dt)
        if pending_buys:
            slot = (pf.equity(o_p) * 0.98) / max_pos
            for t in pending_buys:
                if len(pf.holdings) >= max_pos:
                    break
                p = o_p.get(t, c_p.get(t, np.nan))
                if pd.notna(p) and p > 0:
                    pf.buy(t, slot, p, dt)

        pending_sells, pending_buys = [], []
        eq_curve[dt] = pf.equity(c_p)

        for t in list(pf.holdings.keys()):
            rv = rsi14.loc[dt, t]
            cp = cu.loc[dt, t]
            d200 = dma200.loc[dt, t]
            if (pd.notna(rv) and rv > 68) or (pd.notna(cp) and pd.notna(d200) and cp < d200 * 0.97):
                pending_sells.append(t)

        open_slots = max_pos - (len(pf.holdings) - len(pending_sells))
        if open_slots > 0:
            cands = []
            for t in etfs:
                if t in pf.holdings:
                    continue
                cp, d200, rv = cu.loc[dt, t], dma200.loc[dt, t], rsi14.loc[dt, t]
                if pd.notna(cp) and pd.notna(d200) and pd.notna(rv) and cp > d200 and rv < 38:
                    cands.append((t, rv))
            cands.sort(key=lambda x: x[1])
            pending_buys = [t for t, _ in cands[:open_slots]]

    pf.settle_fy_tax(c.loc[dates[-1]], dates[-1])
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = pf.equity(c.loc[dates[-1]])
    return compute_metrics("ETF Mean-Reversion Dip-Buyer (RSI14<38, CNC)", eq_s, pf, c.loc[dates[-1]])


if __name__ == "__main__":
    c, o, v, eq260 = load_250()
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    h = pd.read_pickle(os.path.join(ROOT_DIR, "data", "high_250.pkl")).ffill(limit=5)
    l = pd.read_pickle(os.path.join(ROOT_DIR, "data", "low_250.pkl")).ffill(limit=5)
    for fn, args in [(run_vcp_breakout, (c, o, h, l, v, eq260)), (run_etf_dip_buyer, (c, o))]:
        r = fn(*args)
        print(f"{r['name']:<50} | Post-Tax CAGR: {r['cagr']:>6.2f}% | Final: Rs{r['end_val']:>9,.0f} | MaxDD: {r['max_dd']:>6.2f}% | Sharpe: {r['sharpe']:>5.2f} | Trades: {r['trades']:>4d}")
