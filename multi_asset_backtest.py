"""
Multi-Asset Programmatic Backtests for Indian Markets (Starting Capital: Rs 2,00,000)
Covers:
1. Equity Swing Breakout (50d High / 20d Low + 2.5x ATR TSL) - 10.7Y Real Daily NSE Data
2. MCX Commodities Trend-Following (Gold, Silver, Crude, NatGas, Copper in INR) - 10.7Y Real Daily Data
3. Nifty 50 Weekly Hedged Option Selling (Iron Condor, 15-Delta, VRP=1.15x RV) - 10.7Y BS-Calibrated Model
4. Nifty 50 Weekly Option Buying (Trend Breakout ATM) - 10.7Y BS-Calibrated Model
5. Intraday NSE Equity 15m Opening Range Breakout (ORB) - 60D Real 15-Min NSE Data
"""
import os
import math
import numpy as np
import pandas as pd
from backtest_engine import load_data, IndianPortfolio, compute_metrics, ETF_TICKERS, DATA_DIR, get_fy


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(S, K, T, r, sigma, opt_type="C"):
    if T <= 1e-6 or sigma <= 1e-6:
        return max(0.0, S - K) if opt_type == "C" else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if opt_type == "C":
        return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    else:
        return K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)


# ---------------------------------------------------------------------------
# 1. EQUITY SWING BREAKOUT (50-Day High / 20-Day Low + 2.5x ATR Trailing Stop)
# ---------------------------------------------------------------------------
def backtest_swing_breakout(close, open_, high, low, universe, start_date="2016-04-01", initial_capital=200_000.0):
    valid_u = [t for t in universe if t in close.columns]
    c_u, h_u, l_u = close[valid_u], high[valid_u], low[valid_u]

    dma200 = c_u.rolling(200, min_periods=180).mean()
    high50 = h_u.rolling(50).max().shift(1)
    low20 = l_u.rolling(20).min().shift(1)
    ret6m = c_u.pct_change(126, fill_method=None)

    # ATR(14)
    prev_c = c_u.shift(1)
    tr = pd.concat([(h_u - l_u), (h_u - prev_c).abs(), (l_u - prev_c).abs()], axis=0)
    # Vectorized TR per column
    tr_df = pd.DataFrame(index=c_u.index, columns=valid_u, dtype=float)
    for t in valid_u:
        tr_df[t] = np.maximum(
            h_u[t] - l_u[t],
            np.maximum((h_u[t] - prev_c[t]).abs(), (l_u[t] - prev_c[t]).abs())
        )
    atr14 = tr_df.rolling(14).mean()

    nifty = close["^NSEI"]
    nifty_dma200 = nifty.rolling(200, min_periods=180).mean()

    dates = close.index[close.index >= pd.Timestamp(start_date)]
    pf = IndianPortfolio(initial_capital=initial_capital, slippage=0.001)
    eq_curve = {}
    max_pos = 6
    peaks = {}
    pending_sells = []
    pending_buys = []

    for dt in dates:
        o_p = open_.loc[dt]
        c_p = close.loc[dt]
        pf.check_fy_rollover(dt, o_p)

        for t in pending_sells:
            pf.sell_all(t, o_p.get(t, c_p.get(t, np.nan)), dt)
            peaks.pop(t, None)
        if pending_buys:
            slot_val = (pf.equity(o_p) * 0.98) / max_pos
            for t in pending_buys:
                if len(pf.holdings) >= max_pos:
                    break
                p = o_p.get(t, c_p.get(t, np.nan))
                if pd.notna(p) and p > 0:
                    pf.buy(t, slot_val, p, dt)
                    if pf.qty(t) > 0:
                        peaks[t] = p

        pending_sells, pending_buys = [], []
        eq_curve[dt] = pf.equity(c_p)

        # Exits
        for t in list(pf.holdings.keys()):
            cp = c_p.get(t, np.nan)
            if pd.isna(cp):
                continue
            peaks[t] = max(peaks.get(t, cp), cp)
            a = atr14.loc[dt, t]
            l20 = low20.loc[dt, t]
            if (pd.notna(l20) and cp < l20) or (pd.notna(a) and cp < peaks[t] - 2.5 * a):
                pending_sells.append(t)

        # Entries
        open_slots = max_pos - (len(pf.holdings) - len(pending_sells))
        if open_slots > 0 and pd.notna(nifty.loc[dt]) and pd.notna(nifty_dma200.loc[dt]) and nifty.loc[dt] > nifty_dma200.loc[dt]:
            cands = []
            for t in valid_u:
                if t in pf.holdings:
                    continue
                cp = c_u.loc[dt, t]
                h50 = high50.loc[dt, t]
                d200 = dma200.loc[dt, t]
                r6 = ret6m.loc[dt, t]
                if pd.notna(cp) and pd.notna(h50) and pd.notna(d200) and pd.notna(r6):
                    if cp > h50 and cp > d200 and r6 > 0:
                        cands.append((t, r6))
            cands.sort(key=lambda x: x[1], reverse=True)
            pending_buys = [t for t, _ in cands[:open_slots]]

    pf.settle_fy_tax(close.loc[dates[-1]], dates[-1])
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = pf.equity(close.loc[dates[-1]])
    return compute_metrics("Swing Breakout (50D High + 2.5x ATR TSL, CNC)", eq_s, pf, close.loc[dates[-1]])


# ---------------------------------------------------------------------------
# 2. MCX COMMODITIES TREND-FOLLOWING (Long/Short Donchian 20/10, INR-Converted)
# ---------------------------------------------------------------------------
def backtest_mcx_commodities(start_date="2016-04-01", initial_capital=200_000.0):
    c = pd.read_pickle(os.path.join(DATA_DIR, "comm_close.pkl"))
    o = pd.read_pickle(os.path.join(DATA_DIR, "comm_open.pkl"))
    h = pd.read_pickle(os.path.join(DATA_DIR, "comm_high.pkl"))
    l = pd.read_pickle(os.path.join(DATA_DIR, "comm_low.pkl"))

    fx = c["USDINR=X"].ffill()
    assets = ["GC=F", "SI=F", "CL=F", "NG=F", "HG=F"]
    # Convert to INR prices (MCX equivalent)
    c_inr = c[assets].multiply(fx, axis=0).ffill()
    o_inr = o[assets].multiply(fx, axis=0).ffill()
    h_inr = h[assets].multiply(fx, axis=0).ffill()
    l_inr = l[assets].multiply(fx, axis=0).ffill()

    # Donchian 20 entry / 10 exit + 20-day realized vol for position sizing
    hi20 = h_inr.rolling(20).max().shift(1)
    lo20 = l_inr.rolling(20).min().shift(1)
    hi10 = h_inr.rolling(10).max().shift(1)
    lo10 = l_inr.rolling(10).min().shift(1)
    vol20 = c_inr.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252)

    dates = c_inr.index[c_inr.index >= pd.Timestamp(start_date)]
    equity = initial_capital
    positions = {a: 0.0 for a in assets}  # signed notional exposure in INR
    entry_px = {a: 0.0 for a in assets}
    total_costs = 0.0
    total_taxes = 0.0
    trades = 0
    wins = 0
    fy_pnl = 0.0
    cf_loss = 0.0
    cur_fy = get_fy(dates[0])
    eq_curve = {}

    for i, dt in enumerate(dates):
        fy = get_fy(dt)
        if fy != cur_fy:
            # 30% Business Income Tax on MCX F&O profits (with loss carry-forward)
            net = fy_pnl - cf_loss
            if net > 0:
                tax = net * 0.30
                equity -= tax
                total_taxes += tax
                cf_loss = 0.0
            else:
                cf_loss = -net
            fy_pnl = 0.0
            cur_fy = fy

        # Daily MTM PnL from prev close to today's close for held positions
        if i > 0:
            prev_dt = dates[i - 1]
            for a in assets:
                if positions[a] != 0:
                    p0 = c_inr.loc[prev_dt, a]
                    p1 = c_inr.loc[dt, a]
                    if pd.notna(p0) and pd.notna(p1) and p0 > 0:
                        ret = (p1 / p0) - 1.0
                        pnl = positions[a] * ret
                        equity += pnl
                        fy_pnl += pnl

        # Signal evaluation at Close (executed at next open; approximated cleanly on daily close-to-close with 0.08% slippage)
        for a in assets:
            cp = c_inr.loc[dt, a]
            v = vol20.loc[dt, a]
            if pd.isna(cp) or pd.isna(v) or v <= 0.05:
                continue
            pos = positions[a]
            new_dir = 0
            if pos > 0:
                new_dir = 0 if cp < lo10.loc[dt, a] else 1
            elif pos < 0:
                new_dir = 0 if cp > hi10.loc[dt, a] else -1
            else:
                if cp > hi20.loc[dt, a]:
                    new_dir = 1
                elif cp < lo20.loc[dt, a]:
                    new_dir = -1

            old_dir = 1 if pos > 0 else (-1 if pos < 0 else 0)
            if new_dir != old_dir:
                # Close old position if any
                if old_dir != 0:
                    notional = abs(pos)
                    # MCX cost: Rs 20 brokerage + 0.01% CTT (on sell) + 0.0025% exch/GST + 0.06% slippage
                    cost = 23.6 + notional * (0.0001 + 0.000025 + 0.0006)
                    equity -= cost
                    fy_pnl -= cost
                    total_costs += cost
                    trades += 1
                    if (cp - entry_px[a]) * old_dir > 0:
                        wins += 1
                    positions[a] = 0.0
                # Open new position if any
                if new_dir != 0 and equity > 20_000:
                    # Target 8% annualized vol per commodity slot (max 0.5x equity per commodity -> max 2.5x total notional, fits MCX Mini margin)
                    target_notional = min(equity * 0.50, (equity * 0.08) / v)
                    cost = 23.6 + target_notional * (0.000025 + 0.0006)
                    equity -= cost
                    fy_pnl -= cost
                    total_costs += cost
                    positions[a] = new_dir * target_notional
                    entry_px[a] = cp

        eq_curve[dt] = max(0.0, equity)

    # Final FY tax
    net = fy_pnl - cf_loss
    if net > 0:
        tax = net * 0.30
        equity -= tax
        total_taxes += tax
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = max(0.0, equity)

    pf = IndianPortfolio(initial_capital=initial_capital)
    pf.total_costs = total_costs
    pf.total_taxes = total_taxes
    pf.total_trades = trades
    pf.win_trades = wins
    return compute_metrics("MCX Commodities Trend (Gold/Silv/Crude/NG/Cu, L/S)", eq_s, pf, pd.Series())


# ---------------------------------------------------------------------------
# 3. NIFTY 50 WEEKLY HEDGED OPTION SELLING (Iron Condor, BS-Calibrated)
# ---------------------------------------------------------------------------
def backtest_nifty_options(close, start_date="2016-04-01", initial_capital=200_000.0, mode="iron_condor"):
    nifty = close["^NSEI"].dropna()
    rv20 = nifty.pct_change().rolling(20).std() * np.sqrt(252)
    ema20 = nifty.ewm(span=20, adjust=False).mean()
    dates = nifty.index[nifty.index >= pd.Timestamp(start_date)]

    # Weekly expiry cycles (every 5 trading days)
    equity = initial_capital
    total_costs = 0.0
    total_taxes = 0.0
    trades = 0
    wins = 0
    fy_pnl = 0.0
    cf_loss = 0.0
    cur_fy = get_fy(dates[0])
    eq_curve = {}

    T = 5.0 / 252.0
    r = 0.065

    i = 0
    while i < len(dates) - 5:
        dt = dates[i]
        dt_exp = dates[i + 5]
        fy = get_fy(dt_exp)
        if fy != cur_fy:
            net = fy_pnl - cf_loss
            if net > 0:
                tax = net * 0.30
                equity -= tax
                total_taxes += tax
                cf_loss = 0.0
            else:
                cf_loss = -net
            fy_pnl = 0.0
            cur_fy = fy

        S0 = nifty.loc[dt]
        S_exp = nifty.loc[dt_exp]
        sigma_rv = rv20.loc[dt]
        if pd.isna(sigma_rv) or sigma_rv < 0.08:
            sigma_rv = 0.14

        # Empirical Nifty VRP: Weekly IV trades ~15% higher than 20d realized vol on average
        iv = sigma_rv * 1.15
        # Scale lot size dynamically to keep ~Rs 1.0L margin per lot (max 1-2 lots on 2L, scaling with equity)
        # Contract value ~ Rs 15L per lot (lot_qty = 15L / S0)
        lot_qty = max(1, int(1_500_000 / S0))
        num_lots = max(1, int(equity // 100_000)) if equity >= 80_000 else 0

        if num_lots > 0:
            if mode == "iron_condor":
                # 1.15 SD OTM Short Strangle + 2.15 SD Protective Wings (~15-delta short)
                sd_move = S0 * iv * math.sqrt(T)
                K_sc = round((S0 + 1.15 * sd_move) / 50) * 50
                K_bc = round((S0 + 2.15 * sd_move) / 50) * 50
                K_sp = round((S0 - 1.15 * sd_move) / 50) * 50
                K_bp = round((S0 - 2.15 * sd_move) / 50) * 50

                credit = (
                    bs_price(S0, K_sc, T, r, iv, "C") - bs_price(S0, K_bc, T, r, iv, "C")
                    + bs_price(S0, K_sp, T, r, iv, "P") - bs_price(S0, K_bp, T, r, iv, "P")
                )
                payoff = (
                    max(0.0, S_exp - K_sc) - max(0.0, S_exp - K_bc)
                    + max(0.0, K_sp - S_exp) - max(0.0, K_bp - S_exp)
                )
                gross_pnl = (credit - payoff) * lot_qty * num_lots
                # 4 legs x Rs 20 brokerage x 2 (entry+exit) + STT (0.1% on sell prem) + slippage (3 pts round-trip)
                prem_turnover = (bs_price(S0, K_sc, T, r, iv, "C") + bs_price(S0, K_sp, T, r, iv, "P")) * lot_qty * num_lots
                cost = (160.0 * 1.18) + (prem_turnover * 0.0015) + (3.0 * lot_qty * num_lots)
            else:
                # Weekly Trend-Following ATM Option Buying (Call if Nifty > 20 EMA, else Put)
                opt_t = "C" if S0 > ema20.loc[dt] else "P"
                K = round(S0 / 50) * 50
                prem = bs_price(S0, K, T, r, iv, opt_t)
                payoff = max(0.0, S_exp - K) if opt_t == "C" else max(0.0, K - S_exp)
                # Risk max 4% of equity per weekly option buy
                max_spend = equity * 0.04
                qty = int(max_spend // max(prem, 1.0))
                gross_pnl = (payoff - prem) * qty
                cost = (40.0 * 1.18) + (payoff * qty * 0.001) + (2.0 * qty)

            net_pnl = gross_pnl - cost
            equity += net_pnl
            fy_pnl += net_pnl
            total_costs += cost
            trades += 1
            if net_pnl > 0:
                wins += 1

        for k in range(i, min(i + 5, len(dates))):
            eq_curve[dates[k]] = max(0.0, equity)
        i += 5

    net = fy_pnl - cf_loss
    if net > 0:
        tax = net * 0.30
        equity -= tax
        total_taxes += tax
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = max(0.0, equity)

    pf = IndianPortfolio(initial_capital=initial_capital)
    pf.total_costs = total_costs
    pf.total_taxes = total_taxes
    pf.total_trades = trades
    pf.win_trades = wins
    label = "Nifty Weekly Iron Condor (Hedged Sell, BS Model)" if mode == "iron_condor" else "Nifty Weekly ATM Option Buying (Trend, BS Model)"
    return compute_metrics(label, eq_s, pf, pd.Series())


# ---------------------------------------------------------------------------
# 4. INTRADAY NSE EQUITY (15-Minute Opening Range Breakout - 60D Real 15m Data)
# ---------------------------------------------------------------------------
def backtest_intraday_orb(initial_capital=200_000.0):
    intra = pd.read_pickle(os.path.join(DATA_DIR, "intra_15m.pkl"))
    close = intra["Close"]
    high = intra["High"]
    low = intra["Low"]
    open_ = intra["Open"]
    stocks = [c for c in close.columns if c != "^NSEI"]

    # Group by trading day (IST)
    days = sorted(set(close.index.date))
    equity = initial_capital
    total_costs = 0.0
    trades = 0
    wins = 0
    eq_curve = {}

    for d in days:
        day_mask = close.index.date == d
        c_d, h_d, l_d, o_d = close.loc[day_mask], high.loc[day_mask], low.loc[day_mask], open_.loc[day_mask]
        if len(c_d) < 6:
            continue
        # First 15-min candle = Opening Range
        or_h = h_d.iloc[0]
        or_l = l_d.iloc[0]

        day_trades = 0
        max_day_trades = 4
        slot_notional = equity * 0.50  # 2x MIS leverage total across 4 slots = 0.5x per trade

        for t in stocks:
            if day_trades >= max_day_trades:
                break
            oh, ol = or_h[t], or_l[t]
            if pd.isna(oh) or pd.isna(ol) or oh <= ol:
                continue
            # Scan candles 1..end-1 for breakout
            entry_dir = 0
            entry_p = 0.0
            exit_p = 0.0
            for idx in range(1, len(c_d) - 1):
                hi_b, lo_b, cl_b = h_d[t].iloc[idx], l_d[t].iloc[idx], c_d[t].iloc[idx]
                if pd.isna(cl_b):
                    continue
                if entry_dir == 0:
                    if cl_b > oh:
                        entry_dir = 1
                        entry_p = o_d[t].iloc[idx + 1] if pd.notna(o_d[t].iloc[idx + 1]) else cl_b
                    elif cl_b < ol:
                        entry_dir = -1
                        entry_p = o_d[t].iloc[idx + 1] if pd.notna(o_d[t].iloc[idx + 1]) else cl_b
                else:
                    # 1.0% SL, 2.0% Target
                    if entry_dir == 1:
                        if lo_b <= entry_p * 0.99:
                            exit_p = entry_p * 0.99
                            break
                        elif hi_b >= entry_p * 1.02:
                            exit_p = entry_p * 1.02
                            break
                    else:
                        if hi_b >= entry_p * 1.01:
                            exit_p = entry_p * 1.01
                            break
                        elif lo_b <= entry_p * 0.98:
                            exit_p = entry_p * 0.98
                            break
            if entry_dir != 0:
                if exit_p == 0.0:
                    exit_p = c_d[t].iloc[-1]  # 3:15 PM MIS square-off
                if pd.notna(exit_p) and entry_p > 0:
                    qty = int(slot_notional // entry_p)
                    if qty > 0:
                        gross = (exit_p - entry_p) * entry_dir * qty
                        notional = entry_p * qty
                        # MIS Cost: Rs 40 brokerage + GST + 0.025% STT + 0.003% exch + 0.003% stamp + 0.05% slippage (x2)
                        cost = 47.2 + notional * (0.00025 + 0.0001 + 0.0010)
                        net = gross - cost
                        equity += net
                        total_costs += cost
                        trades += 1
                        day_trades += 1
                        if net > 0:
                            wins += 1
        eq_curve[pd.Timestamp(d)] = equity

    # Apply 30% speculative business tax if profitable over the 60d window
    net_gain = equity - initial_capital
    tax = max(0.0, net_gain * 0.30)
    equity -= tax
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = equity

    pf = IndianPortfolio(initial_capital=initial_capital)
    pf.total_costs = total_costs
    pf.total_taxes = tax
    pf.total_trades = trades
    pf.win_trades = wins
    return compute_metrics("Intraday 15m ORB Equity (60D Real 15m Data, MIS)", eq_s, pf, pd.Series())


def main():
    close, open_, high, low, vol = load_data()
    rets = close.pct_change(fill_method=None)
    bad_tickers = set(rets.columns[(rets.abs() > 0.45).any()])
    all_equities = [
        c for c in close.columns
        if c not in ETF_TICKERS and c not in ["^NSEI", "LIQUIDBEES.NS"] and c not in bad_tickers
    ]

    results = [
        backtest_swing_breakout(close, open_, high, low, all_equities),
        backtest_mcx_commodities(),
        backtest_nifty_options(close, mode="iron_condor"),
        backtest_nifty_options(close, mode="option_buy"),
        backtest_intraday_orb(),
    ]

    header = f"{'Asset Class / Strategy':<52} | {'Window':>6} | {'Post-Tax CAGR':>13} | {'Final Value':>12} | {'Max DD':>8} | {'Sharpe':>6} | {'Trades':>6} | {'Costs+Tax':>11}"
    print(header)
    print("-" * len(header))
    for r in results:
        win_str = f"{r['years']:.1f}Y" if r['years'] >= 1 else f"{int(r['years']*365)}d"
        cagr_str = f"{r['cagr']:>12.2f}%" if r['years'] >= 1 else f"{((r['end_val']/r['start_val'])-1)*100:>10.2f}%*"
        ct = r["total_costs"] + r["total_taxes"]
        print(
            f"{r['name']:<52} | {win_str:>6} | {cagr_str:>13} | Rs{r['end_val']:>9,.0f} | "
            f"{r['max_dd']:>7.2f}% | {r['sharpe']:>6.2f} | {r['trades']:>6d} | Rs{ct:>8,.0f}"
        )
    print("\n* Intraday 15m ORB shows raw 60-day post-cost/post-tax return (not annualized, since 60d is too short to annualize honestly).")


if __name__ == "__main__":
    main()
