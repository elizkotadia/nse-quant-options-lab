"""
Deep Alpha Research on 280 NSE Stocks (Large + Mid + Smallcap, 2016-2026)
Testing whether 30-40% post-cost, post-tax CAGR is achievable honestly without overfitting.
Includes:
- Exact Indian CNC delivery costs, DP Rs 15.34/sell, slippage (0.15% default for smallcap realism)
- Exact Indian FY STCG (20%) & LTCG (12.5% > Rs 1.25L)
- Exact daily MTF interest (13.5% p.a.) for leveraged regime strategy
- Mandatory In-Sample (2016-2021) vs Out-of-Sample (2021-2026) verification
"""
import os
import math
import numpy as np
import pandas as pd
from backtest_engine import (
    IndianPortfolio, compute_metrics, run_benchmark, ETF_TICKERS, DATA_DIR,
    buy_cost, sell_cost, get_fy
)
from final_validation import clean_etf_glitch


def load_250():
    c = clean_etf_glitch(pd.read_pickle(os.path.join(DATA_DIR, "close_250.pkl")).ffill(limit=5))
    o = clean_etf_glitch(pd.read_pickle(os.path.join(DATA_DIR, "open_250.pkl")).ffill(limit=5))
    v = pd.read_pickle(os.path.join(DATA_DIR, "volume_250.pkl")).fillna(0)
    # Remove any ticker with >45% single-day corporate action glitch
    rets = c.pct_change(fill_method=None)
    bad = set(rets.columns[(rets.abs() > 0.45).any()])
    equities = [
        col for col in c.columns
        if col not in ETF_TICKERS and col not in ["^NSEI", "LIQUIDBEES.NS"] and col not in bad
    ]
    return c, o, v, equities


def run_advanced_momentum(
    name,
    close,
    open_,
    vol,
    universe,
    start_date="2016-04-01",
    end_date="2026-12-31",
    top_n=8,
    exit_rank=18,
    rebal_freq="ME",        # 'ME' or '2W'
    score_mode="sharpe",    # 'sharpe', 'fip_52w', 'accel_3m6m'
    daily_breadth_shield=False,
    mtf_leverage=1.0,       # >1.0 uses MTF in strong bull regime @ 13.5% p.a. interest
    mtf_rate=0.135,
    slippage=0.0015,        # 0.15% per leg (conservative for mid/smallcaps)
    initial_capital=200_000.0,
):
    c_u = close[universe]
    v_u = vol[universe]

    # Liquidity filter: 20-day avg daily traded value > Rs 5 Cr (ensures ₹25k-₹50k orders have minimal impact)
    adv_inr = (c_u * v_u).rolling(20).mean()

    dma200 = c_u.rolling(200, min_periods=180).mean()
    dma50 = c_u.rolling(50, min_periods=45).mean()
    high252 = c_u.rolling(252, min_periods=200).max()

    daily_ret = c_u.pct_change(fill_method=None)
    ret3m = c_u.pct_change(63, fill_method=None)
    ret6m = c_u.pct_change(126, fill_method=None)
    ret12m = c_u.pct_change(252, fill_method=None)
    vol3m = daily_ret.rolling(63, min_periods=50).std() * np.sqrt(252)
    vol6m = daily_ret.rolling(126, min_periods=100).std() * np.sqrt(252)
    vol12m = daily_ret.rolling(252, min_periods=200).std() * np.sqrt(252)
    min_1d_20 = daily_ret.rolling(20).min()

    # Frog-in-the-pan smoothness: % of positive trading days over past 6M (126d)
    pos_days_6m = (daily_ret > 0).rolling(126, min_periods=100).mean()

    if score_mode == "sharpe":
        score = 0.5 * (ret6m / vol6m.replace(0, np.nan)) + 0.5 * (ret12m / vol12m.replace(0, np.nan))
    elif score_mode == "fip_52w":
        # Continuous smooth momentum + proximity to 52-week high
        raw_s = 0.5 * (ret6m / vol6m.replace(0, np.nan)) + 0.5 * (ret12m / vol12m.replace(0, np.nan))
        prox_52w = c_u / high252.replace(0, np.nan)
        score = raw_s * (0.5 + pos_days_6m) * prox_52w
    elif score_mode == "accel_3m6m":
        score = 0.45 * (ret3m / vol3m.replace(0, np.nan)) + 0.55 * (ret6m / vol6m.replace(0, np.nan))
    else:
        raise ValueError(score_mode)

    # Market breadth: % of universe stocks above their 50-DMA
    breadth50 = (c_u > dma50).mean(axis=1)

    nifty = close["^NSEI"]
    nifty_dma200 = nifty.rolling(200, min_periods=180).mean()
    nifty_ema50 = nifty.ewm(span=50, adjust=False).mean()
    gold = close["GOLDBEES.NS"]
    gold_dma200 = gold.rolling(200, min_periods=180).mean()

    mask = (close.index >= pd.Timestamp(start_date)) & (close.index <= pd.Timestamp(end_date))
    dates = close.index[mask]

    if rebal_freq == "ME":
        rebal_dates = set(
            close.loc[dates].groupby([close.loc[dates].index.year, close.loc[dates].index.month]).apply(lambda x: x.index[-1])
        )
    elif rebal_freq == "2W":
        rebal_dates = set(dates[::10])
    else:
        rebal_dates = set(dates[::21])

    pf = IndianPortfolio(initial_capital=initial_capital, slippage=slippage)
    eq_curve = {}
    pending_orders = None
    in_crash_shield = False
    total_mtf_interest = 0.0

    for i, dt in enumerate(dates):
        o_p = open_.loc[dt]
        c_p = close.loc[dt]

        # Charge daily MTF interest if cash < 0 (borrowed margin)
        if pf.cash < 0 and i > 0:
            days_diff = (dt - dates[i - 1]).days
            interest = abs(pf.cash) * (mtf_rate / 365.0) * days_diff
            pf.cash -= interest
            pf.total_costs += interest
            total_mtf_interest += interest

        pf.check_fy_rollover(dt, o_p)

        # Execute pending orders at today's Open
        if pending_orders is not None:
            sells, target_allocs, gross_mult = pending_orders
            for t in sells:
                pf.sell_all(t, o_p.get(t, c_p.get(t, np.nan)), dt)
            if target_allocs is not None:
                # Net equity = cash + holdings (cash can be negative under MTF)
                net_eq = pf.equity(o_p)
                if net_eq > 15_000:
                    # First sell anything not in target_allocs
                    for t in list(pf.holdings.keys()):
                        if t not in target_allocs:
                            pf.sell_all(t, o_p.get(t, c_p.get(t, np.nan)), dt)
                    # Determine total buying power (net_eq * gross_mult)
                    bp = net_eq * gross_mult
                    # Trim overweight first to free cash
                    for t, w in target_allocs.items():
                        p = o_p.get(t, c_p.get(t, np.nan))
                        if pd.isna(p) or p <= 0:
                            continue
                        cur_val = pf.qty(t) * p
                        tgt_val = bp * w
                        diff = tgt_val - cur_val
                        if diff < -tgt_val * 0.25 and abs(diff) > 5000:
                            q_sell = int(abs(diff) // p)
                            if q_sell > 0:
                                pf.sell(t, q_sell, p, dt)
                    # Buy underweight / new
                    for t, w in target_allocs.items():
                        p = o_p.get(t, c_p.get(t, np.nan))
                        if pd.isna(p) or p <= 0:
                            continue
                        cur_val = pf.qty(t) * p
                        tgt_val = bp * w
                        diff = tgt_val - cur_val
                        if (cur_val == 0 and diff > 5000) or (diff > tgt_val * 0.25 and diff > 5000):
                            # Allow MTF borrowing up to gross_mult
                            if gross_mult > 1.0:
                                fill_p = p * (1.0 + pf.slippage)
                                qty = int(diff // fill_p)
                                if qty > 0:
                                    gross = qty * fill_p
                                    cost = buy_cost(gross)
                                    pf.cash -= (gross + cost)
                                    pf.total_costs += cost + (qty * p * pf.slippage)
                                    eff_u = (gross + cost) / qty
                                    pf.holdings.setdefault(t, []).append([qty, eff_u, dt])
                            else:
                                pf.buy(t, diff, p, dt)
            pending_orders = None

        eq_curve[dt] = max(0.0, pf.equity(c_p))

        # Check daily breadth crash shield (if enabled)
        b50 = breadth50.loc[dt]
        n_v = nifty.loc[dt]
        n_200 = nifty_dma200.loc[dt]
        n_50 = nifty_ema50.loc[dt]

        trigger_rebal = dt in rebal_dates
        if daily_breadth_shield:
            if not in_crash_shield and pd.notna(b50) and b50 < 0.22 and pd.notna(n_v) and pd.notna(n_50) and n_v < n_50:
                in_crash_shield = True
                # Immediately exit equities to Gold/Cash tomorrow morning
                sells = [t for t in pf.holdings.keys() if t != "GOLDBEES.NS"]
                tgt = {}
                if pd.notna(gold.loc[dt]) and pd.notna(gold_dma200.loc[dt]) and gold.loc[dt] > gold_dma200.loc[dt]:
                    tgt = {"GOLDBEES.NS": 0.98}
                pending_orders = (sells, tgt, 1.0)
                continue
            elif in_crash_shield and pd.notna(b50) and b50 > 0.45 and pd.notna(n_v) and pd.notna(n_50) and n_v > n_50:
                in_crash_shield = False
                trigger_rebal = True

        if trigger_rebal:
            regime_bull = True
            if pd.notna(n_v) and pd.notna(n_200) and n_v < n_200:
                regime_bull = False
            if daily_breadth_shield and in_crash_shield:
                regime_bull = False

            if not regime_bull:
                sells = [t for t in pf.holdings.keys() if t != "GOLDBEES.NS"]
                tgt = {}
                if pd.notna(gold.loc[dt]) and pd.notna(gold_dma200.loc[dt]) and gold.loc[dt] > gold_dma200.loc[dt]:
                    tgt = {"GOLDBEES.NS": 0.98}
                pending_orders = (sells, tgt, 1.0)
            else:
                s_row = score.loc[dt].dropna()
                elig = []
                for t in s_row.index:
                    cv = c_u.loc[dt, t]
                    d200 = dma200.loc[dt, t]
                    d50 = dma50.loc[dt, t]
                    r6 = ret6m.loc[dt, t]
                    m1d = min_1d_20.loc[dt, t]
                    adv = adv_inr.loc[dt, t]
                    if (
                        pd.notna(cv) and pd.notna(d200) and pd.notna(d50)
                        and cv > d200 and cv > d50
                        and pd.notna(r6) and r6 > 0
                        and (pd.isna(m1d) or m1d > -0.15)
                        and (pd.isna(adv) or adv > 5e7)  # > Rs 5 Cr/day avg volume
                    ):
                        elig.append((t, s_row[t]))
                elig.sort(key=lambda x: x[1], reverse=True)
                rank_map = {t: idx + 1 for idx, (t, _) in enumerate(elig)}

                kept, sells = [], []
                for t in list(pf.holdings.keys()):
                    if t == "GOLDBEES.NS":
                        sells.append(t)
                        continue
                    if t in rank_map and rank_map[t] <= exit_rank:
                        kept.append(t)
                    else:
                        sells.append(t)

                selected = list(kept)
                for t, _ in elig:
                    if len(selected) >= top_n:
                        break
                    if t not in selected:
                        selected.append(t)

                # Determine MTF leverage multiplier (only deploy MTF when breadth > 55% & Nifty > 50 EMA)
                gross_mult = 1.0
                if mtf_leverage > 1.0 and pd.notna(b50) and b50 > 0.55 and pd.notna(n_v) and pd.notna(n_50) and n_v > n_50:
                    gross_mult = mtf_leverage

                if selected:
                    w = 0.98 / top_n
                    tgt = {t: w for t in selected}
                else:
                    tgt = {}
                    gross_mult = 1.0
                pending_orders = (sells, tgt, gross_mult)

    pf.settle_fy_tax(close.loc[dates[-1]], dates[-1])
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = max(0.0, pf.equity(close.loc[dates[-1]]))
    m = compute_metrics(name, eq_s, pf, close.loc[dates[-1]])
    m["mtf_interest"] = total_mtf_interest
    return m


def main():
    c, o, v, equities = load_250()
    print(f"Expanded Clean NSE Universe: {len(equities)} equities (Large + Mid + Smallcap) | Slippage: 0.15%/leg\n")

    configs = [
        ("1. NSE 270 Dual Momentum (Sharpe, Top 8, ME)", dict(top_n=8, exit_rank=18, rebal_freq="ME", score_mode="sharpe", daily_breadth_shield=False, mtf_leverage=1.0)),
        ("2. FIP Smooth + 52W-High Momentum (Top 8, ME)", dict(top_n=8, exit_rank=18, rebal_freq="ME", score_mode="fip_52w", daily_breadth_shield=False, mtf_leverage=1.0)),
        ("3. FIP + Daily Breadth Crash Shield (Top 8, ME)", dict(top_n=8, exit_rank=18, rebal_freq="ME", score_mode="fip_52w", daily_breadth_shield=True, mtf_leverage=1.0)),
        ("4. Concentrated FIP + Breadth Shield (Top 5, 2W)", dict(top_n=5, exit_rank=12, rebal_freq="2W", score_mode="fip_52w", daily_breadth_shield=True, mtf_leverage=1.0)),
        ("5. Fast Accel 3M/6M + Breadth Shield (Top 6, 2W)", dict(top_n=6, exit_rank=14, rebal_freq="2W", score_mode="accel_3m6m", daily_breadth_shield=True, mtf_leverage=1.0)),
        ("6. FIP + Breadth + 1.6x Bull MTF (Top 8, ME)", dict(top_n=8, exit_rank=18, rebal_freq="ME", score_mode="fip_52w", daily_breadth_shield=True, mtf_leverage=1.6)),
        ("7. Accel 3M/6M + Breadth + 1.6x Bull MTF (Top 6, 2W)", dict(top_n=6, exit_rank=14, rebal_freq="2W", score_mode="accel_3m6m", daily_breadth_shield=True, mtf_leverage=1.6)),
    ]

    header = f"{'Strategy':<52} | {'10.7Y CAGR':>10} | {'2016-21':>8} | {'2021-26':>8} | {'Max DD':>8} | {'Sharpe':>6} | {'Final Value':>12}"
    print(header)
    print("-" * len(header))

    bench = run_benchmark(c)
    b1 = run_benchmark(c.loc[:"2021-03-31"], start_date="2016-04-01")
    b2 = run_benchmark(c, start_date="2021-04-01")
    print(f"{'Benchmark: Nifty 50 (Buy & Hold)':<52} | {bench['cagr']:>9.2f}% | {b1['cagr']:>7.2f}% | {b2['cagr']:>7.2f}% | {bench['max_dd']:>7.2f}% | {bench['sharpe']:>6.2f} | Rs{bench['end_val']:>9,.0f}")

    best_unlev = None
    best_mtf = None
    for name, kw in configs:
        r_full = run_advanced_momentum(name, c, o, v, equities, **kw)
        r_p1 = run_advanced_momentum(name, c, o, v, equities, start_date="2016-04-01", end_date="2021-03-31", **kw)
        r_p2 = run_advanced_momentum(name, c, o, v, equities, start_date="2021-04-01", end_date="2026-12-31", **kw)
        print(
            f"{name:<52} | {r_full['cagr']:>9.2f}% | {r_p1['cagr']:>7.2f}% | {r_p2['cagr']:>7.2f}% | "
            f"{r_full['max_dd']:>7.2f}% | {r_full['sharpe']:>6.2f} | Rs{r_full['end_val']:>9,.0f}"
        )
        if kw["mtf_leverage"] == 1.0 and (best_unlev is None or r_full["cagr"] > best_unlev[1]["cagr"]):
            best_unlev = (name, r_full, kw)
        if kw["mtf_leverage"] > 1.0 and (best_mtf is None or r_full["cagr"] > best_mtf[1]["cagr"]):
            best_mtf = (name, r_full, kw)

    # High-slippage stress test (0.30%/leg) on top unleveraged & top MTF strategies
    print("\n=== HIGH-SLIPPAGE STRESS TEST (0.30% PER LEG — SMALLCAP REALISM) ===")
    for label, res, kw in [best_unlev, best_mtf]:
        kw2 = dict(kw, slippage=0.003)
        r_s = run_advanced_momentum(label, c, o, v, equities, **kw2)
        print(f"{label:<52} | 0.15% Slip: {res['cagr']:.2f}% -> 0.30% Slip: {r_s['cagr']:.2f}% | Max DD: {r_s['max_dd']:.2f}% | Final: Rs {r_s['end_val']:,.0f}")

    print("\n=== CALENDAR YEAR POST-TAX RETURNS (%) FOR TOP CANDIDATES ===")
    yr_df = pd.DataFrame({
        "Best Unleveraged": best_unlev[1]["yearly"],
        "Best MTF (1.6x Bull)": best_mtf[1]["yearly"],
        "Nifty 50": bench["yearly"],
    })
    yr_df.index = yr_df.index.year
    print(yr_df.round(1).to_string())


if __name__ == "__main__":
    main()
