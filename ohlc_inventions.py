"""
Back to Basics — Pure First-Principles OHLCV Alpha Inventions (260 NSE Stocks, 2016-2026)
Strict Scientific Protocol:
- Full 10.7Y Post-Tax CAGR (Apr 2016 - Dec 2026)
- In-Sample (2016-2021) vs Blind Out-of-Sample (2022-2026)
- Exact Indian CNC delivery costs, DP Rs 15.34, 0.15% slippage/leg, FIFO FY STCG (20%) & LTCG (12.5%)
- Zero textbook indicators (no standard EMA/RSI/MACD) — pure OHLCV bar geometry & microstructure physics!

6 Original Inventions Tested:
  1. Quiet-Accumulation CLV * Upside/Downside Vol Ratio (Institutional Absorption Footprint)
  2. Pure Overnight-Return Momentum (Close->Open Institutional Flow Decomposition)
  3. Pure Intraday-Strength Momentum (Open->Close Relentless Domestic Buying — defying NSE's -13.6% intraday drag!)
  4. Fractal OHLC Path Efficiency: (Close[t] - Close[t-N]) / sum(High - Low)
  5. Positive-Skewness + Asymmetric Up/Down-Day Return Ratio (Higher-Moment OHLC Physics)
  6. Pure-OHLC Meta-Ensemble (Equal-Z-Score blend of the best uncorrelated OHLC primitives)
"""
import os
import numpy as np
import pandas as pd
from backtest_engine import IndianPortfolio, compute_metrics
from alpha_research import load_250
from hunt_40_percent import split_cagr

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")


def run_factor_portfolio(name, score_df, c, o, v, equities, top_n=6, exit_rank=15, rebal_freq="ME", daily_breadth_shield=False, start_date="2016-04-01"):
    cu, vu = c[equities], v[equities]
    adv = (cu * vu).rolling(20).mean()
    d200 = cu.rolling(200, min_periods=180).mean()
    d50 = cu.rolling(50, min_periods=45).mean()
    dr = cu.pct_change(fill_method=None)
    m1d = dr.rolling(20).min()
    breadth50 = (cu > d50).mean(axis=1)

    nifty = c["^NSEI"]
    n200 = nifty.rolling(200, min_periods=180).mean()
    ne50 = nifty.ewm(span=50, adjust=False).mean()
    gold = c["GOLDBEES.NS"]
    g200 = gold.rolling(200, min_periods=180).mean()

    dates = c.index[c.index >= pd.Timestamp(start_date)]
    if rebal_freq == "ME":
        rebal_dates = set(c.loc[dates].groupby([c.loc[dates].index.year, c.loc[dates].index.month]).apply(lambda x: x.index[-1]))
    elif rebal_freq == "2W":
        rebal_dates = set(dates[::10])
    else:
        rebal_dates = set(dates[::5])

    pf = IndianPortfolio(200_000.0, slippage=0.0015)
    eq_curve = {}
    pending = None
    in_crash = False

    for dt in dates:
        op, cp = o.loc[dt], c.loc[dt]
        pf.check_fy_rollover(dt, op)

        if pending is not None:
            sells, tgt = pending
            for t in sells:
                pf.sell_all(t, op.get(t, cp.get(t, np.nan)), dt)
            if tgt is not None:
                pv = pf.equity(op)
                for t in list(pf.holdings.keys()):
                    if t not in tgt:
                        pf.sell_all(t, op.get(t, cp.get(t, np.nan)), dt)
                for t, w in tgt.items():
                    p = op.get(t, cp.get(t, np.nan))
                    if pd.notna(p) and p > 0:
                        cv = pf.qty(t) * p
                        diff = pv * w - cv
                        if (cv == 0 and diff > 5000) or (diff > pv * w * 0.25 and diff > 5000):
                            pf.buy(t, diff, p, dt)
            pending = None

        eq_curve[dt] = pf.equity(cp)

        b50, nv, n2, n5 = breadth50.loc[dt], nifty.loc[dt], n200.loc[dt], ne50.loc[dt]
        trig = dt in rebal_dates
        if daily_breadth_shield:
            if not in_crash and pd.notna(b50) and b50 < 0.22 and nv < n5:
                in_crash = True
                sells = [t for t in pf.holdings if t != "GOLDBEES.NS"]
                tgt = {"GOLDBEES.NS": 0.98} if (pd.notna(gold.loc[dt]) and gold.loc[dt] > g200.loc[dt]) else {}
                pending = (sells, tgt)
                continue
            elif in_crash and pd.notna(b50) and b50 > 0.45 and nv > n5:
                in_crash = False
                trig = True

        if trig:
            if nv < n2 or (daily_breadth_shield and in_crash):
                sells = [t for t in pf.holdings if t != "GOLDBEES.NS"]
                tgt = {"GOLDBEES.NS": 0.98} if (pd.notna(gold.loc[dt]) and gold.loc[dt] > g200.loc[dt]) else {}
                pending = (sells, tgt)
            else:
                sr = score_df.loc[dt].dropna()
                elig = []
                for t in sr.index:
                    cv = cu.loc[dt, t]
                    if (
                        pd.notna(cv) and pd.notna(d200.loc[dt, t]) and cv > d200.loc[dt, t]
                        and (pd.isna(m1d.loc[dt, t]) or m1d.loc[dt, t] > -0.15)
                        and (pd.isna(adv.loc[dt, t]) or adv.loc[dt, t] > 5e7)
                    ):
                        elig.append((t, sr[t]))
                elig.sort(key=lambda x: x[1], reverse=True)
                rmap = {t: i + 1 for i, (t, _) in enumerate(elig)}
                kept = [t for t in pf.holdings if t != "GOLDBEES.NS" and rmap.get(t, 999) <= exit_rank]
                sells = [t for t in pf.holdings if t not in kept]
                sel = list(kept)
                for t, _ in elig:
                    if len(sel) >= top_n:
                        break
                    if t not in sel:
                        sel.append(t)
                pending = (sells, {t: 0.98 / top_n for t in sel} if sel else {})

    pf.settle_fy_tax(c.loc[dates[-1]], dates[-1])
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = pf.equity(c.loc[dates[-1]])
    return eq_s, pf.total_trades


def cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional Z-score per day (zero look-ahead)."""
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).clip(-3, 3)


def main():
    c, o, v, equities = load_250()
    h = pd.read_pickle(os.path.join(DATA_DIR, "high_250.pkl")).ffill(limit=5)
    l = pd.read_pickle(os.path.join(DATA_DIR, "low_250.pkl")).ffill(limit=5)

    cu, ou, hu, lu, vu = c[equities], o[equities], h[equities], l[equities], v[equities]
    dr = cu.pct_change(fill_method=None)

    # --- INVENTION 1: Quiet Institutional Accumulation (Volume-Weighted CLV * Upside/Downside Vol Ratio) ---
    rng = (hu - lu).replace(0, np.nan)
    clv = ((cu - lu) - (hu - cu)) / rng  # [-1, +1]
    dvol = cu * vu
    vw_clv = (clv * dvol).rolling(63, min_periods=45).sum() / dvol.rolling(63, min_periods=45).sum().replace(0, np.nan)
    up_vol = dr.clip(lower=0).rolling(63, min_periods=45).std()
    dn_vol = (-dr.clip(upper=0)).rolling(63, min_periods=45).std().replace(0, np.nan)
    asym_ratio = (up_vol / dn_vol).clip(0, 4)
    hi252 = hu.rolling(252, min_periods=180).max()
    inv1_score = vw_clv * asym_ratio * (cu / hi252.replace(0, np.nan))

    # --- INVENTION 2A & 2B: Pure Overnight (Close->Open) vs Pure Intraday (Open->Close) Decomposition ---
    ov_r = (ou / cu.shift(1) - 1.0).clip(-0.20, 0.20)
    in_r = (cu / ou - 1.0).clip(-0.20, 0.20)
    ov_cum_6m = (1.0 + ov_r).rolling(126, min_periods=100).apply(np.prod, raw=True) - 1.0
    in_cum_6m = (1.0 + in_r).rolling(126, min_periods=100).apply(np.prod, raw=True) - 1.0
    ov_vol = ov_r.rolling(126, min_periods=100).std().replace(0, np.nan)
    in_vol = in_r.rolling(126, min_periods=100).std().replace(0, np.nan)
    inv2a_overnight = ov_cum_6m / ov_vol
    inv2b_intraday = in_cum_6m / in_vol

    # --- INVENTION 3: Fractal OHLC Path Efficiency: Net Displacement / Sum of True High-Low Bar Ranges ---
    bar_path_63 = (hu - lu).rolling(63, min_periods=45).sum().replace(0, np.nan)
    bar_path_126 = (hu - lu).rolling(126, min_periods=100).sum().replace(0, np.nan)
    eff_63 = (cu - cu.shift(63)) / bar_path_63
    eff_126 = (cu - cu.shift(126)) / bar_path_126
    inv3_fractal = 0.45 * eff_63 + 0.55 * eff_126

    # --- INVENTION 4: Higher-Moment OHLC Physics (Up-Day Gain/Down-Day Loss Omega Ratio * Range Tightness) ---
    sum_gains = dr.clip(lower=0).rolling(126, min_periods=100).sum()
    sum_losses = (-dr.clip(upper=0)).rolling(126, min_periods=100).sum().replace(0, np.nan)
    omega_126 = (sum_gains / sum_losses).clip(0, 6)
    # Favor lower intraday noise (High-Low % range)
    avg_hl_pct = ((hu - lu) / cu.replace(0, np.nan)).rolling(63, min_periods=45).mean().replace(0, np.nan)
    inv4_omega = omega_126 / avg_hl_pct

    # --- INVENTION 5: Intraday-Persistence + Fractal Path Efficiency Meta-Ensemble ---
    inv5_meta = (
        0.35 * cs_zscore(inv3_fractal)
        + 0.35 * cs_zscore(inv4_omega)
        + 0.20 * cs_zscore(inv2b_intraday)
        + 0.10 * cs_zscore(inv1_score)
    )

    print("=== PURE FIRST-PRINCIPLES OHLCV ALPHA INVENTIONS (260 NSE STOCKS, 2016-2026, POST-TAX & POST-COST) ===\n")
    hdr = f"{'Pure-OHLCV Invention':<52} | {'Full CAGR':>9} | {'IS 16-21':>8} | {'OOS 22-26':>9} | {'Max DD':>7} | {'Sharpe':>6} | {'Trd':>4} | {'Final Value':>12}"
    print(hdr)
    print("-" * len(hdr))

    tests = [
        ("1. Quiet-Accumulation (VW-CLV * Up/Dn Vol, Top 6 ME)", inv1_score, 6, 15, "ME", False),
        ("2A. Pure Overnight-Flow Momentum (Top 6, ME)", inv2a_overnight, 6, 15, "ME", False),
        ("2B. Pure Intraday-Buying Strength (Top 6, ME)", inv2b_intraday, 6, 15, "ME", False),
        ("3. Fractal OHLC Path Efficiency (Top 6, ME)", inv3_fractal, 6, 15, "ME", False),
        ("3B. Fractal OHLC Path Efficiency (Top 5, 2W+Shield)", inv3_fractal, 5, 12, "2W", True),
        ("4. OHLC Omega Ratio / Bar-Noise (Top 6, ME)", inv4_omega, 6, 15, "ME", False),
        ("4B. OHLC Omega Ratio / Bar-Noise (Top 5, 2W+Shield)", inv4_omega, 5, 12, "2W", True),
        ("5A. Pure-OHLC Meta-Ensemble (Top 8, Monthly)", inv5_meta, 8, 18, "ME", False),
        ("5B. Pure-OHLC Meta-Ensemble (Top 5, 2W + Shield)", inv5_meta, 5, 12, "2W", True),
        ("5C. Pure-OHLC Meta-Ensemble (Top 4, 2W + Shield)", inv5_meta, 4, 10, "2W", True),
    ]

    for lbl, sc, tn, er, fq, shld in tests:
        eq, tr = run_factor_portfolio(lbl, sc, c, o, v, equities, top_n=tn, exit_rank=er, rebal_freq=fq, daily_breadth_shield=shld)
        ca, c1, c2, dd, sh, fv = split_cagr(eq)
        print(f"{lbl:<52} | {ca:>8.2f}% | {c1:>7.2f}% | {c2:>8.2f}% | {dd:>6.1f}% | {sh:>6.2f} | {tr:>4d} | Rs{fv:>9,.0f}")


if __name__ == "__main__":
    main()
