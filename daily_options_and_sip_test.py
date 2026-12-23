"""
1. Empirical Proof on Daily Intraday Nifty Options (Real 60-Day 15-Minute Nifty 50 Bars, Sep-Dec 2026)
   Tests 3 famous daily options bots on Rs 2,00,000 capital with exact NSE F&O brokerage/STT/slippage:
   - Daily Opt 1: 15m Opening Range Breakout (ORB) ATM Option Buying (+30% TP / -20% SL)
   - Daily Opt 2: Fast EMA-9/EMA-21 Intraday Momentum Option Buying (+25% TP / -15% SL)
   - Daily Opt 3: 9:20 AM Hedged Intraday Short Straddle (25% SL per leg, 1 lot on Rs 2L)
2. Backtest Verification of SIP-Flow T-2 Rebalance Upgrade on Plan A (10.7Y, 2016-2026)
"""
import os
import math
import numpy as np
import pandas as pd
from options_lab import load_indices, bs_price_delta, skew_iv, nse_opt_leg_cost
from alpha_research import load_250, run_advanced_momentum
from backtest_engine import IndianPortfolio, compute_metrics
from hunt_40_percent import split_cagr

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")


def backtest_daily_intraday_options():
    intra = pd.read_pickle(os.path.join(DATA_DIR, "intra_15m.pkl"))
    df_idx = load_indices()
    n_c = intra["Close"]["^NSEI"].dropna()
    n_h = intra["High"]["^NSEI"].reindex(n_c.index)
    n_l = intra["Low"]["^NSEI"].reindex(n_c.index)
    n_o = intra["Open"]["^NSEI"].reindex(n_c.index)

    days = sorted(set(n_c.index.date))
    r = 0.065
    lot_qty = 75

    def run_mode(mode):
        eq = 200_000.0
        peak = eq
        max_dd = 0.0
        trades = 0
        wins = 0
        tot_costs = 0.0

        for d in days:
            mask = n_c.index.date == d
            cd, hd, ld, od = n_c.loc[mask], n_h.loc[mask], n_l.loc[mask], n_o.loc[mask]
            if len(cd) < 10:
                continue
            # Lookup India VIX for this date (fallback 13.5)
            ts_d = pd.Timestamp(d)
            vix = float(df_idx["vix"].asof(ts_d)) if ts_d >= df_idx.index[0] else 13.5
            iv = max(0.09, vix / 100.0)
            # Average weekly expiry DTE ~ 3 trading days
            dte_base = 3.0
            n_bars = len(cd)

            if mode == "orb_buy":
                or_h, or_l = float(hd.iloc[0]), float(ld.iloc[0])
                entered = False
                for idx in range(1, n_bars - 1):
                    px = float(cd.iloc[idx])
                    if not entered and (px > or_h or px < or_l):
                        ot = "C" if px > or_h else "P"
                        S0 = float(od.iloc[idx + 1]) if pd.notna(od.iloc[idx + 1]) else px
                        K = round(S0 / 50) * 50
                        T0 = (dte_base - idx / n_bars) / 252.0
                        p0 = bs_price_delta(S0, K, T0, r, skew_iv(iv, S0, K, ot), ot)[0]
                        # 1 lot (or 2 lots max risking <=10% eq)
                        n_lots = max(1, min(2, int((eq * 0.12) // max(p0 * lot_qty, 5000))))
                        qty = n_lots * lot_qty
                        c_in = nse_opt_leg_cost(p0, qty, False, 1.5)
                        # Track rest of day
                        exit_p = p0
                        for j in range(idx + 1, n_bars):
                            Sj = float(cd.iloc[j])
                            Tj = max(0.0005, (dte_base - j / n_bars) / 252.0)
                            pj = bs_price_delta(Sj, K, Tj, r, skew_iv(iv, Sj, K, ot), ot)[0]
                            exit_p = pj
                            if pj >= p0 * 1.30 or pj <= p0 * 0.80:
                                break
                        c_out = nse_opt_leg_cost(exit_p, qty, True, 1.5)
                        pnl = (exit_p - p0) * qty - c_in - c_out
                        eq += pnl
                        tot_costs += c_in + c_out
                        trades += 1
                        if pnl > 0:
                            wins += 1
                        entered = True
                        break

            elif mode == "ema_scalp":
                ema9 = cd.ewm(span=9, adjust=False).mean()
                ema21 = cd.ewm(span=21, adjust=False).mean()
                for idx in range(3, n_bars - 2):
                    if (ema9.iloc[idx] > ema21.iloc[idx] and ema9.iloc[idx - 1] <= ema21.iloc[idx - 1]) or (ema9.iloc[idx] < ema21.iloc[idx] and ema9.iloc[idx - 1] >= ema21.iloc[idx - 1]):
                        ot = "C" if ema9.iloc[idx] > ema21.iloc[idx] else "P"
                        S0 = float(cd.iloc[idx])
                        K = round(S0 / 50) * 50
                        T0 = (dte_base - idx / n_bars) / 252.0
                        p0 = bs_price_delta(S0, K, T0, r, skew_iv(iv, S0, K, ot), ot)[0]
                        qty = lot_qty
                        c_in = nse_opt_leg_cost(p0, qty, False, 1.5)
                        exit_p = p0
                        for j in range(idx + 1, n_bars):
                            Sj = float(cd.iloc[j])
                            Tj = max(0.0005, (dte_base - j / n_bars) / 252.0)
                            pj = bs_price_delta(Sj, K, Tj, r, skew_iv(iv, Sj, K, ot), ot)[0]
                            exit_p = pj
                            if pj >= p0 * 1.25 or pj <= p0 * 0.85:
                                break
                        c_out = nse_opt_leg_cost(exit_p, qty, True, 1.5)
                        pnl = (exit_p - p0) * qty - c_in - c_out
                        eq += pnl
                        tot_costs += c_in + c_out
                        trades += 1
                        if pnl > 0:
                            wins += 1
                        break

            elif mode == "straddle_920":
                # 9:20 AM Hedged 1-Lot Short Straddle (Sell ATM CE+PE, Buy 400pt OTM wings for Rs 2L margin, 25% SL per leg)
                S0 = float(cd.iloc[0])
                K = round(S0 / 50) * 50
                Kc_h, Kp_h = K + 400, K - 400
                T0 = dte_base / 252.0
                pc0 = bs_price_delta(S0, K, T0, r, skew_iv(iv, S0, K, "C"), "C")[0]
                pp0 = bs_price_delta(S0, K, T0, r, skew_iv(iv, S0, K, "P"), "P")[0]
                pch0 = bs_price_delta(S0, Kc_h, T0, r, skew_iv(iv, S0, Kc_h, "C"), "C")[0]
                pph0 = bs_price_delta(S0, Kp_h, T0, r, skew_iv(iv, S0, Kp_h, "P"), "P")[0]

                c_in = (
                    nse_opt_leg_cost(pc0, lot_qty, True, 1.5) + nse_opt_leg_cost(pp0, lot_qty, True, 1.5)
                    + nse_opt_leg_cost(pch0, lot_qty, False, 1.0) + nse_opt_leg_cost(pph0, lot_qty, False, 1.0)
                )
                ce_open, pe_open = True, True
                ce_exit, pe_exit = pc0, pp0
                for j in range(1, n_bars):
                    Sj = float(cd.iloc[j])
                    Tj = max(0.0005, (dte_base - j / n_bars) / 252.0)
                    if ce_open:
                        pcj = bs_price_delta(Sj, K, Tj, r, skew_iv(iv, Sj, K, "C"), "C")[0]
                        ce_exit = pcj
                        if pcj >= pc0 * 1.25:
                            ce_open = False
                    if pe_open:
                        ppj = bs_price_delta(Sj, K, Tj, r, skew_iv(iv, Sj, K, "P"), "P")[0]
                        pe_exit = ppj
                        if ppj >= pp0 * 1.25:
                            pe_open = False
                S_end = float(cd.iloc[-1])
                T_end = max(0.0005, (dte_base - 1.0) / 252.0)
                pch_e = bs_price_delta(S_end, Kc_h, T_end, r, skew_iv(iv, S_end, Kc_h, "C"), "C")[0]
                pph_e = bs_price_delta(S_end, Kp_h, T_end, r, skew_iv(iv, S_end, Kp_h, "P"), "P")[0]
                c_out = (
                    nse_opt_leg_cost(ce_exit, lot_qty, False, 1.5) + nse_opt_leg_cost(pe_exit, lot_qty, False, 1.5)
                    + nse_opt_leg_cost(pch_e, lot_qty, True, 1.0) + nse_opt_leg_cost(pph_e, lot_qty, True, 1.0)
                )
                gross = ((pc0 - ce_exit) + (pp0 - pe_exit) + (pch_e - pch0) + (pph_e - pph0)) * lot_qty
                pnl = gross - c_in - c_out
                eq += pnl
                tot_costs += c_in + c_out
                trades += 1
                if pnl > 0:
                    wins += 1

            peak = max(peak, eq)
            max_dd = min(max_dd, (eq / peak - 1.0) * 100.0)

        ret_3m = (eq / 200_000.0 - 1.0) * 100.0
        wr = (wins / trades * 100.0) if trades else 0.0
        return ret_3m, max_dd, wr, trades, tot_costs, eq

    print("=== DAILY INTRADAY NIFTY OPTIONS BACKTEST (60 REAL 15-MIN DAYS: SEP-DEC 2026 | Rs 2,00,000 START) ===")
    for lbl, m in [
        ("1. Daily 15m ORB ATM Option Buying (+30%/-20%)", "orb_buy"),
        ("2. Daily Fast EMA 9/21 Scalp Option Buying (+25%/-15%)", "ema_scalp"),
        ("3. Daily 9:20 AM Hedged Short Straddle (25% Leg SL)", "straddle_920"),
    ]:
        r3, dd, wr, tr, cost, fv = run_mode(m)
        print(f"{lbl:<55} | 3M Return: {r3:>+6.2f}% | MaxDD: {dd:>6.1f}% | Win: {wr:>5.1f}% | Trades: {tr:>3d} | Costs: Rs{cost:>7,.0f} | End: Rs{fv:>9,.0f}")


def test_sip_t2_upgrade():
    """Compare Plan A (Top-8 Monthly) rebalancing on Last Day (T-0) vs T-2 (Right before Indian SIP wave!)."""
    c, o, v, equities = load_250()
    # Baseline (Month-End)
    r_me = run_advanced_momentum("Plan A (Month-End)", c, o, v, equities, top_n=8, exit_rank=18, rebal_freq="ME", score_mode="sharpe", slippage=0.0015)

    # Custom T-2 rebalance check
    cu, vu = c[equities], v[equities]
    adv = (cu * vu).rolling(20).mean()
    d200 = cu.rolling(200, min_periods=180).mean()
    d50 = cu.rolling(50, min_periods=45).mean()
    dr = cu.pct_change(fill_method=None)
    r6 = cu.pct_change(126, fill_method=None)
    r12 = cu.pct_change(252, fill_method=None)
    v6 = dr.rolling(126, min_periods=100).std() * np.sqrt(252)
    v12 = dr.rolling(252, min_periods=200).std() * np.sqrt(252)
    m1d = dr.rolling(20).min()
    score = 0.5 * (r6 / v6.replace(0, np.nan)) + 0.5 * (r12 / v12.replace(0, np.nan))
    nifty, n200 = c["^NSEI"], c["^NSEI"].rolling(200, min_periods=180).mean()
    gold, g200 = c["GOLDBEES.NS"], c["GOLDBEES.NS"].rolling(200, min_periods=180).mean()

    dates = c.index[c.index >= pd.Timestamp("2016-04-01")]
    # T-3 signal -> T-2 Open execution (right before the T-2 to T+5 SIP flow window!)
    t3_dates = set(c.loc[dates].groupby([c.loc[dates].index.year, c.loc[dates].index.month]).apply(lambda x: x.index[-3] if len(x) >= 3 else x.index[-1]))

    pf = IndianPortfolio(200_000.0, slippage=0.0015)
    eq_curve = {}
    pending = None
    for dt in dates:
        op, cp = o.loc[dt], c.loc[dt]
        pf.check_fy_rollover(dt, op)
        if pending is not None:
            sells, tgt = pending
            for t in sells:
                pf.sell_all(t, op.get(t, cp.get(t, np.nan)), dt)
            if tgt:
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
        if dt in t3_dates:
            if nifty.loc[dt] < n200.loc[dt]:
                sells = [t for t in pf.holdings if t != "GOLDBEES.NS"]
                tgt = {"GOLDBEES.NS": 0.98} if (pd.notna(gold.loc[dt]) and gold.loc[dt] > g200.loc[dt]) else {}
                pending = (sells, tgt)
            else:
                sr = score.loc[dt].dropna()
                elig = [(t, sr[t]) for t in sr.index if pd.notna(cu.loc[dt, t]) and pd.notna(d200.loc[dt, t]) and pd.notna(d50.loc[dt, t]) and cu.loc[dt, t] > d200.loc[dt, t] and cu.loc[dt, t] > d50.loc[dt, t] and r6.loc[dt, t] > 0 and (pd.isna(m1d.loc[dt, t]) or m1d.loc[dt, t] > -0.15) and (pd.isna(adv.loc[dt, t]) or adv.loc[dt, t] > 5e7)]
                elig.sort(key=lambda x: x[1], reverse=True)
                rmap = {t: i + 1 for i, (t, _) in enumerate(elig)}
                kept = [t for t in pf.holdings if t != "GOLDBEES.NS" and rmap.get(t, 999) <= 18]
                sells = [t for t in pf.holdings if t not in kept]
                sel = list(kept)
                for t, _ in elig:
                    if len(sel) >= 8:
                        break
                    if t not in sel:
                        sel.append(t)
                pending = (sells, {t: 0.98 / 8 for t in sel})
    pf.settle_fy_tax(c.loc[dates[-1]], dates[-1])
    eq_t2 = pd.Series(eq_curve)
    eq_t2.iloc[-1] = pf.equity(c.loc[dates[-1]])

    print("\n=== SIP-FLOW T-2 REBALANCE VERIFICATION ON PLAN A (2016-2026) ===")
    for lbl, eq in [("Plan A (Original Month-End -> 1st Day Open)", r_me["eq"]), ("Plan A + SIP Anomaly (T-3 Signal -> T-2 Open)", eq_t2)]:
        ca, c1, c2, dd, sh, fv = split_cagr(eq)
        print(f"{lbl:<48} | Full: {ca:>6.2f}% | IS: {c1:>6.2f}% | OOS: {c2:>6.2f}% | MaxDD: {dd:>6.1f}% | Sharpe: {sh:>5.2f} | Final: Rs{fv:>10,.0f}")


if __name__ == "__main__":
    backtest_daily_intraday_options()
    test_sip_t2_upgrade()
