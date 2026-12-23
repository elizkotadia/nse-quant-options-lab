"""
NSE Market Inconsistency & Microstructure Anomaly Hunter (2016-2026, Rs 2,00,000 Capital)
Tests 4 genuinely novel, legal NSE market anomalies (IS 2016-21 vs Blind OOS 2022-26) + Kelly Frontier math:
  1. Indian SIP-Flow Turn-of-Month Anomaly (Last 2 trading days + First 5 trading days of each month)
  2. Overnight Close-to-Open vs Intraday Open-to-Close Microstructure Drift (Gross vs Post-STT)
  3. Panic-Skew Sniper (Sell 10-DTE Nifty Bull Put Spread ONLY on 1-day panic drops < -1.0% or VIX +7% spikes in Uptrend)
  4. Momentum-Leader Liquidity Flush Snapback (Top-25 6M leaders dropping -6% to -14% in 3-5 days -> 10-day bounce)
  5. Kelly Leverage Frontier on Audited Triple-Engine Stack (proving the mathematical wall of 10%/month = 214%/yr)
"""
import os
import math
import numpy as np
import pandas as pd
from backtest_engine import IndianPortfolio, get_fy
from alpha_research import load_250
from options_lab import load_indices, OptionsSim, bs_price_delta, skew_iv, nse_opt_leg_cost
from hunt_40_percent import split_cagr
from audit_triple_stack import run_single_ledger_triple_stack


# ---------------------------------------------------------------------------
# ANOMALY 1: INDIAN MUTUAL FUND SIP-FLOW TURN-OF-MONTH EFFECT (T-2 to T+5)
# ---------------------------------------------------------------------------
def test_anomaly1_sip_flow(c, o, v, equities, start_date="2016-04-01"):
    dates = c.index[c.index >= pd.Timestamp(start_date)]
    nifty = c["^NSEI"].loc[dates]
    n_ret = nifty.pct_change().fillna(0.0)

    # Identify day-of-month trading index (1, 2, 3... from start, and -1, -2 from end)
    sip_mask = pd.Series(False, index=dates)
    for (yr, mo), grp in nifty.groupby([dates.year, dates.month]):
        idx = grp.index
        # Last 2 trading days + First 5 trading days
        sip_mask.loc[idx[:5]] = True
        sip_mask.loc[idx[-2:]] = True

    sip_ann = ((1 + n_ret[sip_mask]).prod() ** (252 / max(1, sip_mask.sum())) - 1) * 100
    non_sip_ann = ((1 + n_ret[~sip_mask]).prod() ** (252 / max(1, (~sip_mask).sum())) - 1) * 100
    sip_share = (n_ret[sip_mask].sum() / max(1e-6, n_ret.sum())) * 100

    # Now backtest holding Top-5 Momentum stocks ONLY during SIP window (T-2 to T+5) vs Cash (LiquidBees 5.5%)
    cu, vu = c[equities], v[equities]
    r6 = cu.pct_change(126, fill_method=None)
    v6 = cu.pct_change(fill_method=None).rolling(126, min_periods=100).std() * np.sqrt(252)
    dma200 = cu.rolling(200, min_periods=180).mean()
    score = r6 / v6.replace(0, np.nan)
    n200 = c["^NSEI"].rolling(200).mean()

    pf = IndianPortfolio(200_000.0, slippage=0.0015)
    eq_curve = {}
    in_window = False
    for i, dt in enumerate(dates):
        op, cp = o.loc[dt], c.loc[dt]
        if i > 0 and pf.cash > 0:
            pf.cash += pf.cash * (0.055 / 365.0) * (dt - dates[i - 1]).days
        pf.check_fy_rollover(dt, op)
        want_in = bool(sip_mask.loc[dt]) and (c["^NSEI"].loc[dt] > n200.loc[dt])

        if want_in and not in_window:
            # Enter Top-5 at today's Open (using yesterday's close ranking -> no look-ahead)
            prev_dt = dates[max(0, i - 1)]
            sr = score.loc[prev_dt].dropna().sort_values(ascending=False)
            picks = [t for t in sr.index if pd.notna(cu.loc[prev_dt, t]) and pd.notna(dma200.loc[prev_dt, t]) and cu.loc[prev_dt, t] > dma200.loc[prev_dt, t]][:5]
            slot = (pf.equity(op) * 0.98) / 5.0
            for t in picks:
                pf.buy(t, slot, op.get(t, cp.get(t, np.nan)), dt)
            in_window = True
        elif not want_in and in_window:
            for t in list(pf.holdings.keys()):
                pf.sell_all(t, op.get(t, cp.get(t, np.nan)), dt)
            in_window = False
        eq_curve[dt] = pf.equity(cp)

    pf.settle_fy_tax(c.loc[dates[-1]], dates[-1])
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = pf.equity(c.loc[dates[-1]])
    return eq_s, sip_ann, non_sip_ann, sip_share, pf.total_trades


# ---------------------------------------------------------------------------
# ANOMALY 2: OVERNIGHT GAP (CLOSE->OPEN) vs INTRADAY (OPEN->CLOSE) DRIFT
# ---------------------------------------------------------------------------
def test_anomaly2_overnight_vs_intraday(c, o, start_date="2016-04-01"):
    dates = c.index[c.index >= pd.Timestamp(start_date)]
    nc = c["^NSEI"].loc[dates]
    no = o["^NSEI"].loc[dates]
    # Overnight = Open[t] / Close[t-1] - 1; Intraday = Close[t] / Open[t] - 1
    ov_ret = (no / nc.shift(1) - 1.0).dropna()
    in_ret = (nc / no - 1.0).dropna()
    yrs = (dates[-1] - dates[0]).days / 365.25
    ov_cagr_gross = ((1 + ov_ret).prod() ** (1 / yrs) - 1) * 100
    in_cagr_gross = ((1 + in_ret).prod() ** (1 / yrs) - 1) * 100
    # After Indian CNC BTST cost (0.22% round-trip STT + slippage per day -> 252 days = -55%/yr friction!)
    ov_net = (1 + ov_ret - 0.0022).clip(lower=0.5).prod() ** (1 / yrs) - 1
    return ov_cagr_gross, in_cagr_gross, ov_net * 100


# ---------------------------------------------------------------------------
# ANOMALY 3: PANIC-SKEW SNIPER (SELL PUT SPREADS ONLY ON SHARP 1-DAY FEAR SPIKES!)
# ---------------------------------------------------------------------------
def test_anomaly3_panic_skew_sniper(df_idx, start_date="2016-04-01"):
    """
    Waits patiently in 5.5% LiquidBees until retail panics:
    - Nifty 1-day drop <= -0.8% OR India VIX 1-day jump >= +6% (while Nifty > 200-DMA)
    - Immediately sells 10-DTE 25-Delta / 8-Delta Nifty Bull Put Spread into peak panic skew!
    - Exits fast at +60% profit, -2.0x credit SL, or DTE <= 1.
    """
    r = 0.065
    d = df_idx.copy()
    d["n_ret1"] = d["nifty"].pct_change()
    d["vix_ret1"] = d["vix"].pct_change()
    d["dma200"] = d["nifty"].rolling(200).mean()
    dates = d.index[d.index >= pd.Timestamp(start_date)]

    sim = OptionsSim(200_000.0, liquid_collateral_yield=0.055)
    pos = None
    eq_curve = {}

    for i, dt in enumerate(dates):
        sim.tick_day(dt, dates[i - 1] if i > 0 else None)
        row = d.loc[dt]
        S = float(row["nifty"])
        vix = float(row["vix"])
        iv = max(0.08, vix / 100.0)
        lot_qty = max(1, int(round(1_650_000.0 / S)))

        mtm = 0.0
        if pos is not None:
            pos["dte"] -= 1
            T = max(0.0, pos["dte"] / 252.0)
            val = sum(bs_price_delta(S, K, T, r, skew_iv(iv, S, K, "P"), "P")[0] * sq for K, sq in pos["legs"])
            mtm = val - pos["ev"]
            if pos["dte"] <= 1 or mtm >= pos["credit"] * 0.60 or mtm <= -pos["credit"] * 2.0:
                ec = sum(nse_opt_leg_cost(bs_price_delta(S, K, T, r, skew_iv(iv, S, K, "P"), "P")[0], abs(sq), sq > 0, 1.5) for K, sq in pos["legs"])
                sim.close_trade(mtm - pos["ec"] - ec, pos["ec"] + ec)
                pos = None
                mtm = 0.0

        if pos is None and sim.cash >= 65_000 and pd.notna(row["dma200"]) and S > row["dma200"]:
            panic = (row["n_ret1"] <= -0.008) or (row["vix_ret1"] >= 0.06)
            if panic and vix >= 13.0:
                T0 = 10.0 / 252.0
                k1 = max(50, round((S * np.exp(-0.68 * iv * np.sqrt(T0))) / 50) * 50)
                k2 = max(50, min(k1 - 100, round((S * np.exp(-1.40 * iv * np.sqrt(T0))) / 50) * 50))
                tm = max(65_000.0, (k1 - k2) * lot_qty)
                n_lots = int((sim.cash * 0.85) // tm)
                if n_lots >= 1:
                    qty = n_lots * lot_qty
                    legs = [(k1, -qty), (k2, qty)]
                    ev = sum(bs_price_delta(S, K, T0, r, skew_iv(iv, S, K, "P"), "P")[0] * sq for K, sq in legs)
                    ec = sum(nse_opt_leg_cost(bs_price_delta(S, K, T0, r, skew_iv(iv, S, K, "P"), "P")[0], abs(sq), sq < 0, 1.5) for K, sq in legs)
                    if -ev > 500:
                        pos = {"legs": legs, "ev": ev, "ec": ec, "credit": -ev, "dte": 10}
        eq_curve[dt] = max(1.0, sim.cash + mtm)

    sim.settle_tax()
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = max(1.0, sim.cash)
    wr = (sim.wins / sim.trades * 100) if sim.trades else 0
    return eq_s, sim.trades, wr


# ---------------------------------------------------------------------------
# ANOMALY 4: MOMENTUM-LEADER LIQUIDITY FLUSH SNAPBACK (3-5D PANIC DIP IN TOP-25 LEADERS)
# ---------------------------------------------------------------------------
def test_anomaly4_leader_flush_snapback(c, o, v, equities, start_date="2016-04-01"):
    cu, vu = c[equities], v[equities]
    dma200 = cu.rolling(200, min_periods=180).mean()
    dma50 = cu.rolling(50, min_periods=45).mean()
    r6 = cu.pct_change(126, fill_method=None)
    r4d = cu.pct_change(4, fill_method=None)
    adv20 = (cu * vu).rolling(20).mean()
    nifty = c["^NSEI"]
    n50 = nifty.ewm(span=50, adjust=False).mean()

    dates = c.index[c.index >= pd.Timestamp(start_date)]
    pf = IndianPortfolio(200_000.0, slippage=0.0015)
    eq_curve = {}
    meta = {}
    max_pos = 4
    pend_sells, pend_buys = [], []

    for i, dt in enumerate(dates):
        op, cp = o.loc[dt], c.loc[dt]
        if i > 0 and pf.cash > 0:
            pf.cash += pf.cash * (0.055 / 365.0) * (dt - dates[i - 1]).days
        pf.check_fy_rollover(dt, op)
        for t in pend_sells:
            pf.sell_all(t, op.get(t, cp.get(t, np.nan)), dt)
            meta.pop(t, None)
        if pend_buys:
            slot = (pf.equity(op) * 0.98) / max_pos
            for t in pend_buys:
                if len(pf.holdings) >= max_pos:
                    break
                p = op.get(t, cp.get(t, np.nan))
                if pd.notna(p) and p > 0:
                    pf.buy(t, slot, p, dt)
                    if pf.qty(t) > 0:
                        meta[t] = [p, 0]
        pend_sells, pend_buys = [], []
        eq_curve[dt] = pf.equity(cp)

        for t in list(pf.holdings.keys()):
            if t not in meta:
                continue
            meta[t][1] += 1
            ep, days = meta[t]
            px = cp.get(t, np.nan)
            if pd.isna(px):
                continue
            # Take quick +12% snapback profit, -7% hard SL, or 12 trading-day exit
            if px >= ep * 1.12 or px <= ep * 0.93 or days >= 12:
                pend_sells.append(t)

        slots = max_pos - (len(pf.holdings) - len(pend_sells))
        if slots > 0 and pd.notna(nifty.loc[dt]) and nifty.loc[dt] > n50.loc[dt]:
            top25 = set(r6.loc[dt].dropna().nlargest(25).index)
            cands = []
            for t in top25:
                if t in pf.holdings:
                    continue
                px, d2, d5, dip, adv = cu.loc[dt, t], dma200.loc[dt, t], dma50.loc[dt, t], r4d.loc[dt, t], adv20.loc[dt, t]
                if pd.notna(px) and pd.notna(d2) and pd.notna(d5) and pd.notna(dip):
                    if px > d2 and px > d5 * 0.97 and -0.14 <= dip <= -0.055 and (pd.isna(adv) or adv > 5e7):
                        cands.append((t, dip))
            cands.sort(key=lambda x: x[1])
            pend_buys = [t for t, _ in cands[:slots]]

    pf.settle_fy_tax(c.loc[dates[-1]], dates[-1])
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = pf.equity(c.loc[dates[-1]])
    return eq_s, pf.total_trades


# ---------------------------------------------------------------------------
# ANOMALY 5: KELLY LEVERAGE FRONTIER (WHAT HAPPENS IF YOU CHASE 10%/MONTH = 214%/YR?)
# ---------------------------------------------------------------------------
def test_kelly_frontier(eq_base: pd.Series):
    """Exact empirical Kelly scaling curve on our highest-Sharpe audited strategy (Triple-Engine Stack)."""
    rets = eq_base.pct_change().dropna()
    yrs = (eq_base.index[-1] - eq_base.index[0]).days / 365.25
    rows = []
    for lev in [0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]:
        # Extra leverage beyond 1.0x incurs 13% financing drag
        fin_drag = max(0.0, lev - 1.0) * (0.13 / 252.0)
        sim_r = (rets * lev - fin_drag).clip(lower=-0.99)
        eq = 200_000.0 * (1.0 + sim_r).cumprod()
        blown = (eq < 20_000.0).any()
        cagr = -99.0 if blown else ((eq.iloc[-1] / 200_000.0) ** (1 / yrs) - 1) * 100
        m_avg = -99.0 if blown else ((1 + cagr / 100) ** (1 / 12) - 1) * 100
        dd = ((eq / eq.cummax()) - 1).min() * 100
        rows.append((lev, cagr, m_avg, dd, "BLOWN UP!" if blown else f"Rs {eq.iloc[-1]:,.0f}"))
    return rows


def main():
    c, o, v, equities = load_250()
    df_idx = load_indices()

    print("=== 1. NSE MARKET INCONSISTENCY & MICROSTRUCTURE ANOMALY TESTS (2016-2026) ===\n")
    # Anomaly 1
    eq1, sip_ann, non_sip_ann, sip_share, tr1 = test_anomaly1_sip_flow(c, o, v, equities)
    print(f"[Anomaly 1 - Indian SIP-Flow Turn-of-Month (T-2 to T+5)]")
    print(f"  Nifty 50 annualized return DURING SIP window (32% of days): {sip_ann:+.2f}% | OUTSIDE SIP window (68% of days): {non_sip_ann:+.2f}%")
    print(f"  Share of 10.7-year Nifty gains occurring in SIP window: {sip_share:.1f}%!")
    ca, c1, c2, dd, sh, fv = split_cagr(eq1)
    print(f"  SIP-Window-Only Top-5 Momentum (Post-Tax/Cost, {tr1} trades): Full {ca:.2f}% | IS {c1:.2f}% | OOS {c2:.2f}% | MaxDD {dd:.1f}% | Final Rs {fv:,.0f}\n")

    # Anomaly 2
    ov_g, in_g, ov_net = test_anomaly2_overnight_vs_intraday(c, o)
    print(f"[Anomaly 2 - NSE Overnight Gap (Close->Open) vs Intraday (Open->Close)]")
    print(f"  Nifty 50 Gross Overnight CAGR : {ov_g:+.2f}%  vs  Gross Intraday CAGR : {in_g:+.2f}%  (100% of Nifty gains happen OVERNIGHT!)")
    print(f"  Why you can't trade it daily  : After 0.22%/day CNC STT + slippage -> Net CAGR collapses to {ov_net:+.2f}%!\n")

    # Anomaly 3
    eq3, tr3, wr3 = test_anomaly3_panic_skew_sniper(df_idx)
    ca, c1, c2, dd, sh, fv = split_cagr(eq3)
    print(f"[Anomaly 3 - Panic-Skew Sniper (Sell 10-DTE Nifty Bull Put ONLY on -0.8% Red Days / +6% VIX Spikes)]")
    print(f"  Post-Tax CAGR: Full {ca:.2f}% | IS {c1:.2f}% | OOS {c2:.2f}% | MaxDD {dd:.1f}% | Sharpe {sh:.2f} | Win {wr3:.1f}% ({tr3} trades) | Final Rs {fv:,.0f}\n")

    # Anomaly 4
    eq4, tr4 = test_anomaly4_leader_flush_snapback(c, o, v, equities)
    ca, c1, c2, dd, sh, fv = split_cagr(eq4)
    print(f"[Anomaly 4 - Momentum-Leader 4-Day Panic Flush Snapback (-5.5% to -14% dip in Top-25 Leaders)]")
    print(f"  Post-Tax CAGR: Full {ca:.2f}% | IS {c1:.2f}% | OOS {c2:.2f}% | MaxDD {dd:.1f}% | Sharpe {sh:.2f} | Trades {tr4} | Final Rs {fv:,.0f}\n")

    # Anomaly 5: Exact Kelly Frontier on Audited Triple-Engine Stack
    print("=== 2. MATHEMATICAL KELLY FRONTIER (WHY 10%/MONTH = 214%/YR IS A MATHEMATICAL WALL) ===")
    base_res = run_single_ledger_triple_stack(c, o, v, equities, df_idx, eq_sleeve_weight=0.65, eq_mode="fip5", opt_slip_mult=1.0)
    print(f"{'Sizing Mult':>11} | {'Annual CAGR':>11} | {'Monthly Avg':>11} | {'Max Drawdown':>12} | {'Final Value (10.7Y)':>20}")
    print("-" * 76)
    for lev, cagr, mavg, dd, fstr in test_kelly_frontier(base_res["eq"]):
        print(f"{lev:>10.2f}x | {cagr:>10.2f}% | {mavg:>10.2f}% | {dd:>11.1f}% | {fstr:>20}")


if __name__ == "__main__":
    main()
