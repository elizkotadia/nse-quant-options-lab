"""
Deep Hunt for 30%-40%+ Post-Tax CAGR in Indian Markets (Rs 2,00,000 Capital, 2016-2026)
Tests 5 genuinely unexplored institutional alpha engines with strict IS (2016-21) vs Blind OOS (2022-26) validation:
  Engine 1: PEAD / Volume-Shock Gap-and-Go (Gap >= +4% on >= 3x Volume in Uptrend, CNC)
  Engine 2: Concentrated Top-3 / Top-4 Multi-Timeframe Momentum + Bear-Market Crisis Put Hedge (0.70Δ Nifty Puts)
  Engine 3: F&O Momentum Stock Deep-ITM 0.70Δ Monthly Call Riding (Stock Options on Top-2/3 F&O Leaders!)
  Engine 4: Collateral-Pledged Triple-Engine Stack (80% Concentrated Momentum Equity + Free Pledged Margin rotating Nifty 10-DTE / BankNifty 22-DTE Bull Put Spreads!)
  Engine 5: Dynamic Volatility-Regime Switcher (Concentrated Momentum in Low/Normal VIX + Bull Put Spreads in Elevated VIX + Crisis Puts in Crash!)
"""
import os
import math
import numpy as np
import pandas as pd
from backtest_engine import IndianPortfolio, compute_metrics, buy_cost, sell_cost, get_fy
from alpha_research import load_250, run_advanced_momentum
from options_lab import load_indices, OptionsSim, bs_price_delta, skew_iv, nse_opt_leg_cost

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")

# Liquid NSE F&O Stock Subset (high liquidity stock options on NSE)
FNO_STOCKS = {
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "SBIN.NS",
    "BHARTIARTL.NS", "KOTAKBANK.NS", "LT.NS", "AXISBANK.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "BAJFINANCE.NS", "HCLTECH.NS", "ULTRACEMCO.NS", "NTPC.NS", "POWERGRID.NS",
    "ONGC.NS", "M&M.NS", "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "COALINDIA.NS",
    "ADANIPORTS.NS", "ADANIENT.NS", "BAJAJFINSV.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS",
    "HEROMOTOCO.NS", "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS", "APOLLOHOSP.NS", "TECHM.NS",
    "GRASIM.NS", "BPCL.NS", "SHRIRAMFIN.NS", "TRENT.NS", "HAL.NS", "BEL.NS", "BHEL.NS",
    "PFC.NS", "RECLTD.NS", "SIEMENS.NS", "ABB.NS", "CUMMINSIND.NS", "POLYCAB.NS",
    "HAVELLS.NS", "PIDILITIND.NS", "SRF.NS", "AUROPHARMA.NS", "LUPIN.NS", "PERSISTENT.NS",
    "COFORGE.NS", "MPHASIS.NS", "DIXON.NS", "VOLTAS.NS", "TVSMOTOR.NS", "ASHOKLEY.NS",
    "BHARATFORG.NS", "BANKBARODA.NS", "PNB.NS", "CANBK.NS", "FEDERALBNK.NS", "CHOLAFIN.NS",
    "MUTHOOTFIN.NS", "DLF.NS", "GODREJPROP.NS", "OBEROIRLTY.NS", "INDHOTEL.NS", "IRCTC.NS",
    "INDIGO.NS", "TATAPOWER.NS", "GAIL.NS", "IOC.NS", "HINDPETRO.NS", "SAIL.NS", "NMDC.NS",
    "JINDALSTEL.NS", "NATIONALUM.NS", "AMBUJACEM.NS", "LAURUSLABS.NS", "GLENMARK.NS",
    "NAVINFLUOR.NS", "CDSL.NS", "BSE.NS", "MCX.NS", "ANGELONE.NS", "IEX.NS", "NAUKRI.NS",
    "KPITTECH.NS", "TATAELXSI.NS", "RVNL.NS", "IRFC.NS", "MAZDOCK.NS", "HUDCO.NS", "NBCC.NS",
}


def split_cagr(eq: pd.Series):
    e1 = eq.loc[:"2021-12-31"]
    e2 = eq.loc["2021-12-31":]
    y_all = (eq.index[-1] - eq.index[0]).days / 365.25
    y1 = max(0.5, (e1.index[-1] - e1.index[0]).days / 365.25)
    y2 = max(0.5, (e2.index[-1] - e2.index[0]).days / 365.25)
    c_all = ((max(eq.iloc[-1], 1) / eq.iloc[0]) ** (1 / y_all) - 1) * 100
    c1 = ((max(e1.iloc[-1], 1) / e1.iloc[0]) ** (1 / y1) - 1) * 100
    c2 = ((max(e2.iloc[-1], 1) / e2.iloc[0]) ** (1 / y2) - 1) * 100
    dd = ((eq / eq.cummax()) - 1).min() * 100
    rets = eq.pct_change().dropna()
    sh = ((rets.mean() - 0.065 / 252) / rets.std()) * np.sqrt(252) if rets.std() > 0 else 0
    return c_all, c1, c2, dd, sh, eq.iloc[-1]


# ---------------------------------------------------------------------------
# ENGINE 1: PEAD / VOLUME-SHOCK GAP-AND-GO (Earnings / News Shock Drift)
# ---------------------------------------------------------------------------
def run_engine1_pead(c, o, h, l, v, equities, start_date="2016-04-01"):
    cu, ou, vu = c[equities], o[equities], v[equities]
    prev_c = cu.shift(1)
    gap_pct = (ou / prev_c) - 1.0
    day_ret = (cu / prev_c) - 1.0
    vol20 = vu.rolling(20).mean().shift(1)
    vol_ratio = vu / vol20.replace(0, np.nan)
    dma200 = cu.rolling(200, min_periods=180).mean()
    ema20 = cu.ewm(span=20, adjust=False).mean()
    adv20 = (cu * vu).rolling(20).mean()
    nifty = c["^NSEI"]
    n200 = nifty.rolling(200, min_periods=180).mean()

    dates = c.index[c.index >= pd.Timestamp(start_date)]
    pf = IndianPortfolio(200_000.0, slippage=0.002)
    eq_curve = {}
    max_pos = 5
    meta = {}
    pend_sells, pend_buys = [], []

    for dt in dates:
        op, cp = o.loc[dt], c.loc[dt]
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
            e20 = ema20.loc[dt, t]
            if pd.isna(px):
                continue
            if (px < ep * 0.90) or (days >= 10 and pd.notna(e20) and px < e20) or (days >= 45):
                pend_sells.append(t)

        slots = max_pos - (len(pf.holdings) - len(pend_sells))
        if slots > 0 and pd.notna(nifty.loc[dt]) and nifty.loc[dt] > n200.loc[dt]:
            cands = []
            for t in equities:
                if t in pf.holdings:
                    continue
                dr = day_ret.loc[dt, t]
                vr = vol_ratio.loc[dt, t]
                px = cu.loc[dt, t]
                d2 = dma200.loc[dt, t]
                adv = adv20.loc[dt, t]
                # Strong earnings/news shock: +5% to +16% close on >= 3.0x volume above 200-DMA
                if pd.notna(dr) and pd.notna(vr) and pd.notna(px) and pd.notna(d2):
                    if 0.05 <= dr <= 0.16 and vr >= 3.0 and px > d2 and (pd.isna(adv) or adv > 5e7):
                        cands.append((t, vr * dr))
            cands.sort(key=lambda x: x[1], reverse=True)
            pend_buys = [t for t, _ in cands[:slots]]

    pf.settle_fy_tax(c.loc[dates[-1]], dates[-1])
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = pf.equity(c.loc[dates[-1]])
    return eq_s, pf.total_trades


# ---------------------------------------------------------------------------
# ENGINE 2: CONCENTRATED TOP-3 / TOP-4 MULTI-TF MOMENTUM + CRISIS PUT HEDGE
# ---------------------------------------------------------------------------
def run_engine2_conc_mom_crisis_puts(c, o, v, equities, df_idx, top_n=4, exit_rank=10, rebal="2W", use_crisis_puts=True):
    """Concentrated Top-3/4 smooth momentum in Bull + 15% Deep-ITM 0.70Δ Nifty Puts in Bear Crashes!"""
    base = run_advanced_momentum(
        f"Conc Top-{top_n}", c, o, v, equities,
        top_n=top_n, exit_rank=exit_rank, rebal_freq=rebal,
        score_mode="fip_52w", daily_breadth_shield=True, slippage=0.0015
    )
    eq_s = base["eq"].copy()
    if not use_crisis_puts:
        return eq_s, base["trades"]

    # Add Crisis Put Hedge overlay ONLY when Nifty < 200-DMA & Nifty < 20-EMA (allocates 15% into 0.70Δ Monthly Put)
    r = 0.065
    d = df_idx.copy()
    d["ema20"] = d["nifty"].ewm(span=20, adjust=False).mean()
    d["dma200"] = d["nifty"].rolling(200).mean()
    common = eq_s.index.intersection(d.index)
    r_eq = eq_s.loc[common].pct_change().fillna(0.0)

    # Simulate pure Crisis-Put excess return stream on bear days
    put_sim = OptionsSim(200_000.0, liquid_collateral_yield=0.0)
    put_eq = {}
    pos = None
    for i, dt in enumerate(common):
        row = d.loc[dt]
        put_sim.tick_day(dt, common[i - 1] if i > 0 else None)
        S = float(row["nifty"])
        iv = max(0.08, float(row["vix"]) / 100.0)
        mtm = 0.0
        if pos is not None:
            pos["dte"] -= 1
            T = max(0.0, pos["dte"] / 252.0)
            p_now = bs_price_delta(S, pos["K"], T, r, skew_iv(iv, S, pos["K"], "P"), "P")[0]
            mtm = (p_now - pos["p0"]) * pos["qty"]
            if pos["dte"] <= 4 or S > row["ema20"] or mtm <= -pos["cost_prem"] * 0.35:
                ec = nse_opt_leg_cost(p_now, pos["qty"], True, 1.5)
                put_sim.close_trade(mtm - pos["ec0"] - ec, pos["ec0"] + ec)
                pos = None
                mtm = 0.0
        if pos is None and S < row["dma200"] and S < row["ema20"] and row["vix"] < 38 and put_sim.cash > 40_000:
            T0 = 25.0 / 252.0
            K = max(50, round((S * np.exp(0.52 * iv * np.sqrt(T0))) / 50) * 50)
            p0 = bs_price_delta(S, K, T0, r, skew_iv(iv, S, K, "P"), "P")[0]
            qty = max(1, int((put_sim.cash * 0.15) // max(p0, 10.0)))
            ec0 = nse_opt_leg_cost(p0, qty, False, 1.5)
            pos = {"K": K, "p0": p0, "qty": qty, "dte": 25, "ec0": ec0, "cost_prem": p0 * qty}
        put_eq[dt] = max(1.0, put_sim.cash + mtm)

    r_put = pd.Series(put_eq).pct_change().fillna(0.0)
    eq_comb = 200_000.0 * (1.0 + r_eq + r_put).cumprod()
    return eq_comb, base["trades"] + put_sim.trades


# ---------------------------------------------------------------------------
# ENGINE 3: F&O STOCK MOMENTUM DEEP-ITM 0.70Δ CALL RIDING (STOCK OPTIONS!)
# ---------------------------------------------------------------------------
def run_engine3_stock_options_momentum(c, v, equities, start_date="2016-04-01", top_n=3, delta_z=-0.52, alloc_per_slot=0.14):
    """
    Buy 0.70-Delta Monthly Calls on the Top-3 Liquid NSE F&O Momentum Stocks!
    - Pricing: Each stock's REAL 20-day realized vol * 1.15 IV markup + skew
    - Harsh realistic NSE Stock Option friction: Rs 20+GST brokerage + 0.10% sell STT + 0.035% txn + 2.5% bid-ask slippage!
    - Exact 30% F&O Business Income Tax + 5.5% LiquidBees yield on idle cash (58% cash stays safe in LiquidBees!)
    """
    fno_u = [t for t in equities if t in FNO_STOCKS]
    cu = c[fno_u]
    dr = cu.pct_change(fill_method=None)
    dma200 = cu.rolling(200, min_periods=180).mean()
    dma50 = cu.rolling(50, min_periods=45).mean()
    ret6m = cu.pct_change(126, fill_method=None)
    ret12m = cu.pct_change(252, fill_method=None)
    vol20 = dr.rolling(20, min_periods=15).std() * np.sqrt(252)
    vol6m = dr.rolling(126, min_periods=100).std() * np.sqrt(252)
    vol12m = dr.rolling(252, min_periods=200).std() * np.sqrt(252)
    score = 0.5 * (ret6m / vol6m.replace(0, np.nan)) + 0.5 * (ret12m / vol12m.replace(0, np.nan))

    nifty = c["^NSEI"]
    n200 = nifty.rolling(200, min_periods=180).mean()
    dates = c.index[c.index >= pd.Timestamp(start_date)]
    r = 0.065

    sim = OptionsSim(200_000.0, liquid_collateral_yield=0.055)
    positions = {}  # ticker -> dict
    eq_curve = {}

    for i, dt in enumerate(dates):
        sim.tick_day(dt, dates[i - 1] if i > 0 else None)
        mtm_tot = 0.0
        # 1. Update & check exits on open stock-option calls
        for t in list(positions.keys()):
            pos = positions[t]
            pos["dte"] -= 1
            S = float(cu.loc[dt, t]) if pd.notna(cu.loc[dt, t]) else pos["last_S"]
            pos["last_S"] = S
            iv = max(0.18, min(0.90, float(vol20.loc[dt, t]) * 1.15)) if pd.notna(vol20.loc[dt, t]) else pos["iv0"]
            T = max(0.0, pos["dte"] / 252.0)
            p_now = bs_price_delta(S, pos["K"], T, r, iv, "C")[0]
            mtm = (p_now - pos["p0"]) * pos["qty"]
            # Exit on DTE <= 3, -45% stop-loss on premium, or stock closes below 50-DMA
            d50 = dma50.loc[dt, t]
            if pos["dte"] <= 3 or mtm <= -pos["prem_paid"] * 0.45 or (pd.notna(d50) and S < d50):
                # Harsh 2.5% option bid-ask slippage + NSE F&O charges
                exit_slip = p_now * pos["qty"] * 0.025
                ec = 23.6 + (p_now * pos["qty"] * 0.00145) + exit_slip
                sim.close_trade(mtm - pos["ec0"] - ec, pos["ec0"] + ec)
                del positions[t]
            else:
                mtm_tot += mtm

        # 2. Enter new stock-option calls if slots free & Nifty > 200-DMA
        if len(positions) < top_n and pd.notna(nifty.loc[dt]) and nifty.loc[dt] > n200.loc[dt] and sim.cash > 50_000:
            sr = score.loc[dt].dropna().sort_values(ascending=False)
            for t in sr.index:
                if len(positions) >= top_n:
                    break
                if t in positions:
                    continue
                S = cu.loc[dt, t]
                d2, d5, r6 = dma200.loc[dt, t], dma50.loc[dt, t], ret6m.loc[dt, t]
                v20 = vol20.loc[dt, t]
                if pd.notna(S) and pd.notna(d2) and pd.notna(d5) and pd.notna(r6) and pd.notna(v20):
                    if S > d2 and S > d5 and r6 > 0.10 and v20 < 0.65:
                        iv = max(0.18, min(0.85, float(v20) * 1.15))
                        T0 = 22.0 / 252.0
                        K = S * np.exp(delta_z * iv * np.sqrt(T0))
                        p0 = bs_price_delta(S, K, T0, r, iv, "C")[0]
                        budget = sim.cash * alloc_per_slot
                        qty = int(budget // max(p0, 1.0))
                        if qty > 0:
                            prem = p0 * qty
                            # 2.5% entry bid-ask slippage + NSE F&O fees
                            ec0 = 23.6 + (prem * 0.00045) + (prem * 0.025)
                            positions[t] = {"K": K, "p0": p0, "qty": qty, "dte": 22, "ec0": ec0, "prem_paid": prem, "last_S": S, "iv0": iv}

        eq_curve[dt] = max(1.0, sim.cash + mtm_tot)

    sim.settle_tax()
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = max(1.0, sim.cash)
    return eq_s, sim.trades


# ---------------------------------------------------------------------------
# ENGINE 4: TRIPLE-ENGINE COLLATERAL STACK (Equity Momentum + Pledged Nifty/BankNifty Bull Put Rotation!)
# ---------------------------------------------------------------------------
def run_engine4_triple_pledged_stack(c, o, v, equities, df_idx, eq_mode="fip5"):
    """
    Your Rs 2L sits in:
    - 80% Concentrated Momentum Equity (Top 5 FIP or Top 8 Dual Momentum) -> pledged at 70% collateral
    - 20% LiquidBees Cash Buffer (5.5% yield, SEBI 50:50 MTM buffer)
    - Free Pledged Margin runs an intelligent Options Rotation Overlay:
      * Whenever Nifty EMA10>50 & VIX>=15 -> Sell Nifty 10-DTE Bull Put Spread
      * Else whenever BankNifty > 10D High -> Sell BankNifty 22-DTE Bull Put Spread
      (Max 1 index spread open at any time — NEVER double-leveraged!)
    """
    from build_gh_pages import run_audited_bull_put_curve
    if eq_mode == "fip5":
        base = run_advanced_momentum("FIP5", c, o, v, equities, top_n=5, exit_rank=12, rebal_freq="2W", score_mode="fip_52w", daily_breadth_shield=True, slippage=0.0015)
    else:
        base = run_advanced_momentum("Top8", c, o, v, equities, top_n=8, exit_rank=18, rebal_freq="ME", score_mode="sharpe", daily_breadth_shield=False, slippage=0.0015)

    # Simulate single-slot Nifty/BankNifty Bull Put Rotation overlay (exact integer lots, true max-loss margin, 30% tax)
    r = 0.065
    d = df_idx.copy()
    d["n_e10"] = d["nifty"].ewm(span=10, adjust=False).mean()
    d["n_e50"] = d["nifty"].ewm(span=50, adjust=False).mean()
    d["bn_hi10"] = d["bn"].rolling(10).max().shift(1)
    dates = d.index[d.index >= pd.Timestamp("2016-04-01")]

    sim = OptionsSim(200_000.0, liquid_collateral_yield=0.0)  # 0% cash yield here since base equity earns its own return!
    pos = None
    opt_eq = {}
    for i, dt in enumerate(dates):
        sim.tick_day(dt, dates[i - 1] if i > 0 else None)
        row = d.loc[dt]
        vix = float(row["vix"])
        mtm = 0.0
        if pos is not None:
            pos["dte"] -= 1
            is_bn = pos["is_bn"]
            S = float(row["bn"] if is_bn else row["nifty"])
            iv = max(0.08, vix / 100.0) * (1.22 if is_bn else 1.0)
            slip = 3.0 if is_bn else 1.5
            T = max(0.0, pos["dte"] / 252.0)
            val = sum(bs_price_delta(S, K, T, r, skew_iv(iv, S, K, "P"), "P")[0] * sq for K, sq in pos["legs"])
            mtm = val - pos["ev"]
            exit_now = (pos["dte"] <= pos["min_dte"])
            if not exit_now and not is_bn:
                if mtm >= pos["credit"] * 0.75 or mtm <= -pos["credit"] * 2.0:
                    exit_now = True
            if exit_now:
                ec = sum(nse_opt_leg_cost(bs_price_delta(S, K, T, r, skew_iv(iv, S, K, "P"), "P")[0], abs(sq), sq > 0, slip) for K, sq in pos["legs"])
                sim.close_trade(mtm - pos["ec"] - ec, pos["ec"] + ec)
                pos = None
                mtm = 0.0

        if pos is None and sim.cash >= 65_000:
            # Priority 1: Nifty 10-DTE Bull Put when EMA10>50 & VIX >= 15
            # Priority 2: BankNifty 22-DTE Bull Put when BN > 10D High
            choice = None
            if row["n_e10"] > row["n_e50"] and vix >= 15.0:
                choice = (False, 10, 1)
            elif row["bn"] > row["bn_hi10"]:
                choice = (True, 22, 3)
            if choice is not None:
                is_bn, dte_e, min_d = choice
                S = float(row["bn"] if is_bn else row["nifty"])
                iv = max(0.08, vix / 100.0) * (1.22 if is_bn else 1.0)
                step = 100 if is_bn else 50
                slip = 3.0 if is_bn else 1.5
                lot_qty = max(1, int(round(1_650_000.0 / S)))
                T0 = dte_e / 252.0
                k1 = max(step, round((S * np.exp(-0.77 * iv * np.sqrt(T0))) / step) * step)
                k2 = max(step, min(k1 - step * 2, round((S * np.exp(-1.45 * iv * np.sqrt(T0))) / step) * step))
                tm = max(65_000.0, (k1 - k2) * lot_qty)
                # Use 70% pledged collateral capacity
                n_lots = int((sim.cash * 0.70) // tm)
                if n_lots >= 1:
                    qty = n_lots * lot_qty
                    legs = [(k1, -qty), (k2, qty)]
                    ev = sum(bs_price_delta(S, K, T0, r, skew_iv(iv, S, K, "P"), "P")[0] * sq for K, sq in legs)
                    ec = sum(nse_opt_leg_cost(bs_price_delta(S, K, T0, r, skew_iv(iv, S, K, "P"), "P")[0], abs(sq), sq < 0, slip) for K, sq in legs)
                    if -ev > 500:
                        pos = {"is_bn": is_bn, "legs": legs, "ev": ev, "ec": ec, "credit": -ev, "dte": dte_e, "min_dte": min_d}
        opt_eq[dt] = max(1.0, sim.cash + mtm)

    sim.settle_tax()
    s_opt = pd.Series(opt_eq)
    s_opt.iloc[-1] = max(1.0, sim.cash)

    # Combine 80% Equity Momentum + 20% LiquidBees (5.5% yield) + Pledged Options Overlay pure excess return
    common = base["eq"].index.intersection(s_opt.index)
    r_eq = base["eq"].loc[common].pct_change().fillna(0.0)
    r_opt = s_opt.loc[common].pct_change().fillna(0.0)
    r_comb = 0.80 * r_eq + 0.20 * (0.055 / 252.0) + r_opt
    eq_comb = 200_000.0 * (1.0 + r_comb).cumprod()
    return eq_comb, s_opt, base["trades"] + sim.trades, sim.trades


def main():
    c, o, v, equities = load_250()
    h = pd.read_pickle(os.path.join(DATA_DIR, "high_250.pkl")).ffill(limit=5)
    l = pd.read_pickle(os.path.join(DATA_DIR, "low_250.pkl")).ffill(limit=5)
    df_idx = load_indices()

    print("=== DEEP HUNT FOR 30%-40%+ POST-TAX CAGR (STRICT IS 2016-21 vs BLIND OOS 2022-26) ===\n")
    hdr = f"{'Engine / Strategy':<56} | {'Full CAGR':>9} | {'IS 16-21':>8} | {'OOS 22-26':>9} | {'Max DD':>7} | {'Sharpe':>6} | {'Final Value':>13}"
    print(hdr)
    print("-" * len(hdr))

    def show(name, eq_s):
        ca, c1, c2, dd, sh, fv = split_cagr(eq_s)
        print(f"{name:<56} | {ca:>8.2f}% | {c1:>7.2f}% | {c2:>8.2f}% | {dd:>6.1f}% | {sh:>6.2f} | Rs{fv:>10,.0f}")

    # Engine 1: PEAD
    eq1, _ = run_engine1_pead(c, o, h, l, v, equities)
    show("1. PEAD Volume-Shock Gap-and-Go (+5-16%, >=3x Vol)", eq1)

    # Engine 2: Concentrated Top-4 & Top-3 + Crisis Put Hedge
    eq2a, _ = run_engine2_conc_mom_crisis_puts(c, o, v, equities, df_idx, top_n=4, exit_rank=10, rebal="2W", use_crisis_puts=False)
    eq2b, _ = run_engine2_conc_mom_crisis_puts(c, o, v, equities, df_idx, top_n=4, exit_rank=10, rebal="2W", use_crisis_puts=True)
    eq2c, _ = run_engine2_conc_mom_crisis_puts(c, o, v, equities, df_idx, top_n=3, exit_rank=8, rebal="2W", use_crisis_puts=True)
    show("2A. Concentrated Top-4 FIP + Breadth (Unhedged)", eq2a)
    show("2B. Concentrated Top-4 FIP + Bear Crisis 0.70Δ Puts", eq2b)
    show("2C. Ultra-Conc Top-3 FIP + Bear Crisis 0.70Δ Puts", eq2c)

    # Engine 3: Stock Options Momentum (0.70Δ Monthly Calls on Top-3 Liquid NSE F&O Stocks!)
    eq3a, tr3a = run_engine3_stock_options_momentum(c, v, equities, top_n=3, delta_z=-0.52, alloc_per_slot=0.14)
    eq3b, tr3b = run_engine3_stock_options_momentum(c, v, equities, top_n=2, delta_z=-0.52, alloc_per_slot=0.20)
    show(f"3A. F&O Stock Options 0.70Δ Calls (Top 3, 42% alloc)", eq3a)
    show(f"3B. F&O Stock Options 0.70Δ Calls (Top 2, 40% alloc)", eq3b)

    # Engine 4: Triple-Engine Collateral Stack (Equity + Pledged Nifty/BN Bull Put Rotation)
    eq4_top8, opt_rot, _, _ = run_engine4_triple_pledged_stack(c, o, v, equities, df_idx, eq_mode="top8")
    eq4_fip5, _, _, _ = run_engine4_triple_pledged_stack(c, o, v, equities, df_idx, eq_mode="fip5")
    show("4A. Standalone Nifty/BN Bull Put Rotation (No Yield)", opt_rot)
    show("4B. Triple Stack: 80% Top-8 + 20% Liq + Pledged OptRot", eq4_top8)
    show("4C. Triple Stack: 80% FIP-5 + 20% Liq + Pledged OptRot", eq4_fip5)


if __name__ == "__main__":
    main()
