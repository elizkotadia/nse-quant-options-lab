"""
STRICT SINGLE-LEDGER SEBI 50:50 AUDIT OF THE TRIPLE-ENGINE COLLATERAL STACK
No return-series approximation! Simulates ONE SINGLE Rs 2,00,000 real Indian brokerage account:
  - 65% Pledged Equity Momentum (Top-5 FIP + Breadth Shield OR Top-8 Dual Momentum, integer shares, CNC costs, 20% STCG/12.5% LTCG)
  - 35% LiquidBees / Cash Equivalent (5.5% yield, satisfies SEBI's mandatory 50:50 cash-to-collateral rule for overnight F&O!)
  - Free Usable Overnight F&O Margin = min(2 * LiquidBees_Cash * 0.90, Equity_Value * 0.70 + LiquidBees_Cash * 0.90)
  - Single-slot Nifty 10-DTE Bull Put (EMA10>50 & VIX>=15) OR BankNifty 22-DTE Bull Put (10D-High Breakout), exact integer lots, true max-loss margin, 30% F&O Business Tax!
  - Tests BOTH standard slippage (1.5pt Nifty / 3pt BN) AND harsh 2x live gap/bid-ask stress slippage (3.0pt Nifty / 6pt BN)!
"""
import os
import math
import numpy as np
import pandas as pd
from backtest_engine import IndianPortfolio, buy_cost, sell_cost, get_fy
from alpha_research import load_250
from options_lab import load_indices, bs_price_delta, skew_iv, nse_opt_leg_cost
from hunt_40_percent import split_cagr


def run_single_ledger_triple_stack(
    c, o, v, equities, df_idx,
    eq_sleeve_weight=0.65,    # 65% Equity + 35% LiquidBees -> 100% SEBI 50:50 compliant for ~63% F&O margin!
    eq_mode="fip5",           # 'fip5' or 'top8'
    opt_slip_mult=1.0,        # 1.0 = base (1.5pt/3pt), 2.0 = harsh live stress (3pt/6pt)
    start_date="2016-04-01",
):
    cu, vu = c[equities], v[equities]
    adv_inr = (cu * vu).rolling(20).mean()
    dma200 = cu.rolling(200, min_periods=180).mean()
    dma50 = cu.rolling(50, min_periods=45).mean()
    hi252 = cu.rolling(252, min_periods=200).max()
    dr = cu.pct_change(fill_method=None)
    r6 = cu.pct_change(126, fill_method=None)
    r12 = cu.pct_change(252, fill_method=None)
    v6 = dr.rolling(126, min_periods=100).std() * np.sqrt(252)
    v12 = dr.rolling(252, min_periods=200).std() * np.sqrt(252)
    m1d = dr.rolling(20).min()
    pos6 = (dr > 0).rolling(126, min_periods=100).mean()
    breadth50 = (cu > dma50).mean(axis=1)

    raw_s = 0.5 * (r6 / v6.replace(0, np.nan)) + 0.5 * (r12 / v12.replace(0, np.nan))
    score = raw_s * (0.5 + pos6) * (cu / hi252.replace(0, np.nan)) if eq_mode == "fip5" else raw_s
    top_n, exit_rank = (5, 12) if eq_mode == "fip5" else (8, 18)

    # Align index data
    common = c.index.intersection(df_idx.index)
    dates = common[common >= pd.Timestamp(start_date)]

    nifty = df_idx["nifty"]
    n_e10 = nifty.ewm(span=10, adjust=False).mean()
    n_e50 = nifty.ewm(span=50, adjust=False).mean()
    n_200 = nifty.rolling(200, min_periods=180).mean()
    bn = df_idx["bn"]
    bn_hi10 = bn.rolling(10).max().shift(1)
    vix_s = df_idx["vix"]
    gold = c["GOLDBEES.NS"]
    g_200 = gold.rolling(200, min_periods=180).mean()

    if eq_mode == "fip5":
        rebal_dates = set(dates[::10])
    else:
        rebal_dates = set(c.loc[dates].groupby([c.loc[dates].index.year, c.loc[dates].index.month]).apply(lambda x: x.index[-1]))

    # SINGLE UNIFIED ACCOUNT STATE
    pf = IndianPortfolio(200_000.0, slippage=0.0015)
    fno_fy_pnl = 0.0
    fno_cf_loss = 0.0
    fno_taxes = 0.0
    fno_costs = 0.0
    fno_trades = 0
    fno_wins = 0
    open_opt = None
    in_crash = False
    pending_eq = None
    cur_fy = get_fy(dates[0])
    r = 0.065

    eq_curve = {}
    margin_breaches = 0

    for i, dt in enumerate(dates):
        op, cp = o.loc[dt], c.loc[dt]

        # 1. Accrue 5.5% LiquidBees yield on cash sitting in account
        if i > 0 and pf.cash > 0:
            days = (dt - dates[i - 1]).days
            yld = pf.cash * (0.055 / 365.0) * days
            pf.cash += yld
            fno_fy_pnl += yld  # taxed at slab (conservative 30%)

        # 2. FY Rollover Tax Settlement (BOTH Equity STCG/LTCG AND F&O 30% Business Tax out of SAME cash!)
        fy = get_fy(dt)
        if fy != cur_fy:
            pf.settle_fy_tax(op, dt)
            net_fno = fno_fy_pnl - fno_cf_loss
            if net_fno > 0:
                tax = net_fno * 0.30
                fno_taxes += tax
                if pf.cash >= tax:
                    pf.cash -= tax
                else:
                    # Trim equity pro-rata if cash short
                    shortfall = tax - pf.cash
                    pf.cash = 0.0
                    for t in list(pf.holdings.keys()):
                        p = op.get(t, cp.get(t, np.nan))
                        if pd.notna(p) and p > 0 and shortfall > 0:
                            q_s = min(pf.qty(t), int(math.ceil(shortfall / p)))
                            if q_s > 0:
                                pf.sell(t, q_s, p, dt)
                                shortfall = max(0.0, shortfall - q_s * p)
                    pf.cash = max(0.0, pf.cash - shortfall)
                fno_cf_loss = 0.0
            else:
                fno_cf_loss = -net_fno
            fno_fy_pnl = 0.0
            cur_fy = fy

        # 3. Execute pending equity rebalance orders at Open[dt]
        if pending_eq is not None:
            sells, tgt_allocs = pending_eq
            for t in sells:
                pf.sell_all(t, op.get(t, cp.get(t, np.nan)), dt)
            if tgt_allocs is not None:
                tot_eq_now = pf.equity(op) + (open_opt["last_mtm"] if open_opt else 0.0)
                eq_budget = max(0.0, tot_eq_now * eq_sleeve_weight)
                for t in list(pf.holdings.keys()):
                    if t not in tgt_allocs:
                        pf.sell_all(t, op.get(t, cp.get(t, np.nan)), dt)
                # Trim overweight positions so cash reserve stays >= (1 - eq_sleeve_weight)
                for t, w in tgt_allocs.items():
                    p = op.get(t, cp.get(t, np.nan))
                    if pd.isna(p) or p <= 0:
                        continue
                    cur_v = pf.qty(t) * p
                    tgt_v = eq_budget * w
                    if cur_v - tgt_v > tgt_v * 0.25 and (cur_v - tgt_v) > 5000:
                        q_sell = int((cur_v - tgt_v) // p)
                        if q_sell > 0:
                            pf.sell(t, q_sell, p, dt)
                for t, w in tgt_allocs.items():
                    p = op.get(t, cp.get(t, np.nan))
                    if pd.isna(p) or p <= 0:
                        continue
                    cur_v = pf.qty(t) * p
                    tgt_v = eq_budget * w
                    diff = tgt_v - cur_v
                    min_cash_keep = tot_eq_now * (1.0 - eq_sleeve_weight - 0.03)
                    avail_buy = max(0.0, pf.cash - min_cash_keep)
                    if diff > 5000 and avail_buy > 5000 and (cur_v == 0 or diff > tgt_v * 0.25):
                        pf.buy(t, min(diff, avail_buy), p, dt)
            pending_eq = None

        # 4. Update / Exit Open Options Spread (real Nifty / BankNifty + India VIX)
        vix = float(vix_s.loc[dt])
        opt_mtm = 0.0
        if open_opt is not None:
            open_opt["dte"] -= 1
            is_bn = open_opt["is_bn"]
            S = float(bn.loc[dt] if is_bn else nifty.loc[dt])
            iv = max(0.08, vix / 100.0) * (1.22 if is_bn else 1.0)
            slip = (3.0 if is_bn else 1.5) * opt_slip_mult
            T = max(0.0, open_opt["dte"] / 252.0)
            val = sum(bs_price_delta(S, K, T, r, skew_iv(iv, S, K, "P"), "P")[0] * sq for K, sq in open_opt["legs"])
            opt_mtm = val - open_opt["ev"]
            open_opt["last_mtm"] = opt_mtm
            exit_now = (open_opt["dte"] <= open_opt["min_dte"])
            if not exit_now and not is_bn:
                if opt_mtm >= open_opt["credit"] * 0.75 or opt_mtm <= -open_opt["credit"] * 2.0:
                    exit_now = True
            if exit_now:
                ec = sum(nse_opt_leg_cost(bs_price_delta(S, K, T, r, skew_iv(iv, S, K, "P"), "P")[0], abs(sq), sq > 0, slip) for K, sq in open_opt["legs"])
                net_opt = opt_mtm - open_opt["ec"] - ec
                pf.cash += net_opt
                fno_fy_pnl += net_opt
                fno_costs += open_opt["ec"] + ec
                fno_trades += 1
                if net_opt > 0:
                    fno_wins += 1
                if pf.cash < 0:
                    margin_breaches += 1
                    # Force-sell equity to cover negative cash MTM!
                    need = -pf.cash + 5000.0
                    for t in list(pf.holdings.keys()):
                        p = cp.get(t, np.nan)
                        if pd.notna(p) and p > 0 and need > 0:
                            q_s = min(pf.qty(t), int(math.ceil(need / p)))
                            if q_s > 0:
                                pf.sell(t, q_s, p, dt)
                                need = max(0.0, need - q_s * p)
                open_opt = None
                opt_mtm = 0.0

        # 5. Enter New Options Spread ONLY within strict SEBI 50:50 Usable Overnight Margin!
        eq_holdings_val = sum(pf.qty(t) * cp.get(t, 0.0) for t in pf.holdings if pd.notna(cp.get(t, np.nan)))
        cash_collat = max(0.0, pf.cash) * 0.90        # LiquidBees 10% haircut
        noncash_collat = eq_holdings_val * 0.70       # Equity 30% haircut
        # SEBI 50:50 Rule: Non-cash collateral used cannot exceed Cash/LiquidBees collateral!
        sebi_usable_margin = cash_collat + min(noncash_collat, cash_collat)

        if open_opt is None and sebi_usable_margin >= 65_000:
            choice = None
            if n_e10.loc[dt] > n_e50.loc[dt] and vix >= 15.0:
                choice = (False, 10, 1)
            elif bn.loc[dt] > bn_hi10.loc[dt]:
                choice = (True, 22, 3)
            if choice is not None:
                is_bn, dte_e, min_d = choice
                S = float(bn.loc[dt] if is_bn else nifty.loc[dt])
                iv = max(0.08, vix / 100.0) * (1.22 if is_bn else 1.0)
                step = 100 if is_bn else 50
                slip = (3.0 if is_bn else 1.5) * opt_slip_mult
                lot_qty = max(1, int(round(1_650_000.0 / S)))
                T0 = dte_e / 252.0
                k1 = max(step, round((S * np.exp(-0.77 * iv * np.sqrt(T0))) / step) * step)
                k2 = max(step, min(k1 - step * 2, round((S * np.exp(-1.45 * iv * np.sqrt(T0))) / step) * step))
                true_margin = max(65_000.0, (k1 - k2) * lot_qty)
                n_lots = int((sebi_usable_margin * 0.90) // true_margin)
                if n_lots >= 1:
                    qty = n_lots * lot_qty
                    legs = [(k1, -qty), (k2, qty)]
                    ev = sum(bs_price_delta(S, K, T0, r, skew_iv(iv, S, K, "P"), "P")[0] * sq for K, sq in legs)
                    ec = sum(nse_opt_leg_cost(bs_price_delta(S, K, T0, r, skew_iv(iv, S, K, "P"), "P")[0], abs(sq), sq < 0, slip) for K, sq in legs)
                    if -ev > 500:
                        open_opt = {"is_bn": is_bn, "legs": legs, "ev": ev, "ec": ec, "credit": -ev, "dte": dte_e, "min_dte": min_d, "last_mtm": 0.0}

        # 6. Record true single-account end-of-day equity
        eq_curve[dt] = max(1.0, pf.equity(cp) + opt_mtm)

        # 7. Equity signals at Close[dt] for Open[dt+1]
        b50 = breadth50.loc[dt]
        n_v, n_2, n_5 = nifty.loc[dt], n_200.loc[dt], n_e50.loc[dt]
        trig_eq = dt in rebal_dates
        if eq_mode == "fip5":
            if not in_crash and pd.notna(b50) and b50 < 0.22 and n_v < n_5:
                in_crash = True
                sells = [t for t in pf.holdings if t != "GOLDBEES.NS"]
                tgt = {"GOLDBEES.NS": 0.98} if (pd.notna(gold.loc[dt]) and gold.loc[dt] > g_200.loc[dt]) else {}
                pending_eq = (sells, tgt)
                continue
            elif in_crash and pd.notna(b50) and b50 > 0.45 and n_v > n_5:
                in_crash = False
                trig_eq = True

        if trig_eq:
            bull = (n_v >= n_2) and (not in_crash)
            if not bull:
                sells = [t for t in pf.holdings if t != "GOLDBEES.NS"]
                tgt = {"GOLDBEES.NS": 0.98} if (pd.notna(gold.loc[dt]) and gold.loc[dt] > g_200.loc[dt]) else {}
                pending_eq = (sells, tgt)
            else:
                sr = score.loc[dt].dropna()
                elig = []
                for t in sr.index:
                    cv = cu.loc[dt, t]
                    if pd.notna(cv) and pd.notna(dma200.loc[dt, t]) and pd.notna(dma50.loc[dt, t]) and cv > dma200.loc[dt, t] and cv > dma50.loc[dt, t] and r6.loc[dt, t] > 0 and (pd.isna(m1d.loc[dt, t]) or m1d.loc[dt, t] > -0.15) and (pd.isna(adv_inr.loc[dt, t]) or adv_inr.loc[dt, t] > 5e7):
                        elig.append((t, sr[t]))
                elig.sort(key=lambda x: x[1], reverse=True)
                rmap = {t: idx + 1 for idx, (t, _) in enumerate(elig)}
                kept, sells = [], []
                for t in list(pf.holdings.keys()):
                    if t == "GOLDBEES.NS" or t not in rmap or rmap[t] > exit_rank:
                        sells.append(t)
                    else:
                        kept.append(t)
                sel = list(kept)
                for t, _ in elig:
                    if len(sel) >= top_n:
                        break
                    if t not in sel:
                        sel.append(t)
                pending_eq = (sells, {t: 0.98 / top_n for t in sel} if sel else {})

    # Final FY settlement
    pf.settle_fy_tax(c.loc[dates[-1]], dates[-1])
    if fno_fy_pnl - fno_cf_loss > 0:
        tax = (fno_fy_pnl - fno_cf_loss) * 0.30
        fno_taxes += tax
        pf.cash -= tax
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = max(1.0, pf.equity(c.loc[dates[-1]]) + (open_opt["last_mtm"] if open_opt else 0.0))

    ca, c1, c2, dd, sh, fv = split_cagr(eq_s)
    return {
        "cagr": ca, "is_cagr": c1, "oos_cagr": c2, "dd": dd, "sharpe": sh, "final": fv,
        "eq_trades": pf.total_trades, "fno_trades": fno_trades,
        "fno_wr": (fno_wins / fno_trades * 100.0) if fno_trades else 0.0,
        "tot_tax": pf.total_taxes + fno_taxes, "tot_cost": pf.total_costs + fno_costs,
        "breaches": margin_breaches, "eq": eq_s
    }


def main():
    c, o, v, equities = load_250()
    df_idx = load_indices()
    print("=== STRICT SINGLE-LEDGER SEBI 50:50 AUDIT (65% EQUITY + 35% LIQUIDBEES + PLEDGED NIFTY/BN BULL PUT ROTATION) ===\n")
    hdr = f"{'Configuration':<48} | {'Full CAGR':>9} | {'IS 16-21':>8} | {'OOS 22-26':>9} | {'Max DD':>7} | {'Sharpe':>6} | {'Final Value':>12} | {'F&O Win':>7} | {'Breach':>6}"
    print(hdr)
    print("-" * len(hdr))
    for label, eq_m, w, sm in [
        ("Top-8 (65/35 SEBI 50:50) + OptRot [1x Slip]", "top8", 0.65, 1.0),
        ("Top-8 (65/35 SEBI 50:50) + OptRot [2x HARSH]", "top8", 0.65, 2.0),
        ("FIP-5 (65/35 SEBI 50:50) + OptRot [1x Slip]", "fip5", 0.65, 1.0),
        ("FIP-5 (65/35 SEBI 50:50) + OptRot [2x HARSH]", "fip5", 0.65, 2.0),
        ("FIP-5 (55/45 Extra-Safe) + OptRot [1x Slip]", "fip5", 0.55, 1.0),
    ]:
        r = run_single_ledger_triple_stack(c, o, v, equities, df_idx, eq_sleeve_weight=w, eq_mode=eq_m, opt_slip_mult=sm)
        print(
            f"{label:<48} | {r['cagr']:>8.2f}% | {r['is_cagr']:>7.2f}% | {r['oos_cagr']:>8.2f}% | "
            f"{r['dd']:>6.1f}% | {r['sharpe']:>6.2f} | Rs{r['final']:>9,.0f} | {r['fno_wr']:>6.1f}% | {r['breaches']:>6d}"
        )


if __name__ == "__main__":
    main()
