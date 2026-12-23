"""
Rigorous Stability & Single-Ledger SEBI 50:50 Audit of Invention #1: Quiet-Accumulation (Pure OHLCV)
- Tests parameter neighborhood (lookback 42/63/90/126d, Top-N 5/6/8, Monthly vs 2W+Shield)
- Tests pure Quiet-Accumulation vs 50/50 Blend with Sharpe Dual Momentum
- Plugs Quiet-Accumulation into the STRICT Single-Ledger SEBI 50:50 Triple-Engine Stack (Base & 2x Harsh Slippage!)
"""
import os
import math
import numpy as np
import pandas as pd
from backtest_engine import IndianPortfolio, get_fy
from alpha_research import load_250
from options_lab import load_indices, bs_price_delta, skew_iv, nse_opt_leg_cost
from ohlc_inventions import run_factor_portfolio, cs_zscore
from hunt_40_percent import split_cagr

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")


def make_quiet_accum(cu, hu, lu, vu, lb=63):
    dr = cu.pct_change(fill_method=None)
    rng = (hu - lu).replace(0, np.nan)
    clv = ((cu - lu) - (hu - cu)) / rng
    dvol = cu * vu
    vw_clv = (clv * dvol).rolling(lb, min_periods=int(lb * 0.7)).sum() / dvol.rolling(lb, min_periods=int(lb * 0.7)).sum().replace(0, np.nan)
    up_vol = dr.clip(lower=0).rolling(lb, min_periods=int(lb * 0.7)).std()
    dn_vol = (-dr.clip(upper=0)).rolling(lb, min_periods=int(lb * 0.7)).std().replace(0, np.nan)
    asym = (up_vol / dn_vol).clip(0, 4)
    hi252 = hu.rolling(252, min_periods=180).max()
    return vw_clv * asym * (cu / hi252.replace(0, np.nan))


def run_single_ledger_custom(score_df, c, o, v, equities, df_idx, top_n=6, exit_rank=15, rebal_freq="ME", shield=False, eq_w=0.65, opt_slip_mult=1.0):
    """Exact Single-Account SEBI 50:50 Ledger using any custom pure-OHLCV score_df."""
    cu, vu = c[equities], v[equities]
    adv_inr = (cu * vu).rolling(20).mean()
    dma200 = cu.rolling(200, min_periods=180).mean()
    dma50 = cu.rolling(50, min_periods=45).mean()
    m1d = cu.pct_change(fill_method=None).rolling(20).min()
    breadth50 = (cu > dma50).mean(axis=1)

    common = c.index.intersection(df_idx.index)
    dates = common[common >= pd.Timestamp("2016-04-01")]
    nifty, bn, vix_s = df_idx["nifty"], df_idx["bn"], df_idx["vix"]
    n_e10 = nifty.ewm(span=10, adjust=False).mean()
    n_e50 = nifty.ewm(span=50, adjust=False).mean()
    n_200 = nifty.rolling(200, min_periods=180).mean()
    bn_hi10 = bn.rolling(10).max().shift(1)
    gold, g_200 = c["GOLDBEES.NS"], c["GOLDBEES.NS"].rolling(200, min_periods=180).mean()

    if rebal_freq == "2W":
        rebal_dates = set(dates[::10])
    else:
        rebal_dates = set(c.loc[dates].groupby([c.loc[dates].index.year, c.loc[dates].index.month]).apply(lambda x: x.index[-1]))

    pf = IndianPortfolio(200_000.0, slippage=0.0015)
    fno_fy_pnl = fno_cf_loss = fno_taxes = fno_costs = 0.0
    fno_trades = fno_wins = breaches = 0
    open_opt = pending_eq = None
    in_crash = False
    cur_fy = get_fy(dates[0])
    r = 0.065
    eq_curve = {}

    for i, dt in enumerate(dates):
        op, cp = o.loc[dt], c.loc[dt]
        if i > 0 and pf.cash > 0:
            yld = pf.cash * (0.055 / 365.0) * (dt - dates[i - 1]).days
            pf.cash += yld
            fno_fy_pnl += yld

        fy = get_fy(dt)
        if fy != cur_fy:
            pf.settle_fy_tax(op, dt)
            net_f = fno_fy_pnl - fno_cf_loss
            if net_f > 0:
                tax = net_f * 0.30
                fno_taxes += tax
                if pf.cash >= tax:
                    pf.cash -= tax
                else:
                    sf = tax - pf.cash
                    pf.cash = 0.0
                    for t in list(pf.holdings.keys()):
                        p = op.get(t, cp.get(t, np.nan))
                        if pd.notna(p) and p > 0 and sf > 0:
                            qs = min(pf.qty(t), int(math.ceil(sf / p)))
                            if qs > 0:
                                pf.sell(t, qs, p, dt)
                                sf = max(0.0, sf - qs * p)
                    pf.cash = max(0.0, pf.cash - sf)
                fno_cf_loss = 0.0
            else:
                fno_cf_loss = -net_f
            fno_fy_pnl = 0.0
            cur_fy = fy

        if pending_eq is not None:
            sells, tgt = pending_eq
            for t in sells:
                pf.sell_all(t, op.get(t, cp.get(t, np.nan)), dt)
            if tgt is not None:
                tot_e = pf.equity(op) + (open_opt["last_mtm"] if open_opt else 0.0)
                eq_b = max(0.0, tot_e * eq_w)
                for t in list(pf.holdings.keys()):
                    if t not in tgt:
                        pf.sell_all(t, op.get(t, cp.get(t, np.nan)), dt)
                for t, w in tgt.items():
                    p = op.get(t, cp.get(t, np.nan))
                    if pd.notna(p) and p > 0:
                        cv = pf.qty(t) * p
                        tv = eq_b * w
                        if cv - tv > tv * 0.25 and (cv - tv) > 5000:
                            qs = int((cv - tv) // p)
                            if qs > 0:
                                pf.sell(t, qs, p, dt)
                for t, w in tgt.items():
                    p = op.get(t, cp.get(t, np.nan))
                    if pd.notna(p) and p > 0:
                        cv = pf.qty(t) * p
                        tv = eq_b * w
                        diff = tv - cv
                        avail = max(0.0, pf.cash - tot_e * (1.0 - eq_w - 0.03))
                        if diff > 5000 and avail > 5000 and (cv == 0 or diff > tv * 0.25):
                            pf.buy(t, min(diff, avail), p, dt)
            pending_eq = None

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
            ex = (open_opt["dte"] <= open_opt["min_dte"])
            if not ex and not is_bn and (opt_mtm >= open_opt["credit"] * 0.75 or opt_mtm <= -open_opt["credit"] * 2.0):
                ex = True
            if ex:
                ec = sum(nse_opt_leg_cost(bs_price_delta(S, K, T, r, skew_iv(iv, S, K, "P"), "P")[0], abs(sq), sq > 0, slip) for K, sq in open_opt["legs"])
                net_o = opt_mtm - open_opt["ec"] - ec
                pf.cash += net_o
                fno_fy_pnl += net_o
                fno_costs += open_opt["ec"] + ec
                fno_trades += 1
                if net_o > 0:
                    fno_wins += 1
                if pf.cash < 0:
                    breaches += 1
                    need = -pf.cash + 5000.0
                    for t in list(pf.holdings.keys()):
                        p = cp.get(t, np.nan)
                        if pd.notna(p) and p > 0 and need > 0:
                            qs = min(pf.qty(t), int(math.ceil(need / p)))
                            if qs > 0:
                                pf.sell(t, qs, p, dt)
                                need = max(0.0, need - qs * p)
                open_opt = None
                opt_mtm = 0.0

        eq_hv = sum(pf.qty(t) * cp.get(t, 0.0) for t in pf.holdings if pd.notna(cp.get(t, np.nan)))
        cc = max(0.0, pf.cash) * 0.90
        sebi_m = cc + min(eq_hv * 0.70, cc)
        if open_opt is None and sebi_m >= 65_000:
            ch = (False, 10, 1) if (n_e10.loc[dt] > n_e50.loc[dt] and vix >= 15.0) else ((True, 22, 3) if bn.loc[dt] > bn_hi10.loc[dt] else None)
            if ch is not None:
                is_bn, dte_e, min_d = ch
                S = float(bn.loc[dt] if is_bn else nifty.loc[dt])
                iv = max(0.08, vix / 100.0) * (1.22 if is_bn else 1.0)
                step = 100 if is_bn else 50
                slip = (3.0 if is_bn else 1.5) * opt_slip_mult
                lq = max(1, int(round(1_650_000.0 / S)))
                T0 = dte_e / 252.0
                k1 = max(step, round((S * np.exp(-0.77 * iv * np.sqrt(T0))) / step) * step)
                k2 = max(step, min(k1 - step * 2, round((S * np.exp(-1.45 * iv * np.sqrt(T0))) / step) * step))
                tm = max(65_000.0, (k1 - k2) * lq)
                nl = int((sebi_m * 0.90) // tm)
                if nl >= 1:
                    qty = nl * lq
                    legs = [(k1, -qty), (k2, qty)]
                    ev = sum(bs_price_delta(S, K, T0, r, skew_iv(iv, S, K, "P"), "P")[0] * sq for K, sq in legs)
                    ec = sum(nse_opt_leg_cost(bs_price_delta(S, K, T0, r, skew_iv(iv, S, K, "P"), "P")[0], abs(sq), sq < 0, slip) for K, sq in legs)
                    if -ev > 500:
                        open_opt = {"is_bn": is_bn, "legs": legs, "ev": ev, "ec": ec, "credit": -ev, "dte": dte_e, "min_dte": min_d, "last_mtm": 0.0}

        eq_curve[dt] = max(1.0, pf.equity(cp) + opt_mtm)

        b50, nv, n2, n5 = breadth50.loc[dt], nifty.loc[dt], n_200.loc[dt], n_e50.loc[dt]
        trig = dt in rebal_dates
        if shield:
            if not in_crash and pd.notna(b50) and b50 < 0.22 and nv < n5:
                in_crash = True
                sells = [t for t in pf.holdings if t != "GOLDBEES.NS"]
                tgt = {"GOLDBEES.NS": 0.98} if (pd.notna(gold.loc[dt]) and gold.loc[dt] > g_200.loc[dt]) else {}
                pending_eq = (sells, tgt)
                continue
            elif in_crash and pd.notna(b50) and b50 > 0.45 and nv > n5:
                in_crash = False
                trig = True

        if trig:
            if nv < n2 or (shield and in_crash):
                sells = [t for t in pf.holdings if t != "GOLDBEES.NS"]
                tgt = {"GOLDBEES.NS": 0.98} if (pd.notna(gold.loc[dt]) and gold.loc[dt] > g_200.loc[dt]) else {}
                pending_eq = (sells, tgt)
            else:
                sr = score_df.loc[dt].dropna()
                elig = [(t, sr[t]) for t in sr.index if pd.notna(cu.loc[dt, t]) and pd.notna(dma200.loc[dt, t]) and cu.loc[dt, t] > dma200.loc[dt, t] and (pd.isna(m1d.loc[dt, t]) or m1d.loc[dt, t] > -0.15) and (pd.isna(adv_inr.loc[dt, t]) or adv_inr.loc[dt, t] > 5e7)]
                elig.sort(key=lambda x: x[1], reverse=True)
                rmap = {t: idx + 1 for idx, (t, _) in enumerate(elig)}
                kept = [t for t in pf.holdings if t != "GOLDBEES.NS" and rmap.get(t, 999) <= exit_rank]
                sells = [t for t in pf.holdings if t not in kept]
                sel = list(kept)
                for t, _ in elig:
                    if len(sel) >= top_n:
                        break
                    if t not in sel:
                        sel.append(t)
                pending_eq = (sells, {t: 0.98 / top_n for t in sel} if sel else {})

    pf.settle_fy_tax(c.loc[dates[-1]], dates[-1])
    if fno_fy_pnl - fno_cf_loss > 0:
        pf.cash -= (fno_fy_pnl - fno_cf_loss) * 0.30
    eq_s = pd.Series(eq_curve)
    eq_s.iloc[-1] = max(1.0, pf.equity(c.loc[dates[-1]]) + (open_opt["last_mtm"] if open_opt else 0.0))
    return eq_s, breaches


def main():
    c, o, v, equities = load_250()
    h = pd.read_pickle(os.path.join(DATA_DIR, "high_250.pkl")).ffill(limit=5)
    l = pd.read_pickle(os.path.join(DATA_DIR, "low_250.pkl")).ffill(limit=5)
    df_idx = load_indices()
    cu, hu, lu, vu = c[equities], h[equities], l[equities], v[equities]

    # Classic Sharpe Momentum for 50/50 blend test
    dr = cu.pct_change(fill_method=None)
    r6, r12 = cu.pct_change(126, fill_method=None), cu.pct_change(252, fill_method=None)
    v6, v12 = dr.rolling(126, min_periods=100).std() * np.sqrt(252), dr.rolling(252, min_periods=200).std() * np.sqrt(252)
    sharpe_m = 0.5 * (r6 / v6.replace(0, np.nan)) + 0.5 * (r12 / v12.replace(0, np.nan))

    qa42 = make_quiet_accum(cu, hu, lu, vu, 42)
    qa63 = make_quiet_accum(cu, hu, lu, vu, 63)
    qa90 = make_quiet_accum(cu, hu, lu, vu, 90)
    qa126 = make_quiet_accum(cu, hu, lu, vu, 126)
    blend = 0.55 * cs_zscore(qa63) + 0.45 * cs_zscore(sharpe_m)

    print("=== 1. QUIET-ACCUMULATION PARAMETER STABILITY (UNLEVERAGED EQUITY ONLY) ===")
    hdr = f"{'Configuration':<50} | {'Full CAGR':>9} | {'IS 16-21':>8} | {'OOS 22-26':>9} | {'Max DD':>7} | {'Sharpe':>6} | {'Final Value':>12}"
    print(hdr)
    print("-" * len(hdr))
    for lbl, sc, tn, er, fq, shld in [
        ("Quiet-Accum 42d (Top 6, Monthly)", qa42, 6, 15, "ME", False),
        ("Quiet-Accum 63d (Top 6, Monthly)", qa63, 6, 15, "ME", False),
        ("Quiet-Accum 90d (Top 6, Monthly)", qa90, 6, 15, "ME", False),
        ("Quiet-Accum 126d (Top 6, Monthly)", qa126, 6, 15, "ME", False),
        ("Quiet-Accum 63d (Top 8, Monthly)", qa63, 8, 18, "ME", False),
        ("Quiet-Accum 63d (Top 5, 2W + Breadth Shield)", qa63, 5, 12, "2W", True),
        ("55% Quiet-Accum 63d + 45% Sharpe Mom (Top 6, ME)", blend, 6, 15, "ME", False),
        ("55% Quiet-Accum 63d + 45% Sharpe Mom (Top 8, ME)", blend, 8, 18, "ME", False),
        ("55% Quiet-Accum 63d + 45% Sharpe Mom (Top 5, 2W)", blend, 5, 12, "2W", True),
    ]:
        eq, _ = run_factor_portfolio(lbl, sc, c, o, v, equities, top_n=tn, exit_rank=er, rebal_freq=fq, daily_breadth_shield=shld)
        ca, c1, c2, dd, sh, fv = split_cagr(eq)
        print(f"{lbl:<50} | {ca:>8.2f}% | {c1:>7.2f}% | {c2:>8.2f}% | {dd:>6.1f}% | {sh:>6.2f} | Rs{fv:>9,.0f}")

    print("\n=== 2. SINGLE-LEDGER SEBI 50:50 TRIPLE-ENGINE STACK WITH PURE-OHLC QUIET-ACCUMULATION ===")
    print(hdr + " | Breach")
    print("-" * (len(hdr) + 9))
    for lbl, sc, tn, er, fq, shld, sm in [
        ("QA-63 (Top 6, ME) + SEBI 50:50 OptRot [1x Slip]", qa63, 6, 15, "ME", False, 1.0),
        ("QA-63 (Top 5, 2W+Shld) + SEBI 50:50 OptRot [1x]", qa63, 5, 12, "2W", True, 1.0),
        ("QA-63 (Top 5, 2W+Shld) + SEBI 50:50 [2x HARSH]", qa63, 5, 12, "2W", True, 2.0),
        ("QA+Mom Blend (Top 6, ME) + SEBI 50:50 [1x Slip]", blend, 6, 15, "ME", False, 1.0),
        ("QA+Mom Blend (Top 5, 2W+Shld) + SEBI 50:50 [1x]", blend, 5, 12, "2W", True, 1.0),
        ("QA+Mom Blend (Top 5, 2W+Shld) + SEBI [2x HARSH]", blend, 5, 12, "2W", True, 2.0),
    ]:
        eq, br = run_single_ledger_custom(sc, c, o, v, equities, df_idx, top_n=tn, exit_rank=er, rebal_freq=fq, shield=shld, eq_w=0.65, opt_slip_mult=sm)
        ca, c1, c2, dd, sh, fv = split_cagr(eq)
        print(f"{lbl:<50} | {ca:>8.2f}% | {c1:>7.2f}% | {c2:>8.2f}% | {dd:>6.1f}% | {sh:>6.2f} | Rs{fv:>9,.0f} | {br:>6d}")


if __name__ == "__main__":
    main()
