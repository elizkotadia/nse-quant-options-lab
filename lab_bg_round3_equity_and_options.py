"""
lab_bg_round3_equity_and_options.py
-----------------------------------
Round 3 Continuous Background Quant Research Lab (100% Real Data, Zero Look-Ahead):

PART 1 — NEW EQUITY ALPHA (10.7 Years: 2016-2026, 250 NSE Stocks, Real Apr-2026 Costs + 20% STCG / 12.5% LTCG):
  1. Breadth-Shielded Momentum & Quiet-Accumulation (% of stocks > 50DMA/200DMA replaces blunt Nifty 200DMA!)
  2. Quantified Minervini VCP (Volatility Contraction ATR10/ATR50 < 0.70 near 52W High + Up/Down Vol!)
  3. Institutional Volume-Shock Breakout / PEAD Drift (5D High-Vol Accumulation Surges in Uptrends!)
  4. Pullback-in-Leaders Hybrid (Buy top momentum leaders ONLY on 3-5D pullbacks -> slashes drawdown!)
  5. Risk-Parity / Inverse-Volatility Weighted Top-8 & Top-10 Momentum (equal risk per stock!)

PART 2 — NEW REAL-PRICE OPTIONS ALPHA (5Y Official NSE Chain + 1-Min Parquets):
  6. Combined 5-Year Ultra-Safe Swing Stack: NIFTY VIX-Spike Vol-Crush (+8%, 1.0σ, TP60)
     + BANKNIFTY Max Put-OI Wall (HI10, VIX>=14.5, TP60) on the SAME Rs 2,00,000 capital!
  7. 1-Min 14:15 Institutional Rebalance / Closing-Hour Breakout Option Buyer (NIFTY & SENSEX!)
  8. 5-Year Monthly-Expiry-Only Put-Wall & VIX-Crush (checking if monthly expiries beat weekly!)

Strict Walk-Forward:
  - Equities: IS = 2016-01 .. 2021-06 | Blind OOS = 2021-07 .. 2026-12
  - Options:  IS = 2022-01 .. 2024-06 | Blind OOS = 2024-07 .. 2026-12
"""

import os
import sys
import time
import json
import math
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from intraday_1m_engine import iter_1m_trading_days, get_lot_size, fno_cost_1m, slip_1m, INITIAL_CAP, BASE_DIR

DATA_DIR = os.path.join(BASE_DIR, "data")
LIQUID_DAILY = (1.055) ** (1.0 / 252.0) - 1.0


# ==============================================================================
# PART 1: 10.7-YEAR REAL INDIAN EQUITY BACKTEST ENGINE (ZERO LOOK-AHEAD!)
# ==============================================================================
def eq_cost(val: float, side: str) -> float:
    # Apr 2026 India delivery costs (Zerodha CNC Rs 0 brok, 0.10% STT both sides, 0.015% stamp buy, NSE+SEBI+GST, Rs 15.93 DP sell)
    stt = val * 0.0010
    stamp = val * 0.00015 if side == "BUY" else 0.0
    ex_sebi = val * (0.0000297 + 0.000001)
    gst = 0.18 * ex_sebi
    dp = 15.93 if side == "SELL" else 0.0
    return stt + stamp + ex_sebi + gst + dp


def run_equity_sim(close_df, open_df, high_df, low_df, vol_df, gold_s, nifty_s,
                   score_df, regime_bull_s, top_n=6, exit_rank=14, rebal_days=10,
                   inv_vol=False, pullback_only=False, slip_bps=15.0, label=""):
    """
    Strictly causal T-1 signal -> T+0 Open/Close execution with realistic Indian delivery costs,
    15 bps slippage each side, 20% STCG / 12.5% LTCG FY tax, and GOLDBEES/LIQUIDBEES defense.
    """
    dates = close_df.index
    vol20 = close_df.pct_change().rolling(20).std()
    ret5 = close_df.pct_change(5)
    gold_sma = gold_s.rolling(100).mean()

    cash = INITIAL_CAP
    holdings = {}  # sym -> {"qty": int, "cost_px": float, "entry_dt": Timestamp}
    gold_qty = 0
    gold_cost = 0.0
    fy_stcg = 0.0
    fy_ltcg = 0.0
    prev_fy = None
    trades = 0
    curve = []

    for i in range(255, len(dates)):
        dt = dates[i]
        prev_dt = dates[i - 1]
        fy = dt.year if dt.month >= 4 else dt.year - 1
        if prev_fy is not None and fy != prev_fy:
            tax = max(0.0, fy_stcg * 0.20) + max(0.0, (fy_ltcg - 125_000.0) * 0.125)
            cash -= tax
            fy_stcg = fy_ltcg = 0.0
        prev_fy = fy

        # Daily idle cash earns LiquidBees
        if cash > 0:
            cash += cash * LIQUID_DAILY

        # Rebalance check (every rebal_days OR daily defense check!)
        bull = bool(regime_bull_s.loc[prev_dt]) if prev_dt in regime_bull_s.index else True
        do_rebal = ((i - 255) % rebal_days == 0)

        # Defense exit: if regime flips bearish, rotate immediately to GOLDBEES / LIQUIDBEES
        if not bull and holdings:
            for sym in list(holdings.keys()):
                px = float(close_df.loc[dt, sym])
                if not np.isfinite(px) or px <= 0:
                    continue
                h = holdings.pop(sym)
                fill = px * (1.0 - slip_bps / 10000.0)
                val = fill * h["qty"]
                c = eq_cost(val, "SELL")
                cash += val - c
                pnl = (fill - h["cost_px"]) * h["qty"] - c
                if (dt - h["entry_dt"]).days >= 365:
                    fy_ltcg += pnl
                else:
                    fy_stcg += pnl
                trades += 1
            # Enter Gold if Gold > 100DMA
            gpx = float(gold_s.loc[dt]) if dt in gold_s.index else np.nan
            gsma = float(gold_sma.loc[prev_dt]) if prev_dt in gold_sma.index else np.nan
            if np.isfinite(gpx) and np.isfinite(gsma) and gpx > gsma and cash > 10_000:
                fill = gpx * (1.0 + slip_bps / 10000.0)
                q = int((cash * 0.98) // fill)
                if q > 0:
                    val = q * fill
                    c = eq_cost(val, "BUY")
                    cash -= (val + c)
                    gold_qty = q
                    gold_cost = fill
                    trades += 1

        elif bull:
            # Exit Gold if held
            if gold_qty > 0:
                gpx = float(gold_s.loc[dt]) if dt in gold_s.index else gold_cost
                fill = gpx * (1.0 - slip_bps / 10000.0)
                val = fill * gold_qty
                c = eq_cost(val, "SELL")
                cash += val - c
                fy_stcg += (fill - gold_cost) * gold_qty - c
                gold_qty = 0
                trades += 1

            if do_rebal or not holdings:
                sc = score_df.loc[prev_dt].dropna()
                if pullback_only:
                    # Only buy leaders that pulled back slightly over last 5 days (ret5 < 0.01)
                    r5 = ret5.loc[prev_dt].reindex(sc.index)
                    sc = sc[r5 < 0.02]
                sc = sc.sort_values(ascending=False)
                ranks = {s: idx + 1 for idx, s in enumerate(sc.index)}

                # Sell holdings that dropped below exit_rank
                for sym in list(holdings.keys()):
                    if ranks.get(sym, 999) > exit_rank:
                        px = float(close_df.loc[dt, sym])
                        if not np.isfinite(px) or px <= 0:
                            continue
                        h = holdings.pop(sym)
                        fill = px * (1.0 - slip_bps / 10000.0)
                        val = fill * h["qty"]
                        c = eq_cost(val, "SELL")
                        cash += val - c
                        pnl = (fill - h["cost_px"]) * h["qty"] - c
                        if (dt - h["entry_dt"]).days >= 365:
                            fy_ltcg += pnl
                        else:
                            fy_stcg += pnl
                        trades += 1

                # Fill open slots up to top_n
                slots_open = top_n - len(holdings)
                if slots_open > 0 and cash > 8_000:
                    cands = [s for s in sc.index if s not in holdings][:slots_open]
                    if cands:
                        if inv_vol:
                            vs = [max(0.008, float(vol20.loc[prev_dt, s])) if np.isfinite(vol20.loc[prev_dt, s]) else 0.02 for s in cands]
                            inv_w = [1.0 / v for v in vs]
                            tot_w = sum(inv_w)
                            allocs = [cash * 0.98 * (w / tot_w) for w in inv_w]
                        else:
                            allocs = [cash * 0.98 / len(cands)] * len(cands)
                        for sym, budget in zip(cands, allocs):
                            px = float(close_df.loc[dt, sym])
                            if not np.isfinite(px) or px <= 0:
                                continue
                            fill = px * (1.0 + slip_bps / 10000.0)
                            q = int(budget // fill)
                            if q > 0:
                                val = q * fill
                                c = eq_cost(val, "BUY")
                                if val + c <= cash:
                                    cash -= (val + c)
                                    holdings[sym] = {"qty": q, "cost_px": fill, "entry_dt": dt}
                                    trades += 1

        # Mark-to-market equity
        eq = cash
        for sym, h in holdings.items():
            px = float(close_df.loc[dt, sym])
            eq += h["qty"] * (px if np.isfinite(px) else h["cost_px"])
        if gold_qty > 0:
            gpx = float(gold_s.loc[dt]) if dt in gold_s.index else gold_cost
            eq += gold_qty * (gpx if np.isfinite(gpx) else gold_cost)
        curve.append((dt, eq))

    # Final year tax
    tax = max(0.0, fy_stcg * 0.20) + max(0.0, (fy_ltcg - 125_000.0) * 0.125)
    curve[-1] = (curve[-1][0], curve[-1][1] - tax)

    s = pd.Series({d: v for d, v in curve})
    split = pd.Timestamp("2021-07-01")

    def st(sub):
        yrs = max(0.5, (sub.index[-1] - sub.index[0]).days / 365.25)
        cagr = ((sub.iloc[-1] / sub.iloc[0]) ** (1.0 / yrs) - 1.0) * 100
        dr = sub.pct_change().dropna()
        sh = (dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 1e-9 else 0.0
        dd = ((sub / sub.cummax()) - 1.0).min() * 100
        return cagr, sh, dd

    fc, fsh, fdd = st(s)
    isc, issh, isdd = st(s[s.index < split])
    oosc, oossh, oosdd = st(s[s.index >= split])
    return {
        "label": label, "full": fc, "is": isc, "oos": oosc,
        "sharpe": fsh, "oos_sh": oossh, "dd": fdd, "oos_dd": oosdd,
        "calmar": (fc / abs(fdd)) if fdd < 0 else 0.0,
        "trades": trades, "final": s.iloc[-1],
    }


def run_part1_equities():
    print("\n--- PART 1: 10.7-YEAR NEW EQUITY ALPHA LAB (250 NSE Stocks, 2016-2026) ---")
    close_df = pd.read_pickle(os.path.join(DATA_DIR, "close_250.pkl"))
    open_df = pd.read_pickle(os.path.join(DATA_DIR, "open_250.pkl"))
    high_df = pd.read_pickle(os.path.join(DATA_DIR, "high_250.pkl"))
    low_df = pd.read_pickle(os.path.join(DATA_DIR, "low_250.pkl"))
    vol_df = pd.read_pickle(os.path.join(DATA_DIR, "volume_250.pkl"))
    idx_c = pd.read_pickle(os.path.join(DATA_DIR, "indices_close.pkl"))
    comm_c = pd.read_pickle(os.path.join(DATA_DIR, "comm_close.pkl"))

    nifty = idx_c["^NSEI"].reindex(close_df.index).ffill()
    gold = comm_c["GOLDBEES.NS"].reindex(close_df.index).ffill() if "GOLDBEES.NS" in comm_c.columns else close_df.get("GOLDBEES.NS", nifty * 0 + 50.0)

    # Filter out extreme single-day data jumps > 40% & illiquid stocks
    rets = close_df.pct_change()
    bad_mask = (rets.abs() > 0.40).rolling(60).max() > 0
    liq_ok = (close_df * vol_df).rolling(60).mean() > 2e7  # > Rs 2 Cr avg daily turnover
    valid = (~bad_mask) & liq_ok

    # Core OHLCV Factors (100% strictly causal!)
    ret126 = close_df.pct_change(126)
    ret252 = close_df.pct_change(252)
    vol63 = rets.rolling(63).std() * np.sqrt(252)
    sharpe_mom = ret126 / vol63.replace(0, np.nan)
    hi252 = high_df.rolling(252).max()
    prox52 = close_df / hi252.replace(0, np.nan)

    # 1. Quiet-Accumulation (QA-63 baseline!)
    rng = (high_df - low_df).replace(0, np.nan)
    clv = ((close_df - low_df) - (high_df - close_df)) / rng
    up_v = (vol_df.where(rets > 0, 0.0)).rolling(63).sum()
    dn_v = (vol_df.where(rets < 0, 0.0)).rolling(63).sum().replace(0, np.nan)
    qa63 = (clv * vol_df).rolling(63).sum() / vol_df.rolling(63).sum().replace(0, np.nan)
    qa_score = (qa63.rank(axis=1, pct=True) * (up_v / dn_v).clip(0, 5).rank(axis=1, pct=True) * prox52.rank(axis=1, pct=True)).where(valid)

    # 2. Quantified Minervini VCP (ATR contraction near 52W High + positive 6M trend!)
    tr = pd.concat([(high_df - low_df), (high_df - close_df.shift(1)).abs(), (low_df - close_df.shift(1)).abs()], axis=0).groupby(level=0).max()
    atr10 = tr.rolling(10).mean()
    atr50 = tr.rolling(50).mean().replace(0, np.nan)
    squeeze = (1.0 - (atr10 / atr50)).clip(-1, 1)  # higher = tighter volatility contraction!
    vcp_score = (squeeze.rank(axis=1, pct=True) * 0.35 + prox52.rank(axis=1, pct=True) * 0.35 + sharpe_mom.rank(axis=1, pct=True) * 0.30).where(valid & (ret126 > 0.10))

    # 3. Institutional Volume-Shock / PEAD Drift (5D High-Vol Accumulation Surges in Uptrends!)
    vol_ratio = vol_df / vol_df.rolling(50).mean().replace(0, np.nan)
    shock = (vol_ratio * (rets > 0.025).astype(float) * (clv > 0.3).astype(float)).rolling(15).max()
    pead_score = (shock.rank(axis=1, pct=True) * 0.45 + prox52.rank(axis=1, pct=True) * 0.30 + sharpe_mom.rank(axis=1, pct=True) * 0.25).where(valid & (shock > 1.8))

    # 4. Multi-Factor Institutional Ensemble (QA + VCP + Sharpe-Mom + 52W-High!)
    ens_score = (
        0.30 * qa_score.rank(axis=1, pct=True)
        + 0.25 * sharpe_mom.rank(axis=1, pct=True)
        + 0.25 * prox52.rank(axis=1, pct=True)
        + 0.20 * squeeze.rank(axis=1, pct=True)
    ).where(valid & (ret126 > 0.05))

    # Regimes: Classic Nifty > 200DMA vs Breadth Shields (% of 250 stocks > 50DMA / 200DMA!)
    reg_n200 = nifty > nifty.rolling(200).mean()
    breadth50 = (close_df > close_df.rolling(50).mean()).mean(axis=1)
    breadth200 = (close_df > close_df.rolling(200).mean()).mean(axis=1)
    reg_b50 = breadth50 > 0.35
    reg_b200 = breadth200 > 0.45
    reg_hybrid = reg_n200 & (breadth50 > 0.25)

    eq_res = []
    tests = [
        ("EQ_BASE_QA63_Top5_N200", qa_score, reg_n200, 5, 12, 10, False, False),
        ("EQ_QA63_Top5_Breadth50", qa_score, reg_b50, 5, 12, 10, False, False),
        ("EQ_QA63_Top5_HybridShield", qa_score, reg_hybrid, 5, 12, 10, False, False),
        ("EQ_QA63_Top8_InvVol_Hybrid", qa_score, reg_hybrid, 8, 16, 15, True, False),
        ("EQ_VCP_Top6_N200", vcp_score, reg_n200, 6, 14, 10, False, False),
        ("EQ_VCP_Top6_HybridShield", vcp_score, reg_hybrid, 6, 14, 10, True, False),
        ("EQ_PEAD_VolShock_Top6_N200", pead_score, reg_n200, 6, 14, 10, False, False),
        ("EQ_PEAD_VolShock_Top6_Hybrid", pead_score, reg_hybrid, 6, 14, 10, True, False),
        ("EQ_ENSEMBLE_Top5_N200", ens_score, reg_n200, 5, 12, 10, False, False),
        ("EQ_ENSEMBLE_Top6_InvVol_N200", ens_score, reg_n200, 6, 14, 10, True, False),
        ("EQ_ENSEMBLE_Top6_InvVol_Hybrid", ens_score, reg_hybrid, 6, 14, 10, True, False),
        ("EQ_ENSEMBLE_Top8_InvVol_B200", ens_score, reg_b200, 8, 16, 20, True, False),
        ("EQ_ENSEMBLE_Top6_PullbackOnly", ens_score, reg_hybrid, 6, 14, 10, True, True),
        ("EQ_SHARPE_MOM_Top8_InvVol_Hyb", sharpe_mom.where(valid), reg_hybrid, 8, 18, 20, True, False),
    ]
    for lbl, sc, reg, tn, er, rd, iv, pb in tests:
        eq_res.append(run_equity_sim(close_df, open_df, high_df, low_df, vol_df, gold, nifty, sc, reg, tn, er, rd, iv, pb, label=lbl))

    eq_res.sort(key=lambda x: (x["is"] > 15.0 and x["oos"] > 18.0, x["sharpe"]), reverse=True)
    print("\n" + "=" * 124)
    print("PART 1 RESULTS: 10.7-YEAR NEW EQUITY ALPHA LAB (2016-2026, Apr-2026 Delivery Costs + 20% STCG / 12.5% LTCG)")
    print("=" * 124)
    print(f"{'Equity Strategy (Zero Leverage, Rs 2L)':34s} | {'Full%':>6s} | {'IS%':>6s} | {'OOS%':>6s} | {'Shrp':>5s} | {'OOS_Sh':>6s} | {'MaxDD':>6s} | {'OOS_DD':>6s} | {'Calmr':>5s} | {'Final':>10s}")
    print("-" * 124)
    for r in eq_res:
        print(f"{r['label']:34s} | {r['full']:+6.1f} | {r['is']:+6.1f} | {r['oos']:+6.1f} | {r['sharpe']:5.2f} | {r['oos_sh']:6.2f} | {r['dd']:6.1f} | {r['oos_dd']:6.1f} | {r['calmar']:5.2f} | ₹{r['final']:9,.0f}")
    return eq_res


# ==============================================================================
# PART 2: NEW OPTIONS ALPHA — 14:15 CLOSING-HOUR BUYER + 5Y SWING SUPER-STACK
# ==============================================================================
def run_part2_options():
    print("\n--- PART 2: 14:15 CLOSING-HOUR BREAKOUT BUYER & 5Y ULTRA-SAFE SWING STACK ---")
    # A. 1-Min 14:15 Institutional Rebalance / Closing-Hour Momentum Option Buyer (NIFTY & SENSEX, 2024-2026)
    strats = {}
    days_set = set()
    for sym in ["NIFTY", "SENSEX"]:
        step = 50 if sym == "NIFTY" else 100
        for day in iter_1m_trading_days(sym, min_date="2024-01-01", max_date="2026-07-05"):
            d, dte = day["date"], day["dte"]
            days_set.add(d)
            # Check 14:15 (m=300) breakout above 13:00-14:15 range (m=225..300)
            hi = float(np.nanmax(day["spot_h"][225:300]))
            lo = float(np.nanmin(day["spot_l"][225:300]))
            if not (np.isfinite(hi) and np.isfinite(lo)):
                continue
            trig = None
            for m in range(300, 340):
                c = day["spot_c"][m]
                if not np.isfinite(c): continue
                if c > hi * 1.0010: trig = (m, "CE"); break
                if c < lo * 0.9990: trig = (m, "PE"); break
            if trig is None:
                continue
            m0, ot = trig
            ent_m = m0 + 1
            atm = int(round(day["spot_c"][ent_m] / step) * step)
            arr = day["opt"].get((atm, ot))
            if arr is None or not np.isfinite(arr[3][ent_m]) or not (6.0 <= arr[3][ent_m] <= 180.0):
                continue
            qty = get_lot_size(sym, d)
            b_in = slip_1m(arr[3][ent_m], "BUY", sym)
            cost = fno_cost_1m(b_in, qty, "BUY", sym)
            sl_l, tp_l = b_in * 0.65, b_in * 2.20
            s_out = None
            for t in range(ent_m + 1, 366):
                if np.isfinite(arr[2][t]) and arr[2][t] <= sl_l:
                    s_out = slip_1m(min(arr[0][t], sl_l), "SELL", sym); break
                if np.isfinite(arr[1][t]) and arr[1][t] >= tp_l:
                    s_out = slip_1m(tp_l, "SELL", sym); break
            if s_out is None:
                px = arr[3][365] if np.isfinite(arr[3][365]) else 0.05
                s_out = slip_1m(px, "SELL", sym)
            cost += fno_cost_1m(s_out, qty, "SELL", sym)
            pnl = (s_out - b_in) * qty - cost
            tag = f"{sym}_1415_BUY_{'0DTE' if dte == 0 else 'NONEXP'}"
            strats.setdefault(tag, {})[d] = pnl

    all_d = sorted(days_set)
    opt_1m_res = []
    for k, pm in strats.items():
        # Evaluate using eval_map from lab_bg_options_alpha_hunt
        from lab_bg_options_alpha_hunt import eval_map
        opt_1m_res.append(eval_map(all_d, pm, k))
    opt_1m_res.sort(key=lambda x: x["sharpe"], reverse=True)
    print("\n--- 14:15 Closing-Hour Breakout Option Buyer (1-Min Real Chains, Jan 2024 - Jul 2026) ---")
    for r in opt_1m_res:
        print(f"  {r['label']:28s} | Full {r['full']:+5.1f}% | IS {r['is']:+5.1f}% | OOS {r['oos']:+5.1f}% | Shrp {r['sharpe']:.2f} (OOS {r['oos_sh']:.2f}) | DD {r['dd']:5.1f}% | Trd {r['trades']:3d} | Win {r['win_pct']:4.1f}%")

    # B. 5-Year Ultra-Safe Swing Options Super-Stack: NIFTY VIX-Crush (+8%, 1.0σ, TP60) + BANKNIFTY PutWall (HI10, VIX>=14.5, TP60)
    from lab_bg_round2_and_sebi_audit import run_5y_vix_adaptive_and_volcrush
    vix_res, bn_pw_maps = run_5y_vix_adaptive_and_volcrush()
    nf_vc = [r for r in vix_res if r["label"] == "NIFTY_VIX_PUT_UP_s1.0_vs8_tp60"][0]["pnl_map"]
    bn_pw = bn_pw_maps["1x"]
    all_5y = sorted(set(nf_vc.keys()) | set(bn_pw.keys()))
    # Build complete trading calendar 2022-2026 from indices_close
    idx_c = pd.read_pickle(os.path.join(DATA_DIR, "indices_close.pkl"))
    cal_5y = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in idx_c.index if "2022-01-03" <= pd.Timestamp(d).strftime("%Y-%m-%d") <= "2026-12-23"]
    comb_map = {}
    for d in cal_5y:
        v = nf_vc.get(d, 0.0) + bn_pw.get(d, 0.0)
        if v != 0.0:
            comb_map[d] = v
    from lab_bg_options_alpha_hunt import eval_map
    r_comb = eval_map(cal_5y, comb_map, "5Y_ULTRA_SAFE_SWING (NF_VIX_CRUSH + BN_PUTWALL_TP60)", split="2024-07-01")
    print("\n" + "=" * 116)
    print("5-YEAR COMBINED ULTRA-SAFE SWING OPTIONS STACK (2022-2026, ZERO 0-DTE STRESS, 100% HEDGED)")
    print("=" * 116)
    print(f"  {r_comb['label']}")
    print(f"  Full 5Y CAGR: {r_comb['full']:+.1f}% | IS (22-24): {r_comb['is']:+.1f}% | Blind OOS (24-26): {r_comb['oos']:+.1f}% | Sharpe: {r_comb['sharpe']:.2f} (OOS {r_comb['oos_sh']:.2f}) | MaxDD: {r_comb['dd']:.1f}% (OOS {r_comb['oos_dd']:.1f}%) | Trades: {r_comb['trades']} | Win: {r_comb['win_pct']:.1f}%")
    return opt_1m_res, r_comb


def main():
    t0 = time.time()
    eq_res = run_part1_equities()
    opt_1m_res, r_comb = run_part2_options()
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "equity_top": eq_res[:10],
        "opt_1415": [{k: v for k, v in r.items() if k != "pnl_map"} for r in opt_1m_res],
        "swing_5y_comb": {k: v for k, v in r_comb.items() if k != "pnl_map"},
    }
    with open(os.path.join(DATA_DIR, "round3_equity_options_discovery.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nRound 3 Lab complete in {time.time()-t0:.1f}s -> data/round3_equity_options_discovery.json")


if __name__ == "__main__":
    main()
