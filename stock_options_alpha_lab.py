"""
stock_options_alpha_lab.py
--------------------------
100% REAL MARKET-PRICED NSE SINGLE-STOCK F&O OPTIONS LAB (2024-2026).
Uses OFFICIAL NSE F&O Bhavcopy Stock Options (STO / OPTSTK) across 130+ F&O stocks
paired with our proven Quiet-Accumulation 63d (pure OHLCV) + Stock Option-Chain
OI/Breakout signals!

Strict Realism Rules:
  - 100% REAL NSE Stock Option closes, real historical NSE lot sizes, real strikes
  - Wide realistic stock-option bid-ask slippage: 1.5% + Rs 0.50/share per leg (AND 2x stress!)
  - Exact Apr-2026 NSE F&O brokerage (Rs 20/leg), 0.10% sell STT, NSE txn, stamp, 18% GST, 30% FY tax
  - ZERO physical delivery risk: every position closed strictly by DTE <= 4!
  - Strict Rs 2,00,000 capital lot affordability (never assumes fractional lots!)
  - Strict IS (Jan 2024 - Jun 2025) vs Blind OOS (Jul 2025 - Dec 2026) + Monthly % Return
"""

import os
import math
import time
import numpy as np
import pandas as pd

from option_chain_lab import fno_leg_cost, INITIAL_CAP, LIQUIDBEES_YIELD
from alpha_research import load_250
from test_quiet_accum_audit import make_quiet_accum

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
STK_OPT_PKL = os.path.join(DATA_DIR, "nse_stock_options_2024_2026.pkl")
SPLIT_DT = pd.Timestamp("2025-07-01")


def stk_slippage(price, side, slip_mult=1.0):
    """Wider realistic stock-option bid-ask slippage: 1.5% + Rs 0.50/share per leg."""
    slip = max(0.50, 0.015 * price) * slip_mult
    return (price + slip) if side == "BUY" else max(0.05, price - slip)


class RealStockOptionDB:
    def __init__(self, df):
        # Deterministic dedup keeping main liquid session
        sub = df.sort_values(["oi", "volume"], ascending=[False, False]).drop_duplicates(
            subset=["date", "symbol", "expiry", "strike", "opt_type"], keep="first"
        )
        dates = sub["date"].values.astype("datetime64[D]")
        syms = sub["symbol"].astype(str).values
        exps = sub["expiry"].values.astype("datetime64[D]")
        strikes = sub["strike"].astype(float).values
        otypes = sub["opt_type"].astype(str).values
        closes = sub["close"].astype(float).values
        spots = sub["spot"].astype(float).values
        ois = sub["oi"].astype(float).values
        chg_ois = sub["chg_oi"].astype(float).values
        vols = sub["volume"].astype(float).values
        lots = sub["lot_size"].astype(int).values

        self.q = {}           # (d, sym, exp, strike, ot) -> (close, spot, oi, vol, lot)
        self.day_sym = {}     # (d, sym, ot) -> list of (exp, strike, close, spot, oi, chg_oi, vol, lot)
        self.symbols = sorted(set(syms))

        for d, s, e, k, ot, c, sp, oi, coi, v, lt in zip(dates, syms, exps, strikes, otypes, closes, spots, ois, chg_ois, vols, lots):
            if np.isnan(c) or c <= 0.10 or lt <= 0:
                continue
            self.q[(d, s, e, k, ot)] = (c, sp, oi, v, lt)
            key = (d, s, ot)
            if key not in self.day_sym:
                self.day_sym[key] = []
            self.day_sym[key].append((e, k, c, sp, oi, coi, v, lt))

    def get(self, dt_ts, sym, exp_d64, k, ot):
        d = np.datetime64(dt_ts.date(), "D")
        return self.q.get((d, sym, exp_d64, k, ot), None)

    def find_contract(self, dt_ts, sym, ot, target_moneyness, min_dte=12, max_dte=38, min_oi=1):
        """
        target_moneyness: target strike / spot (e.g., 1.00 = ATM, 0.96 = 4% ITM Call or 4% OTM Put, 1.06 = 6% OTM Call).
        Returns (exp, strike, close, spot, oi, vol, lot) or None.
        """
        d = np.datetime64(dt_ts.date(), "D")
        cands = self.day_sym.get((d, sym, ot), [])
        if not cands:
            return None
        # Pick earliest expiry in [min_dte, max_dte]
        valid_exps = sorted({e for e, *_ in cands if min_dte <= int((e - d).astype(int)) <= max_dte})
        if not valid_exps:
            return None
        exp = valid_exps[0]
        exp_rows = [r for r in cands if r[0] == exp and r[2] >= 1.0 and (r[4] >= min_oi or r[6] > 0)]
        if not exp_rows:
            return None
        spot = exp_rows[0][3]
        target_k = spot * target_moneyness
        best = min(exp_rows, key=lambda r: abs(r[1] - target_k))
        if abs(best[1] - target_k) / spot > 0.045:
            return None
        return best  # (exp, strike, close, spot, oi, chg_oi, vol, lot)

    def chain_oi_signal(self, dt_ts, sym):
        """Returns (pcr_oi, net_put_minus_call_chg_oi) for near expiry."""
        d = np.datetime64(dt_ts.date(), "D")
        ce = self.day_sym.get((d, sym, "CE"), [])
        pe = self.day_sym.get((d, sym, "PE"), [])
        if not ce or not pe:
            return np.nan, np.nan
        ce_oi = sum(r[4] for r in ce)
        pe_oi = sum(r[4] for r in pe)
        if ce_oi <= 0:
            return np.nan, np.nan
        ce_chg = sum(r[5] for r in ce)
        pe_chg = sum(r[5] for r in pe)
        return pe_oi / ce_oi, (pe_chg - ce_chg) / (ce_oi + pe_oi)


def summarize_stk(name, eq, trades):
    def m(s):
        if len(s) < 20:
            return 0.0, 0.0, 0.0
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        tot = s.iloc[-1] / s.iloc[0]
        cagr = (tot ** (1.0 / yrs) - 1.0) * 100.0 if (yrs > 0 and tot > 0) else -99.0
        r = s.pct_change().dropna()
        shrp = (r.mean() / r.std() * math.sqrt(252)) if r.std() > 1e-9 else 0.0
        dd = ((s / s.cummax()) - 1.0).min() * 100.0
        return cagr, shrp, dd

    full_c, shrp, dd = m(eq)
    is_c, _, _ = m(eq[eq.index < SPLIT_DT])
    oos_c, _, _ = m(eq[eq.index >= SPLIT_DT])
    mo = ((1.0 + max(-0.99, full_c / 100.0)) ** (1.0 / 12.0) - 1.0) * 100.0
    m_eq = eq.resample("ME").last().pct_change().dropna() * 100.0
    pos_mo = (m_eq > 0).mean() * 100.0 if len(m_eq) else 0.0
    n_tr = len(trades)
    win = (sum(1 for t in trades if t > 0) / n_tr * 100.0) if n_tr else 0.0
    return {
        "name": name, "mo": mo, "full": full_c, "is": is_c, "oos": oos_c,
        "sharpe": shrp, "dd": dd, "trades": n_tr, "win": win, "pos_mo": pos_mo,
        "final": float(eq.iloc[-1]), "eq": eq,
    }


def run_stock_options_sim(
    db: RealStockOptionDB,
    dates,
    pick_trades_fn,
    name: str,
    max_slots: int = 3,
    alloc_per_slot: float = 0.20,
    tp_pct: float = 0.80,
    sl_pct: float = 0.35,
    max_hold_days: int = 18,
    is_credit: bool = False,
    slip_mult: float = 1.0,
):
    """
    Multi-slot Real Single-Stock F&O Options Simulator.
    Each trade spec from pick_trades_fn(dt, i, open_syms):
      list of dicts: {
        "sym": str, "exp": exp_d64, "legs": [(strike, ot, side, close, lot), ...],
        "margin_per_lot": float (for credit spreads)
      }
    """
    cash = INITIAL_CAP
    fy_pnl = 0.0
    prev_fy = None
    positions = []  # list of active position dicts
    eq_curve = []
    trades = []

    for i, dt in enumerate(dates):
        d64 = np.datetime64(dt.date(), "D")
        fy = dt.year if dt.month >= 4 else dt.year - 1
        if prev_fy is not None and fy != prev_fy:
            if fy_pnl > 0:
                cash -= fy_pnl * 0.30
            fy_pnl = 0.0
        prev_fy = fy

        cash += max(0.0, cash) * (LIQUIDBEES_YIELD / 252.0)

        # 1. Manage open positions (ZERO physical delivery risk: forced exit at DTE <= 4!)
        still_open = []
        for pos in positions:
            dte = int((pos["exp"] - d64).astype(int))
            days_held = (dt - pos["entry_date"]).days
            cur_val = 0.0
            leg_pxs = []
            for k, ot, side in pos["legs"]:
                q = db.get(dt, pos["sym"], pos["exp"], k, ot)
                if q is not None:
                    c_px = q[0]
                    pos["last_px"][(k, ot)] = c_px
                else:
                    c_px = pos["last_px"].get((k, ot), 0.10)
                leg_pxs.append((k, ot, side, c_px))
                if is_credit:
                    cur_val += c_px if side == "SELL" else -c_px
                else:
                    cur_val += c_px if side == "BUY" else -c_px

            do_exit = (dte <= 4) or (days_held >= max_hold_days)
            if not do_exit:
                if is_credit:
                    if cur_val <= pos["entry_net"] * (1.0 - tp_pct) or cur_val >= pos["entry_net"] * (1.0 + sl_pct):
                        do_exit = True
                else:
                    if cur_val >= pos["entry_net"] * (1.0 + tp_pct) or cur_val <= pos["entry_net"] * (1.0 - sl_pct):
                        do_exit = True

            if do_exit:
                qty = pos["qty"]
                x_cf = 0.0
                x_cost = 0.0
                for k, ot, side, c_px in leg_pxs:
                    close_side = "BUY" if side == "SELL" else "SELL"
                    f_px = stk_slippage(c_px, close_side, slip_mult)
                    x_cf += (-f_px * qty) if close_side == "BUY" else (f_px * qty)
                    x_cost += fno_leg_cost(f_px, qty, close_side)
                tpnl = pos["entry_cf"] + x_cf - pos["entry_cost"] - x_cost
                cash += x_cf - x_cost
                fy_pnl += tpnl
                trades.append(tpnl)
            else:
                still_open.append(pos)
        positions = still_open

        # 2. Open new positions if free slots available
        used_margin = sum(p["margin_used"] for p in positions)
        if len(positions) < max_slots and (cash - used_margin) > 25_000:
            open_syms = {p["sym"] for p in positions}
            cands = pick_trades_fn(dt, i, open_syms)
            for cand in cands:
                if len(positions) >= max_slots:
                    break
                sym = cand["sym"]
                if sym in open_syms:
                    continue
                exp = cand["exp"]
                legs_info = cand["legs"]  # [(k, ot, side, close, lot), ...]
                lot_sz = int(legs_info[0][4])
                if is_credit:
                    raw_net = sum((c if s == "SELL" else -c) for _, _, s, c, _ in legs_info)
                    if raw_net < 2.0:
                        continue
                    m_lot = max(cand.get("margin_per_lot", 55_000.0), 45_000.0)
                    slot_budget = min(cash * alloc_per_slot, max(0.0, cash * 0.85 - used_margin))
                    lots = int(slot_budget // m_lot)
                    # Allow 1 lot if total free margin supports it and slot_budget >= 60% of 1 lot
                    if lots == 0 and (cash * 0.85 - used_margin) >= m_lot and slot_budget >= m_lot * 0.55:
                        lots = 1
                    lots = max(0, min(lots, 5))
                    m_used = m_lot * lots
                else:
                    raw_net = sum((c if s == "BUY" else -c) for _, _, s, c, _ in legs_info)
                    if raw_net < 2.0:
                        continue
                    cost_per_lot = raw_net * lot_sz
                    slot_budget = min(cash * alloc_per_slot, max(0.0, cash * 0.85 - used_margin))
                    lots = int(slot_budget // cost_per_lot)
                    if lots == 0 and (cash * 0.85 - used_margin) >= cost_per_lot and cost_per_lot <= cash * min(0.40, alloc_per_slot * 1.4):
                        lots = 1
                    lots = max(0, min(lots, 10))
                    m_used = cost_per_lot * lots

                if lots < 1:
                    continue

                qty = lots * lot_sz
                e_cf = 0.0
                e_cost = 0.0
                last_px = {}
                for k, ot, side, c_px, _ in legs_info:
                    f_px = stk_slippage(c_px, side, slip_mult)
                    e_cf += (f_px * qty) if side == "SELL" else (-f_px * qty)
                    e_cost += fno_leg_cost(f_px, qty, side)
                    last_px[(k, ot)] = c_px

                cash += e_cf - e_cost
                used_margin += m_used
                open_syms.add(sym)
                positions.append({
                    "sym": sym, "exp": exp, "entry_date": dt,
                    "legs": [(k, ot, side) for k, ot, side, _, _ in legs_info],
                    "qty": qty, "lots": lots, "entry_net": raw_net,
                    "entry_cf": e_cf, "entry_cost": e_cost, "margin_used": m_used,
                    "last_px": last_px,
                })

        # 3. Daily MTM
        mtm = cash
        for pos in positions:
            for k, ot, side in pos["legs"]:
                q = db.get(dt, pos["sym"], pos["exp"], k, ot)
                c_px = q[0] if q is not None else pos["last_px"].get((k, ot), 0.10)
                mtm += (-c_px * pos["qty"]) if side == "SELL" else (c_px * pos["qty"])
        eq_curve.append((dt, max(1.0, mtm)))

    if fy_pnl > 0 and eq_curve:
        cash -= fy_pnl * 0.30
        eq_curve[-1] = (eq_curve[-1][0], max(1.0, eq_curve[-1][1] - fy_pnl * 0.30))

    eq = pd.Series([v for _, v in eq_curve], index=[d for d, _ in eq_curve])
    return summarize_stk(name, eq, trades)


def main():
    t0 = time.time()
    df_stk = pd.read_pickle(STK_OPT_PKL)
    db = RealStockOptionDB(df_stk)
    print(f"Loaded {len(df_stk):,} REAL NSE Single-Stock Option rows across {len(db.symbols)} F&O stocks in {time.time()-t0:.1f}s")

    # Load equity OHLCV & build strictly causal Quiet-Accumulation 63d + Momentum + Breadth signals
    c, o, v, equities = load_250()
    h = pd.read_pickle(os.path.join(DATA_DIR, "high_250.pkl")).reindex(index=c.index, columns=c.columns)
    l = pd.read_pickle(os.path.join(DATA_DIR, "low_250.pkl")).reindex(index=c.index, columns=c.columns)

    fno_cols = [f"{s}.NS" for s in db.symbols if f"{s}.NS" in equities]
    print(f"Matched {len(fno_cols)} F&O stocks with 10Y OHLCV history!")

    qa63 = make_quiet_accum(c[fno_cols], h[fno_cols], l[fno_cols], v[fno_cols], lb=63)
    ret20 = c[fno_cols].pct_change(20, fill_method=None)
    ret5 = c[fno_cols].pct_change(5, fill_method=None)
    hi20 = h[fno_cols].rolling(20).max().shift(1)
    lo20 = l[fno_cols].rolling(20).min().shift(1)
    vol_ratio = v[fno_cols] / v[fno_cols].rolling(20).mean().replace(0, np.nan)
    dma50 = c[fno_cols].rolling(50).mean()
    dma200 = c[fno_cols].rolling(200).mean()
    breadth50 = (c[fno_cols] > dma50).mean(axis=1)
    nifty = c["^NSEI"]
    nifty_e50 = nifty.ewm(span=50, adjust=False).mean()

    dates = sorted(set(df_stk["date"].unique()).intersection(set(c.index)))
    dates = [pd.Timestamp(d) for d in dates]
    print(f"Backtest trading days: {len(dates)} ({dates[0].date()} -> {dates[-1].date()})")

    # Helper to get top ranked F&O symbols on day `dt` (strictly causal: uses data up to `dt` close)
    def top_qa_syms(dt, n=12, require_bull=True):
        if require_bull and (dt not in nifty.index or nifty.loc[dt] < nifty_e50.loc[dt] or breadth50.loc[dt] < 0.40):
            return []
        sc = qa63.loc[dt].dropna()
        ok = (c[fno_cols].loc[dt] > dma50.loc[dt]) & (c[fno_cols].loc[dt] > dma200.loc[dt])
        sc = sc[ok.reindex(sc.index).fillna(False)]
        return [col.replace(".NS", "") for col in sc.sort_values(ascending=False).head(n).index]

    def top_breakout_syms(dt, n=10):
        if dt not in nifty.index or breadth50.loc[dt] < 0.35:
            return []
        cond = (c[fno_cols].loc[dt] > hi20.loc[dt]) & (vol_ratio.loc[dt] > 1.5) & (c[fno_cols].loc[dt] > dma50.loc[dt])
        sc = qa63.loc[dt][cond.fillna(False)].dropna()
        return [col.replace(".NS", "") for col in sc.sort_values(ascending=False).head(n).index]

    def worst_breakdown_syms(dt, n=10):
        if dt not in nifty.index or breadth50.loc[dt] > 0.55:
            return []
        cond = (c[fno_cols].loc[dt] < dma50.loc[dt]) & (c[fno_cols].loc[dt] < lo20.loc[dt])
        sc = ret20.loc[dt][cond.fillna(False)].dropna()
        return [col.replace(".NS", "") for col in sc.sort_values(ascending=True).head(n).index]

    # --- 11 SINGLE-STOCK OPTIONS STRATEGIES ---
    def pick_atm_calls(dt, i, open_syms):
        out = []
        for sym in top_qa_syms(dt, 15, require_bull=True):
            if sym in open_syms: continue
            ct = db.find_contract(dt, sym, "CE", 1.00, min_dte=14, max_dte=38)
            if ct is not None:
                out.append({"sym": sym, "exp": ct[0], "legs": [(ct[1], "CE", "BUY", ct[2], ct[7])]})
        return out

    def pick_itm_calls(dt, i, open_syms):
        out = []
        for sym in top_qa_syms(dt, 15, require_bull=True):
            if sym in open_syms: continue
            ct = db.find_contract(dt, sym, "CE", 0.96, min_dte=14, max_dte=38)
            if ct is not None:
                out.append({"sym": sym, "exp": ct[0], "legs": [(ct[1], "CE", "BUY", ct[2], ct[7])]})
        return out

    def pick_bull_call_spread(dt, i, open_syms):
        out = []
        for sym in top_qa_syms(dt, 15, require_bull=True):
            if sym in open_syms: continue
            c_buy = db.find_contract(dt, sym, "CE", 1.00, min_dte=14, max_dte=38)
            if c_buy is None: continue
            c_sell = db.find_contract(dt, sym, "CE", 1.06, min_dte=14, max_dte=38)
            if c_sell is None or c_sell[0] != c_buy[0] or c_sell[1] <= c_buy[1]: continue
            out.append({"sym": sym, "exp": c_buy[0], "legs": [
                (c_buy[1], "CE", "BUY", c_buy[2], c_buy[7]),
                (c_sell[1], "CE", "SELL", c_sell[2], c_sell[7]),
            ]})
        return out

    def pick_bull_put_credit(dt, i, open_syms):
        out = []
        for sym in top_qa_syms(dt, 15, require_bull=True):
            if sym in open_syms: continue
            p_sell = db.find_contract(dt, sym, "PE", 0.96, min_dte=14, max_dte=38)
            if p_sell is None: continue
            p_buy = db.find_contract(dt, sym, "PE", 0.90, min_dte=14, max_dte=38)
            if p_buy is None or p_buy[0] != p_sell[0] or p_buy[1] >= p_sell[1]: continue
            w_val = (p_sell[1] - p_buy[1]) * p_sell[7]
            out.append({"sym": sym, "exp": p_sell[0], "margin_per_lot": max(55_000.0, w_val), "legs": [
                (p_sell[1], "PE", "SELL", p_sell[2], p_sell[7]),
                (p_buy[1], "PE", "BUY", p_buy[2], p_buy[7]),
            ]})
        return out

    def pick_breakout_calls(dt, i, open_syms):
        out = []
        for sym in top_breakout_syms(dt, 12):
            if sym in open_syms: continue
            ct = db.find_contract(dt, sym, "CE", 1.00, min_dte=14, max_dte=38)
            if ct is not None:
                out.append({"sym": sym, "exp": ct[0], "legs": [(ct[1], "CE", "BUY", ct[2], ct[7])]})
        return out

    def pick_breakout_call_spread(dt, i, open_syms):
        out = []
        for sym in top_breakout_syms(dt, 12):
            if sym in open_syms: continue
            c_buy = db.find_contract(dt, sym, "CE", 1.00, min_dte=14, max_dte=38)
            if c_buy is None: continue
            c_sell = db.find_contract(dt, sym, "CE", 1.06, min_dte=14, max_dte=38)
            if c_sell is None or c_sell[0] != c_buy[0] or c_sell[1] <= c_buy[1]: continue
            out.append({"sym": sym, "exp": c_buy[0], "legs": [
                (c_buy[1], "CE", "BUY", c_buy[2], c_buy[7]),
                (c_sell[1], "CE", "SELL", c_sell[2], c_sell[7]),
            ]})
        return out

    def pick_oi_surge_calls(dt, i, open_syms):
        """Pure Stock Option-Chain signal: QA63 top stocks with fresh Put OI > Call OI buildup (pcr>0.8 & net_chg>0)!"""
        out = []
        for sym in top_qa_syms(dt, 25, require_bull=True):
            if sym in open_syms: continue
            pcr, net_chg = db.chain_oi_signal(dt, sym)
            if pd.isna(pcr) or not (pcr > 0.75 and net_chg > 0.01):
                continue
            ct = db.find_contract(dt, sym, "CE", 1.00, min_dte=14, max_dte=38)
            if ct is not None:
                out.append({"sym": sym, "exp": ct[0], "legs": [(ct[1], "CE", "BUY", ct[2], ct[7])]})
        return out

    def pick_breakdown_puts(dt, i, open_syms):
        out = []
        for sym in worst_breakdown_syms(dt, 12):
            if sym in open_syms: continue
            ct = db.find_contract(dt, sym, "PE", 1.00, min_dte=14, max_dte=38)
            if ct is not None:
                out.append({"sym": sym, "exp": ct[0], "legs": [(ct[1], "PE", "BUY", ct[2], ct[7])]})
        return out

    def pick_long_short_calls_puts(dt, i, open_syms):
        if dt in breadth50.index and breadth50.loc[dt] >= 0.45:
            return pick_bull_call_spread(dt, i, open_syms)
        else:
            return pick_breakdown_puts(dt, i, open_syms)

    # Pure Stock-Option-Chain Bull Put on Top QA63 with High PCR (>0.75)
    def pick_oi_bull_put(dt, i, open_syms):
        out = []
        for sym in top_qa_syms(dt, 25, require_bull=True):
            if sym in open_syms: continue
            pcr, net_chg = db.chain_oi_signal(dt, sym)
            if pd.isna(pcr) or pcr < 0.70: continue
            p_sell = db.find_contract(dt, sym, "PE", 0.96, min_dte=14, max_dte=38)
            if p_sell is None: continue
            p_buy = db.find_contract(dt, sym, "PE", 0.90, min_dte=14, max_dte=38)
            if p_buy is None or p_buy[0] != p_sell[0] or p_buy[1] >= p_sell[1]: continue
            w_val = (p_sell[1] - p_buy[1]) * p_sell[7]
            out.append({"sym": sym, "exp": p_sell[0], "margin_per_lot": max(55_000.0, w_val), "legs": [
                (p_sell[1], "PE", "SELL", p_sell[2], p_sell[7]),
                (p_buy[1], "PE", "BUY", p_buy[2], p_buy[7]),
            ]})
        return out

    tests = [
        ("SO1_QA63_ATM_Calls_3Slot",     pick_atm_calls,            3, 0.20, 0.80, 0.35, 18, False),
        ("SO2_QA63_ITM_Calls_2Slot",     pick_itm_calls,            2, 0.30, 0.65, 0.30, 20, False),
        ("SO3_QA63_BullCallSpd_3Slot",   pick_bull_call_spread,     3, 0.22, 0.85, 0.40, 20, False),
        ("SO4_QA63_BullPutCredit_3Slot", pick_bull_put_credit,      3, 0.28, 0.55, 1.20, 22, True),
        ("SO5_VolBreakout_ATM_Calls",    pick_breakout_calls,       3, 0.20, 0.80, 0.35, 15, False),
        ("SO6_VolBreakout_CallSpread",   pick_breakout_call_spread, 3, 0.22, 0.85, 0.40, 18, False),
        ("SO7_StockOI_Surge_ATM_Calls",  pick_oi_surge_calls,       3, 0.20, 0.80, 0.35, 18, False),
        ("SO8_Bear_Breakdown_Puts",      pick_breakdown_puts,       3, 0.18, 0.80, 0.35, 15, False),
        ("SO9_AllWeather_LongShort_Opt", pick_long_short_calls_puts,3, 0.22, 0.85, 0.40, 18, False),
        ("SO10_QA63_OI_BullPutCredit",   pick_oi_bull_put,          3, 0.28, 0.55, 1.20, 22, True),
        ("SO11_QA63_Aggressive_Calls",   pick_atm_calls,            2, 0.35, 1.00, 0.35, 20, False),
        ("SO12_QA63_Aggr_CallSpread",    pick_bull_call_spread,     2, 0.35, 1.00, 0.40, 20, False),
    ]

    hdr = f"{'Single-Stock Option Strategy (REAL)':<35} | {'Mo%':>6} | {'Full%':>8} | {'IS%':>8} | {'OOS%':>8} | {'Shrp':>5} | {'MaxDD':>7} | {'Trds':>4} | {'Win':>4} | {'+Mo':>4} | {'2xSlip%':>8}"
    sep = "-" * len(hdr)
    print("\n" + "=" * len(hdr))
    print("NSE SINGLE-STOCK F&O OPTIONS LAB (2024-2026 | REAL BHAVCOPY PRICES, REAL LOTS, 1.5%+Rs0.5 SLIP, 30% TAX)")
    print("  IS = Jan 2024 - Jun 2025 (incl. 2024-25 Bear Market)  |  Blind OOS = Jul 2025 - Dec 2026")
    print("=" * len(hdr))
    print(hdr); print(sep)

    for nm, fn, ms, alloc, tp, sl, mh, is_cr in tests:
        r = run_stock_options_sim(db, dates, fn, nm, ms, alloc, tp, sl, mh, is_cr, slip_mult=1.0)
        r2 = run_stock_options_sim(db, dates, fn, nm, ms, alloc, tp, sl, mh, is_cr, slip_mult=2.0)
        star = " ★" if (r["is"] > 15 and r["oos"] > 15 and r2["full"] > 10) else ""
        print(
            f"{nm:<35} | {r['mo']:>+5.2f}% | {r['full']:>+7.2f}% | {r['is']:>+7.2f}% | {r['oos']:>+7.2f}% | "
            f"{r['sharpe']:>5.2f} | {r['dd']:>+6.1f}% | {r['trades']:>4} | {r['win']:>3.0f}% | "
            f"{r['pos_mo']:>3.0f}% | {r2['full']:>+7.2f}%{star}"
        )

    print(f"\nCompleted Single-Stock F&O Options Lab in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
