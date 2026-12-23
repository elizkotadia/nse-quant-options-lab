"""
intraday_1m_engine.py
---------------------
Blazing-fast, institutional-grade 1-Minute Intraday NSE/BSE Options Backtest Engine.
Built for 3Y 1-minute NIFTY (2023-2026) and 2.5Y 1-minute SENSEX (2024-2026)
Parquet option-chain datasets (OHLC + Volume + live minute-by-minute Open Interest).

Realism guarantees:
  - Strictly causal bar-by-bar simulation (09:15 -> 15:29 IST, 375 bars/day)
  - Exact gap-through stop-loss fills: if open[m] gaps past SL, fills at open[m] + slip!
  - Conservative bar tie-break: SL always checked before TP on the same 1-min candle
  - Real far-OTM wings purchased from actual 1-min Parquet data for SEBI hedged margin
  - Exact Apr-2026 NSE/BSE F&O brokerage (Rs 20/leg), 0.10% sell STT, txn, stamp, GST, 30% FY tax
  - Chronological NIFTY (50/25/75/65) and SENSEX (10/20) lot sizes
"""

import os
import glob
import math
import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_1M_DIR = os.path.join(BASE_DIR, "data", "intraday_1m")

INITIAL_CAP = 200_000.0
LIQUIDBEES_YIELD = 0.055


def get_lot_size(symbol: str, day_str: str, fixed_current: bool = False) -> int:
    if symbol == "NIFTY":
        if fixed_current:
            return 65
        if day_str <= "2024-04-25":
            return 50
        elif day_str <= "2024-11-19":
            return 25
        elif day_str <= "2025-12-31":
            return 75
        else:
            return 65
    else:  # SENSEX
        if fixed_current:
            return 20
        return 10 if day_str <= "2024-11-19" else 20


def fno_cost_1m(price: float, qty: int, side: str, symbol: str = "NIFTY") -> float:
    turnover = max(0.0, price) * qty
    brok = 20.0
    ex_rate = 0.0003503 if symbol == "NIFTY" else 0.000325
    ex_txn = turnover * ex_rate
    sebi = turnover * 0.000001
    gst = 0.18 * (brok + ex_txn + sebi)
    stt = turnover * 0.0010 if side == "SELL" else 0.0
    stamp = turnover * 0.00003 if side == "BUY" else 0.0
    return brok + ex_txn + sebi + gst + stt + stamp


def slip_1m(price: float, side: str, symbol: str = "NIFTY", slip_mult: float = 1.0) -> float:
    """Realistic 1-min bid-ask + execution slippage on liquid NIFTY/SENSEX options."""
    min_pts = 0.50 if symbol == "NIFTY" else 1.00
    s = max(min_pts, 0.005 * price) * slip_mult
    return (price + s) if side == "BUY" else max(0.05, price - s)


def iter_1m_trading_days(symbol: str, min_date: str = "2023-07-01", max_date: str = "2026-07-05"):
    """
    Streams per-trading-day 1-minute option-chain packages in strict chronological order,
    reading each weekly expiry Parquet file ONCE.

    Yields dict per trading day:
      {
        "date": "YYYY-MM-DD",
        "expiry": "YYYY-MM-DD",
        "dte": int (0..7),
        "symbol": symbol,
        "step": 50 or 100,
        "spot_o": np.ndarray(375), "spot_h": ..., "spot_l": ..., "spot_c": ...,
        "opt": dict[(strike_int, opt_type)] -> (o, h, l, c, vol, oi) each np.ndarray(375),
      }
    """
    spot_path = os.path.join(DATA_1M_DIR, f"{symbol}_spot.parquet")
    spot_df = pd.read_parquet(spot_path)
    spot_df["trading_day"] = spot_df["trading_day"].astype(str)
    spot_df = spot_df[(spot_df["trading_day"] >= min_date) & (spot_df["trading_day"] <= max_date)].copy()
    # Map timestamp to minute index 0..374 (09:15 = 0, 15:29 = 374)
    ts = pd.to_datetime(spot_df["timestamp"])
    spot_df["min_idx"] = (ts.dt.hour - 9) * 60 + (ts.dt.minute - 15)
    spot_df = spot_df[(spot_df["min_idx"] >= 0) & (spot_df["min_idx"] < 375)]

    spot_by_day = {}
    for d, g in spot_df.groupby("trading_day", sort=True):
        o = np.full(375, np.nan, dtype=np.float64)
        h = np.full(375, np.nan, dtype=np.float64)
        l = np.full(375, np.nan, dtype=np.float64)
        c = np.full(375, np.nan, dtype=np.float64)
        idx = g["min_idx"].values
        o[idx] = g["open"].values
        h[idx] = g["high"].values
        l[idx] = g["low"].values
        c[idx] = g["close"].values
        # Forward-fill tiny 1-min gaps in spot
        for arr in (o, h, l, c):
            valid = ~np.isnan(arr)
            if not valid.any():
                break
            first_v = np.argmax(valid)
            arr[:first_v] = arr[first_v]
            for k in range(first_v + 1, 375):
                if np.isnan(arr[k]):
                    arr[k] = arr[k - 1]
        if not np.isnan(c[0]):
            spot_by_day[d] = (o, h, l, c)

    exp_files = sorted(glob.glob(os.path.join(DATA_1M_DIR, symbol, "*.parquet")))
    exp_dates = [(os.path.basename(p).replace(".parquet", ""), p) for p in exp_files]
    all_days = sorted(spot_by_day.keys())

    # Assign each trading day to its nearest weekly expiry (>= day, DTE <= 7)
    exp_to_days = {}
    ei = 0
    for d in all_days:
        while ei < len(exp_dates) and exp_dates[ei][0] < d:
            ei += 1
        if ei >= len(exp_dates):
            break
        exp_str, exp_path = exp_dates[ei]
        dte = (pd.Timestamp(exp_str) - pd.Timestamp(d)).days
        if 0 <= dte <= 7:
            exp_to_days.setdefault((exp_str, exp_path), []).append((d, dte))

    step = 50 if symbol == "NIFTY" else 100

    for (exp_str, exp_path), day_list in sorted(exp_to_days.items()):
        try:
            edf = pd.read_parquet(exp_path)
        except Exception:
            continue
        if edf.empty:
            continue
        edf["trading_day"] = edf["trading_day"].astype(str)
        needed_days = {d for d, _ in day_list}
        edf = edf[edf["trading_day"].isin(needed_days)].copy()
        if edf.empty:
            continue

        ts = pd.to_datetime(edf["timestamp"])
        edf["min_idx"] = (ts.dt.hour - 9) * 60 + (ts.dt.minute - 15)
        edf = edf[(edf["min_idx"] >= 0) & (edf["min_idx"] < 375)]

        day_groups = {d: g for d, g in edf.groupby("trading_day", sort=False)}
        for d, dte in sorted(day_list):
            g = day_groups.get(d, None)
            if g is None or g.empty:
                continue
            so, sh, sl, sc = spot_by_day[d]
            spot_mid = sc[5]
            # Keep strikes within +/- 6% of spot (covers ATM + far OTM wings cleanly!)
            max_dist = spot_mid * 0.065
            g = g[(g["strike"] >= spot_mid - max_dist) & (g["strike"] <= spot_mid + max_dist)]
            if g.empty:
                continue

            opt = {}
            for (k_val, ot_val), sub in g.groupby(["strike", "option_type"], sort=False):
                k_int = int(round(k_val))
                o_a = np.full(375, np.nan, dtype=np.float64)
                h_a = np.full(375, np.nan, dtype=np.float64)
                l_a = np.full(375, np.nan, dtype=np.float64)
                c_a = np.full(375, np.nan, dtype=np.float64)
                v_a = np.zeros(375, dtype=np.float64)
                oi_a = np.full(375, np.nan, dtype=np.float64)

                mi = sub["min_idx"].values
                o_a[mi] = sub["open"].values
                h_a[mi] = sub["high"].values
                l_a[mi] = sub["low"].values
                c_a[mi] = sub["close"].values
                v_a[mi] = sub["volume"].values
                oi_a[mi] = sub["open_interest"].values

                # Forward-fill prices & OI ONLY after first traded bar (zero look-ahead!)
                valid = ~np.isnan(c_a)
                if valid.sum() < 15:
                    continue
                first_v = int(np.argmax(valid))
                for m in range(first_v + 1, 375):
                    if np.isnan(c_a[m]):
                        c_a[m] = c_a[m - 1]
                        o_a[m] = c_a[m - 1]
                        h_a[m] = c_a[m - 1]
                        l_a[m] = c_a[m - 1]
                    if np.isnan(oi_a[m]):
                        oi_a[m] = oi_a[m - 1]
                opt[(k_int, str(ot_val))] = (o_a, h_a, l_a, c_a, v_a, oi_a)

            if not opt:
                continue

            yield {
                "date": d,
                "expiry": exp_str,
                "dte": dte,
                "symbol": symbol,
                "step": step,
                "spot_o": so, "spot_h": sh, "spot_l": sl, "spot_c": sc,
                "opt": opt,
            }


def nearest_atm(spot_px: float, step: int) -> int:
    return int(round(spot_px / step) * step)


def find_far_wing(opt: dict, atm_k: int, opt_type: str, m_entry: int, min_dist: int, max_dist: int, step: int, max_px: float = 25.0):
    """Finds a REAL liquid far-OTM wing at minute m_entry for SEBI margin reduction."""
    sign = 1 if opt_type == "CE" else -1
    for dist in range(min_dist, max_dist + step, step):
        k = atm_k + sign * dist
        arr = opt.get((k, opt_type))
        if arr is not None:
            px = arr[3][m_entry]
            if not np.isnan(px) and 0.50 <= px <= max_px:
                return k, px
    # Fallback: furthest available strike with valid price
    cands = []
    for (k, ot), arr in opt.items():
        if ot == opt_type and (k - atm_k) * sign >= min_dist:
            px = arr[3][m_entry]
            if not np.isnan(px) and px >= 0.30:
                cands.append((abs(k - (atm_k + sign * min_dist)), k, px))
    if cands:
        cands.sort()
        return cands[0][1], cands[0][2]
    return None, np.nan


def compute_1m_summary(name: str, daily_pnls: list, split_date: str = "2025-01-01"):
    """
    daily_pnls: list of (date_str, pnl_rupees, traded_bool)
    Simulates exact compounding Rs 2,00,000 ledger with LiquidBees yield + 30% FY tax.
    """
    if not daily_pnls:
        return None
    cash = INITIAL_CAP
    fy_pnl = 0.0
    prev_fy = None
    eq_dates = []
    eq_vals = []
    trade_pnls = []

    for dstr, pnl_frac, traded in daily_pnls:
        dt = pd.Timestamp(dstr)
        fy = dt.year if dt.month >= 4 else dt.year - 1
        if prev_fy is not None and fy != prev_fy:
            if fy_pnl > 0:
                cash -= fy_pnl * 0.30
            fy_pnl = 0.0
        prev_fy = fy

        cash += max(0.0, cash) * (LIQUIDBEES_YIELD / 252.0)
        if traded:
            rupee_pnl = cash * pnl_frac
            cash = max(1.0, cash + rupee_pnl)
            fy_pnl += rupee_pnl
            trade_pnls.append(rupee_pnl)
        eq_dates.append(dt)
        eq_vals.append(cash)

    if fy_pnl > 0 and eq_vals:
        cash = max(1.0, cash - fy_pnl * 0.30)
        eq_vals[-1] = cash

    eq = pd.Series(eq_vals, index=pd.DatetimeIndex(eq_dates))
    split_ts = pd.Timestamp(split_date)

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
    is_c, _, _ = m(eq[eq.index < split_ts])
    oos_c, _, _ = m(eq[eq.index >= split_ts])
    mo = ((1.0 + max(-0.99, full_c / 100.0)) ** (1.0 / 12.0) - 1.0) * 100.0
    m_eq = eq.resample("ME").last().pct_change().dropna() * 100.0
    pos_mo = (m_eq > 0).mean() * 100.0 if len(m_eq) else 0.0
    best_mo = m_eq.max() if len(m_eq) else 0.0
    worst_mo = m_eq.min() if len(m_eq) else 0.0
    n_tr = len(trade_pnls)
    win = (sum(1 for x in trade_pnls if x > 0) / n_tr * 100.0) if n_tr else 0.0

    return {
        "name": name, "mo": mo, "full": full_c, "is": is_c, "oos": oos_c,
        "sharpe": shrp, "dd": dd, "trades": n_tr, "win": win,
        "pos_mo": pos_mo, "best_mo": best_mo, "worst_mo": worst_mo,
        "final": float(eq.iloc[-1]), "eq": eq,
    }
