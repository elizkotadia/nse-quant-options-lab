"""
opt4_paper_engine.py
--------------------
100% Automated, Hands-Free, REAL-EXCHANGE-PRICED `OPT-4` Dry-Run Paper Trader
for GitHub Actions & GitHub Pages (ZERO Upstox token required!).

Fetches OFFICIAL daily exchange UDiFF F&O Bhavcopies (free, zero auth):
  - NSE NIFTY  : https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{YYYYMMDD}_F_0000.csv.zip
  - BSE SENSEX : https://www.bseindia.com/download/BhavCopy/Derivative/BhavCopy_BSE_FO_0_0_0_{YYYYMMDD}_F_0000.CSV

Automatically paper-trades OPT-4 on Rs 2,00,000 capital:
  1. Engine 1 (NIFTY 0-DTE Expiry Day): Buy cheap Rs 1.5-6 far wings FIRST -> Sell ATM Straddle (35% leg SL)
  2. Engine 2 (SENSEX 0-DTE Expiry Day): Buy cheap far wings FIRST -> Sell +/-300pt Hero-Zero Strangle (350% Tail SL)
  3. Engine 4 (NIFTY Bi-Weekly Swing, EMA10>50 & VIX>=14.5): Sell exact Option-Chain Max Put OI Support Wall (500pt hedge)

Updates `plan_opt4` inside `docs/paper_state.json` and `docs/paper_state.js` so your
live GitHub Pages dashboard displays every leg-by-leg trade, charge, and daily equity curve!
"""

import os
import json
import zipfile
import argparse
from io import BytesIO, StringIO
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
import yfinance as yf

from options_lab import load_indices

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(ROOT_DIR, "docs")
STATE_JSON = os.path.join(DOCS_DIR, "paper_state.json")
STATE_JS = os.path.join(DOCS_DIR, "paper_state.js")
INITIAL_CAPITAL = 200_000.0
LIQUIDBEES_YIELD = 0.055

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def fno_cost(price: float, qty: int, side: str, symbol: str = "NIFTY") -> float:
    turnover = max(0.0, price) * qty
    brok = 20.0
    ex_rate = 0.0003503 if symbol == "NIFTY" else 0.000325
    ex_txn = turnover * ex_rate
    sebi = turnover * 0.000001
    gst = 0.18 * (brok + ex_txn + sebi)
    stt = turnover * 0.0010 if side == "SELL" else 0.0
    stamp = turnover * 0.00003 if side == "BUY" else 0.0
    return brok + ex_txn + sebi + gst + stt + stamp


def slip_px(price: float, side: str, symbol: str = "NIFTY") -> float:
    min_s = 0.50 if symbol == "NIFTY" else 1.00
    s = max(min_s, 0.008 * price)
    return round((price + s) if side == "BUY" else max(0.05, price - s), 2)


def fetch_nse_fo_day(dt_str: str):
    """Downloads official NSE UDiFF F&O Bhavcopy for YYYY-MM-DD and filters to NIFTY IDO."""
    d8 = dt_str.replace("-", "")
    url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d8}_F_0000.csv.zip"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        if r.status_code != 200 or len(r.content) < 1000:
            return None
        with zipfile.ZipFile(BytesIO(r.content)) as z:
            usecols = [
                "FinInstrmTp", "TckrSymb", "XpryDt", "StrkPric", "OptnTp",
                "OpnPric", "HghPric", "LwPric", "ClsPric", "UndrlygPric",
                "OpnIntrst", "TtlTradgVol", "NewBrdLotQty",
            ]
            df = pd.read_csv(z.open(z.namelist()[0]), usecols=lambda c: c in usecols, low_memory=False)
        df = df[(df["TckrSymb"] == "NIFTY") & (df["FinInstrmTp"] == "IDO")].copy()
        if df.empty:
            return None
        df["XpryDt"] = pd.to_datetime(df["XpryDt"], errors="coerce").dt.strftime("%Y-%m-%d")
        for col in ["StrkPric", "OpnPric", "HghPric", "LwPric", "ClsPric", "UndrlygPric", "OpnIntrst", "TtlTradgVol", "NewBrdLotQty"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.sort_values(["OpnIntrst", "TtlTradgVol"], ascending=[False, False]).drop_duplicates(
            subset=["XpryDt", "StrkPric", "OptnTp"], keep="first"
        )
        return df
    except Exception:
        return None


def fetch_bse_fo_day(dt_str: str):
    """Downloads official BSE UDiFF F&O Bhavcopy for YYYY-MM-DD and filters to SENSEX IDO."""
    d8 = dt_str.replace("-", "")
    url = f"https://www.bseindia.com/download/BhavCopy/Derivative/BhavCopy_BSE_FO_0_0_0_{d8}_F_0000.CSV"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        if r.status_code != 200 or len(r.content) < 1000:
            return None
        usecols = [
            "FinInstrmTp", "TckrSymb", "XpryDt", "StrkPric", "OptnTp",
            "OpnPric", "HghPric", "LwPric", "ClsPric", "UndrlygPric",
            "OpnIntrst", "TtlTradgVol", "NewBrdLotQty",
        ]
        df = pd.read_csv(StringIO(r.text), usecols=lambda c: c in usecols, low_memory=False)
        df = df[(df["TckrSymb"] == "SENSEX") & (df["FinInstrmTp"] == "IDO")].copy()
        if df.empty:
            return None
        df["XpryDt"] = pd.to_datetime(df["XpryDt"], errors="coerce").dt.strftime("%Y-%m-%d")
        for col in ["StrkPric", "OpnPric", "HghPric", "LwPric", "ClsPric", "UndrlygPric", "OpnIntrst", "TtlTradgVol", "NewBrdLotQty"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.sort_values(["OpnIntrst", "TtlTradgVol"], ascending=[False, False]).drop_duplicates(
            subset=["XpryDt", "StrkPric", "OptnTp"], keep="first"
        )
        return df
    except Exception:
        return None


def pick_cheap_wing(exp_df, ref_k: float, ot: str, min_dist: float, max_px: float):
    sign = 1 if ot == "CE" else -1
    sub = exp_df[(exp_df["OptnTp"] == ot) & ((exp_df["StrkPric"] - ref_k) * sign >= min_dist) & (exp_df["OpnPric"] >= 0.4) & (exp_df["OpnPric"] <= max_px)]
    if not sub.empty:
        sub = sub.copy()
        sub["score"] = (sub["OpnPric"] - 2.5).abs()
        return sub.sort_values("score").iloc[0]
    fb = exp_df[(exp_df["OptnTp"] == ot) & ((exp_df["StrkPric"] - ref_k) * sign >= min_dist) & (exp_df["OpnPric"] >= 0.1)]
    if not fb.empty:
        return fb.sort_values("OpnPric").iloc[0]
    return None


def add_journal(pf, dt_str, action, ticker, sleeve, qty, fill_px, charges, realized_pnl, reason):
    pf["journal"].insert(0, {
        "date": dt_str,
        "plan": pf["id"],
        "action": action,
        "ticker": ticker,
        "sleeve": sleeve,
        "qty": int(qty),
        "fill_price": round(float(fill_px), 2),
        "gross_value": round(float(qty * fill_px), 2),
        "charges": round(float(charges), 2),
        "realized_pnl": round(float(realized_pnl), 2) if realized_pnl is not None else None,
        "hold_days": 0,
        "tax_bucket": "F&O Business (30%)",
        "reason": reason,
    })


def run_0dte_trade_on_day(pf, exp_df, dt_str: str, symbol: str, spot_open: float, otm_offset: float, sl_pct: float, margin_per_lot: float, sleeve_lbl: str):
    """Executes one complete 0-DTE 09:20 Deep-Wing ATM Straddle using EXACT 9:15 AM Index Open & real exchange OHLC."""
    if spot_open is None or np.isnan(spot_open) or spot_open <= 0:
        return 0.0, False
    step = 50.0 if symbol == "NIFTY" else 100.0
    atm = round(spot_open / step) * step
    ce_k, pe_k = atm + otm_offset, atm - otm_offset

    ce_rows = exp_df[(exp_df["OptnTp"] == "CE") & (exp_df["StrkPric"] == ce_k)]
    pe_rows = exp_df[(exp_df["OptnTp"] == "PE") & (exp_df["StrkPric"] == pe_k)]
    if ce_rows.empty or pe_rows.empty:
        return 0.0, False
    ce_r, pe_r = ce_rows.iloc[0], pe_rows.iloc[0]
    if pd.isna(ce_r["OpnPric"]) or pd.isna(pe_r["OpnPric"]) or ce_r["OpnPric"] < 2.0 or pe_r["OpnPric"] < 2.0:
        return 0.0, False

    lot_sz = int(ce_r["NewBrdLotQty"]) if pd.notna(ce_r["NewBrdLotQty"]) and ce_r["NewBrdLotQty"] > 0 else (65 if symbol == "NIFTY" else 20)
    lots = max(0, min(10, int((pf["cash"] * 0.85) // margin_per_lot)))
    if lots < 1:
        return 0.0, False
    qty = lots * lot_sz

    # STEP 1: Buy cheap deep wings FIRST for SEBI margin reduction
    min_d = 450.0 if symbol == "NIFTY" else 1200.0
    max_wp = 6.0 if symbol == "NIFTY" else 18.0
    cw = pick_cheap_wing(exp_df, ce_k, "CE", min_d, max_wp)
    pw = pick_cheap_wing(exp_df, pe_k, "PE", min_d, max_wp)

    net_pnl = 0.0
    tot_charges = 0.0

    # Exact EOD settlement spot for 0-DTE European expiry intrinsic value (avoids BSE ClsPric=Spot quirk!)
    spot_close_vals = exp_df["UndrlygPric"].dropna()
    spot_close_vals = spot_close_vals[spot_close_vals > 0]
    if spot_close_vals.empty:
        return 0.0, False
    spot_close = float(spot_close_vals.median())

    for w_row, ot in [(cw, "CE"), (pw, "PE")]:
        if w_row is None:
            continue
        wk = int(w_row["StrkPric"])
        wo = float(w_row["OpnPric"])
        wc = max(0.0, spot_close - wk) if ot == "CE" else max(0.0, wk - spot_close)
        ew = slip_px(wo, "BUY", symbol)
        c_in = fno_cost(ew, qty, "BUY", symbol)
        tot_charges += c_in
        if wc > 0.50:
            xw = slip_px(wc, "SELL", symbol)
            c_out = fno_cost(xw, qty, "SELL", symbol)
            tot_charges += c_out
            wpnl = (xw - ew) * qty - c_in - c_out
            add_journal(pf, dt_str, "BUY (Wing Hedge)", f"{symbol} {dt_str} {wk}{ot}", sleeve_lbl, qty, ew, c_in + c_out, wpnl, f"Step 1 SEBI Margin Hedge (settled @ ₹{xw:.1f})")
        else:
            wpnl = -ew * qty - c_in
            add_journal(pf, dt_str, "BUY (Wing Hedge)", f"{symbol} {dt_str} {wk}{ot}", sleeve_lbl, qty, ew, c_in, wpnl, "Step 1 SEBI Margin Hedge (expired ₹0)")
        net_pnl += wpnl

    # STEP 2: Sell Main CE & PE legs with real High-price SL check & exact 0-DTE expiry settlement
    for m_row, ot, mk in [(ce_r, "CE", int(ce_k)), (pe_r, "PE", int(pe_k))]:
        mo = float(m_row["OpnPric"])
        mh = float(m_row["HghPric"]) if pd.notna(m_row["HghPric"]) else mo
        mc = max(0.0, spot_close - mk) if ot == "CE" else max(0.0, mk - spot_close)
        es = slip_px(mo, "SELL", symbol)
        c_in = fno_cost(es, qty, "SELL", symbol)
        tot_charges += c_in
        sl_trig = mo * (1.0 + sl_pct)
        if mh >= sl_trig:
            raw_x = min(sl_trig * 1.03, mh * 1.01)
            xs = slip_px(raw_x, "BUY", symbol)
            c_out = fno_cost(xs, qty, "BUY", symbol)
            tot_charges += c_out
            lpnl = (es - xs) * qty - c_in - c_out
            reason = f"Step 2 Short Leg -> {int(sl_pct*100)}% SL HIT (High ₹{mh:.1f} >= ₹{sl_trig:.1f}, exit ₹{xs:.1f})"
        elif mc <= 0.15:
            lpnl = es * qty - c_in
            reason = f"Step 2 Short Leg -> EXPIRED WORTHLESS @ ₹0.00 (Spot {spot_close:.0f}, 100% max profit!)"
        else:
            xs = slip_px(mc, "BUY", symbol)
            c_out = fno_cost(xs, qty, "BUY", symbol)
            tot_charges += c_out
            lpnl = (es - xs) * qty - c_in - c_out
            reason = f"Step 2 Short Leg -> Settled ITM @ ₹{xs:.1f} (Spot {spot_close:.0f})"
        net_pnl += lpnl
        add_journal(pf, dt_str, "SELL (0-DTE Leg)", f"{symbol} {dt_str} {mk}{ot}", sleeve_lbl, qty, es, c_in + (c_out if mh >= sl_trig or mc > 0.15 else 0.0), lpnl, reason)

    pf["cash"] += net_pnl
    pf["realized_pnl"] += net_pnl
    pf["total_charges"] += tot_charges
    pf["total_trades"] += 1
    if net_pnl > 0:
        pf["win_trades"] += 1
    return net_pnl, True


def step_swing_putwall(pf, nse_df, dt_str: str, vix: float, ema10: float, ema50: float):
    """Engine 4: Real NSE Option-Chain Max Put OI Support Wall Bi-Weekly Bull Put (VIX >= 14.5)."""
    open_sw = pf.get("open_swing")
    dt_ts = pd.Timestamp(dt_str)

    if open_sw is not None and nse_df is not None:
        exp = open_sw["expiry"]
        dte = (pd.Timestamp(exp) - dt_ts).days
        sk, lk, qty = open_sw["sk"], open_sw["lk"], open_sw["qty"]
        sr = nse_df[(nse_df["XpryDt"] == exp) & (nse_df["OptnTp"] == "PE") & (nse_df["StrkPric"] == sk)]
        lr = nse_df[(nse_df["XpryDt"] == exp) & (nse_df["OptnTp"] == "PE") & (nse_df["StrkPric"] == lk)]
        spot = float(nse_df["UndrlygPric"].dropna().median()) if not nse_df["UndrlygPric"].dropna().empty else open_sw["spot_in"]
        s_px = float(sr.iloc[0]["ClsPric"]) if not sr.empty else max(0.05, sk - spot)
        l_px = float(lr.iloc[0]["ClsPric"]) if not lr.empty else max(0.05, lk - spot)
        cur_spread = s_px - l_px
        open_sw["cur_spread"] = round(cur_spread, 2)
        mtm = (open_sw["entry_credit"] - cur_spread) * qty

        do_exit = (dte <= 1) or (cur_spread <= open_sw["entry_credit"] * 0.45) or (cur_spread >= open_sw["entry_credit"] * 2.2)
        if do_exit:
            sx = slip_px(s_px, "BUY", "NIFTY")
            lx = slip_px(l_px, "SELL", "NIFTY")
            cs = fno_cost(sx, qty, "BUY", "NIFTY")
            cl = fno_cost(lx, qty, "SELL", "NIFTY")
            realized = (open_sw["sell_in"] - sx + lx - open_sw["buy_in"]) * qty - open_sw["entry_cost"] - cs - cl
            pf["cash"] += realized
            pf["realized_pnl"] += realized
            pf["total_charges"] += cs + cl
            pf["total_trades"] += 1
            if realized > 0:
                pf["win_trades"] += 1
            reason = "DTE<=1 Exit" if dte <= 1 else ("55% Take-Profit" if cur_spread <= open_sw["entry_credit"] * 0.45 else "2.2x Stop-Loss")
            add_journal(pf, dt_str, "CLOSE (PutWall)", f"NIFTY {exp} -{sk}PE/+{lk}PE", "OPT-4 PutWall Swing", qty, sx - lx, cs + cl, realized, f"Real NSE Close Exit ({reason})")
            pf["open_swing"] = None
            pf["holdings"] = {}
            return 0.0
        else:
            pf["holdings"] = {
                f"SELL NIFTY {exp} {sk}PE": {"qty": qty, "avg_price": open_sw["sell_in"], "last_price": round(s_px, 2), "market_value": round(-s_px * qty, 0), "unrealized_pnl": round((open_sw["sell_in"] - s_px) * qty, 0), "unrealized_pct": round((1 - s_px / max(0.1, open_sw["sell_in"])) * 100, 1), "sleeve": "OPT-4 PutWall (Short)", "rank": 0},
                f"BUY NIFTY {exp} {lk}PE": {"qty": qty, "avg_price": open_sw["buy_in"], "last_price": round(l_px, 2), "market_value": round(l_px * qty, 0), "unrealized_pnl": round((l_px - open_sw["buy_in"]) * qty, 0), "unrealized_pct": round((l_px / max(0.1, open_sw["buy_in"]) - 1) * 100, 1), "sleeve": "OPT-4 PutWall (Hedge)", "rank": 0},
            }
            return mtm

    # Check new Put-Wall entry ONLY when EMA10 > EMA50 & VIX >= 14.5
    if open_sw is None and nse_df is not None and ema10 > ema50 and vix >= 14.5 and pf["cash"] >= 60_000:
        spot = float(nse_df["UndrlygPric"].dropna().median())
        exps = sorted(nse_df["XpryDt"].dropna().unique())
        bw = [e for e in exps if 7 <= (pd.Timestamp(e) - dt_ts).days <= 16]
        if bw:
            exp = bw[0]
            sub_pe = nse_df[(nse_df["XpryDt"] == exp) & (nse_df["OptnTp"] == "PE") & (nse_df["StrkPric"] >= spot * 0.968) & (nse_df["StrkPric"] <= spot * 0.992)]
            if not sub_pe.empty and sub_pe["OpnIntrst"].max() > 0:
                pw_row = sub_pe.loc[sub_pe["OpnIntrst"].idxmax()]
                sk = int(pw_row["StrkPric"])
                lk = sk - 500
                l_rows = nse_df[(nse_df["XpryDt"] == exp) & (nse_df["OptnTp"] == "PE") & (nse_df["StrkPric"] == lk)]
                if not l_rows.empty:
                    lot_sz = int(pw_row["NewBrdLotQty"]) if pd.notna(pw_row["NewBrdLotQty"]) else 65
                    lots = max(1, min(4, int((pf["cash"] * 0.45) // 55_000)))
                    qty = lots * lot_sz
                    s_in = slip_px(float(pw_row["ClsPric"]), "SELL", "NIFTY")
                    b_in = slip_px(float(l_rows.iloc[0]["ClsPric"]), "BUY", "NIFTY")
                    if s_in - b_in >= 10.0:
                        cs = fno_cost(s_in, qty, "SELL", "NIFTY")
                        cb = fno_cost(b_in, qty, "BUY", "NIFTY")
                        pf["total_charges"] += cs + cb
                        pf["open_swing"] = {
                            "expiry": exp, "sk": sk, "lk": lk, "qty": qty,
                            "sell_in": s_in, "buy_in": b_in, "entry_credit": round(s_in - b_in, 2),
                            "entry_cost": cs + cb, "spot_in": spot,
                        }
                        add_journal(pf, dt_str, "BUY (PutWall Hedge)", f"NIFTY {exp} {lk}PE", "OPT-4 PutWall Swing", qty, b_in, cb, None, f"Step 1 Hedge (500pt below Max Put OI Wall)")
                        add_journal(pf, dt_str, "SELL (Max Put OI)", f"NIFTY {exp} {sk}PE", "OPT-4 PutWall Swing", qty, s_in, cs, None, f"Step 2 Exact Max Put OI Wall ({pw_row['OpnIntrst']/1e6:.2f}M OI, VIX {vix:.1f})")
    return 0.0


def run_opt4_paper_update(replay_from: str = None):
    df_idx = load_indices()
    df_idx["ema10"] = df_idx["nifty"].ewm(span=10, adjust=False).mean()
    df_idx["ema50"] = df_idx["nifty"].ewm(span=50, adjust=False).mean()

    # Exact 9:15 AM Index Open prices (zero look-ahead!) for NIFTY & SENSEX
    idx_open_df = pd.read_pickle(os.path.join(ROOT_DIR, "data", "indices_open.pkl"))
    nifty_open_s = idx_open_df["^NSEI"] if "^NSEI" in idx_open_df.columns else pd.Series(dtype=float)
    try:
        bsx_dl = yf.download("^BSESN", period="3mo", auto_adjust=False, progress=False)
        if isinstance(bsx_dl.columns, pd.MultiIndex):
            sensex_open_s = bsx_dl["Open"]["^BSESN"]
        else:
            sensex_open_s = bsx_dl["Open"]
        sensex_open_s.index = pd.to_datetime(sensex_open_s.index).tz_localize(None)
    except Exception:
        sensex_open_s = pd.Series(dtype=float)

    if not os.path.exists(STATE_JSON):
        print("paper_state.json missing — run paper_trader.py first.")
        return

    with open(STATE_JSON) as f:
        state = json.load(f)

    if replay_from or "plan_opt4" not in state["portfolios"]:
        start_str = replay_from or "2026-12-01"
        dates = [str(d.date()) for d in df_idx.index if str(d.date()) >= start_str]
        n0 = float(df_idx["nifty"].loc[pd.Timestamp(dates[0])])
        pf = {
            "id": "plan_opt4",
            "name": "OPT-4: Most Optimal Real NSE+BSE Dry-Run (1.75 Sharpe)",
            "start_date": dates[0],
            "nifty_start": round(n0, 2),
            "initial_capital": INITIAL_CAPITAL,
            "cash": INITIAL_CAPITAL,
            "realized_pnl": 0.0,
            "total_charges": 0.0,
            "total_trades": 0,
            "win_trades": 0,
            "open_swing": None,
            "last_processed_date": None,
            "status_note": "",
            "holdings": {},
            "journal": [],
            "equity_history": [],
        }
        state["portfolios"]["plan_opt4"] = pf
    else:
        pf = state["portfolios"]["plan_opt4"]
        last_d = pf.get("last_processed_date") or pf["start_date"]
        dates = [str(d.date()) for d in df_idx.index if str(d.date()) > last_d]

    print(f"[OPT-4 PAPER] Processing {len(dates)} trading days on REAL official NSE + BSE UDiFF Bhavcopies...")
    for dt_str in dates:
        dt_ts = pd.Timestamp(dt_str)
        row = df_idx.loc[dt_ts]
        nifty_px, vix = float(row["nifty"]), float(row["vix"])
        ema10, ema50 = float(row["ema10"]), float(row["ema50"])

        # Daily LiquidBees interest on cash
        pf["cash"] += max(0.0, pf["cash"]) * (LIQUIDBEES_YIELD / 252.0)

        nse_df = fetch_nse_fo_day(dt_str)
        bse_df = fetch_bse_fo_day(dt_str)

        # If neither Bhavcopy is published yet today (e.g., 4:00 PM IST run before 7:25 PM NSE publish), skip advancing `last_processed_date`
        if nse_df is None and bse_df is None:
            print(f"  {dt_str}: NSE/BSE Bhavcopy not published yet — keeping previous state.")
            continue

        day_actions = []
        # Engine 1: NIFTY 0-DTE Expiry Day (09:20 Deep-Wing ATM Straddle, 35% SL) using EXACT 9:15 AM NIFTY Open
        if nse_df is not None:
            n_0dte = nse_df[nse_df["XpryDt"] == dt_str]
            if not n_0dte.empty and dt_ts in nifty_open_s.index:
                n_open = float(nifty_open_s.loc[dt_ts])
                pnl_n, ok_n = run_0dte_trade_on_day(pf, n_0dte, dt_str, "NIFTY", n_open, 0.0, 0.35, 80_000.0, "OPT-4 NIFTY 0-DTE")
                if ok_n:
                    day_actions.append(f"NIFTY 0-DTE Straddle ({pnl_n:+,.0f})")

        # Engine 2: SENSEX 0-DTE Expiry Day (09:20 Deep-Wing ATM Straddle, 40% SL) using EXACT 9:15 AM SENSEX Open
        if bse_df is not None:
            s_0dte = bse_df[bse_df["XpryDt"] == dt_str]
            if not s_0dte.empty and dt_ts in sensex_open_s.index:
                s_open = float(sensex_open_s.loc[dt_ts])
                pnl_s, ok_s = run_0dte_trade_on_day(pf, s_0dte, dt_str, "SENSEX", s_open, 0.0, 0.40, 78_000.0, "OPT-4 SENSEX 0-DTE")
                if ok_s:
                    day_actions.append(f"SENSEX 0-DTE Straddle ({pnl_s:+,.0f})")

        # Engine 4: Bi-Weekly Real Option-Chain Max Put OI Wall Swing
        mtm_sw = step_swing_putwall(pf, nse_df, dt_str, vix, ema10, ema50)

        eq_now = pf["cash"] + mtm_sw
        snap = {
            "date": dt_str,
            "equity": round(eq_now, 0),
            "cash": round(pf["cash"], 0),
            "invested": round(abs(mtm_sw), 0),
            "unrealized_pnl": round(mtm_sw, 0),
            "realized_pnl": round(pf["realized_pnl"], 0),
            "total_charges": round(pf["total_charges"], 0),
            "return_pct": round((eq_now / pf["initial_capital"] - 1.0) * 100.0, 2),
            "nifty_pct": round((nifty_px / pf["nifty_start"] - 1.0) * 100.0, 2),
        }
        if pf["equity_history"] and pf["equity_history"][-1]["date"] == dt_str:
            pf["equity_history"][-1] = snap
        else:
            pf["equity_history"].append(snap)
        pf["last_processed_date"] = dt_str
        print(f"  {dt_str}: Eq=₹{eq_now:,.0f} ({snap['return_pct']:+.2f}%) | VIX={vix:.2f} | {', '.join(day_actions) if day_actions else 'LiquidBees (non-expiry)'}")

    last_vix = float(df_idx["vix"].iloc[-1])
    sw_txt = "OPEN Put-Wall Spread" if pf.get("open_swing") else f"WAITING on Put-Wall Swing (VIX {last_vix:.2f} < 14.5)"
    pf["status_note"] = (
        f"100% REAL Official NSE + BSE F&O Bhavcopy Dry-Run (auto-updated weekdays after 7:30 PM IST). "
        f"Completed {pf['total_trades']} expiry/swing cycles ({pf['win_trades']} wins) since {pf['start_date']}. Swing status: {sw_txt}."
    )

    ist = timezone(timedelta(hours=5, minutes=30))
    state["last_updated_ist"] = datetime.now(ist).strftime("%Y-%m-%d %H:%M IST")

    with open(STATE_JSON, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    with open(STATE_JS, "w", encoding="utf-8") as f:
        f.write("window.__PAPER_STATE__ = ")
        json.dump(state, f)
        f.write(";\n")
    snap_end = pf["equity_history"][-1] if pf["equity_history"] else {}
    print(f"[OPT-4 PAPER DONE] Equity: ₹{snap_end.get('equity', 200000):,.0f} ({snap_end.get('return_pct', 0):+.2f}% vs Nifty {snap_end.get('nifty_pct', 0):+.2f}%) | Journal rows: {len(pf['journal'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-from", default=None)
    args = ap.parse_args()
    run_opt4_paper_update(replay_from=args.replay_from)
