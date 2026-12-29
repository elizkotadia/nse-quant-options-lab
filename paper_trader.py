"""
Automated ₹2,00,000 Paper-Trading Engine & Trade Journal (NSE Delivery — Apr 2026 Indian Cost Model)
Runs automatically every weekday at 4:00 PM IST via GitHub Actions (update_github_pages.py).
Tracks 3 live paper portfolios side-by-side:
  1. plan_a  : Monthly Top-8 Dual Momentum (NSE 260, Exit Rank 18, Nifty 200-DMA -> GOLDBEES)
  2. plan_b  : Bi-Weekly Top-5 FIP Smooth Momentum + Daily Breadth Crash Shield
  3. plan_s4 : S4 3-Sleeve Strategy (65% Top-10 252d Momentum w/ Rank-20 buffer + 20% GOLDBEES 15-25% band + 15% Cash Reserve)

Transaction Costs (Apr 2026 India CNC Delivery):
  - Buy  : STT 0.10% + Stamp 0.015% + NSE 0.00297% + SEBI 0.0001% + 18% GST on (NSE+SEBI) + 15 bps slippage
  - Sell : STT 0.10% + NSE 0.00297% + SEBI 0.0001% + 18% GST on (NSE+SEBI) + Rs 15.93 DP charge + 15 bps slippage

Persists state to docs/paper_state.json and docs/paper_state.js for live GitHub Pages viewing.
"""
import os
import json
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from alpha_research import load_250
import sector_leader_signal as sls
from options_lab import load_indices, skew_iv, bs_price_delta, nse_opt_leg_cost

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(ROOT_DIR, "docs")
STATE_JSON = os.path.join(DOCS_DIR, "paper_state.json")
STATE_JS = os.path.join(DOCS_DIR, "paper_state.js")
INITIAL_CAPITAL = 200_000.0
SLIPPAGE_BPS = 0.0015  # 15 bps


def calc_buy_charges(gross_val: float) -> float:
    stt = gross_val * 0.0010
    stamp = gross_val * 0.00015
    txn = gross_val * 0.0000297
    sebi = gross_val * 0.000001
    gst = (txn + sebi) * 0.18
    return stt + stamp + txn + sebi + gst


def calc_sell_charges(gross_val: float) -> float:
    if gross_val <= 0:
        return 0.0
    stt = gross_val * 0.0010
    txn = gross_val * 0.0000297
    sebi = gross_val * 0.000001
    gst = (txn + sebi) * 0.18
    dp = 15.93  # Apr 2026 CDSL DP charge per sell symbol per day
    return stt + txn + sebi + gst + dp


def new_portfolio(pid: str, name: str, start_date: str, nifty_start: float):
    return {
        "id": pid,
        "name": name,
        "start_date": start_date,
        "nifty_start": round(nifty_start, 2),
        "initial_capital": INITIAL_CAPITAL,
        "cash": INITIAL_CAPITAL,
        "realized_pnl": 0.0,
        "total_charges": 0.0,
        "total_trades": 0,
        "win_trades": 0,
        "last_rebal_month": None,
        "last_rebal_date": None,
        "days_since_rebal": 999,
        "in_crash_shield": False,
        "holdings": {},        # ticker -> {qty, avg_price, buy_date, sleeve, rank}
        "journal": [],         # list of trade dicts
        "equity_history": [],  # list of daily snapshots
    }


def portfolio_equity(pf: dict, price_map: dict) -> float:
    val = pf["cash"]
    for t, h in pf["holdings"].items():
        p = price_map.get(t, h["avg_price"])
        val += h["qty"] * p
    return val


def exec_buy(pf: dict, ticker: str, target_inr: float, close_px: float, dt_str: str, sleeve: str, rank: int, reason: str):
    if close_px <= 0 or target_inr < 5000:
        return
    fill_px = close_px * (1.0 + SLIPPAGE_BPS)
    max_spend = min(target_inr, pf["cash"] * 0.997)
    qty = int(max_spend // fill_px)
    if qty <= 0:
        return
    gross = qty * fill_px
    charges = calc_buy_charges(gross)
    while qty > 0 and (gross + charges) > pf["cash"]:
        qty -= 1
        gross = qty * fill_px
        charges = calc_buy_charges(gross)
    if qty <= 0:
        return

    pf["cash"] -= (gross + charges)
    pf["total_charges"] += charges
    eff_unit = (gross + charges) / qty

    if ticker in pf["holdings"]:
        old = pf["holdings"][ticker]
        tot_q = old["qty"] + qty
        old["avg_price"] = round((old["qty"] * old["avg_price"] + qty * eff_unit) / tot_q, 2)
        old["qty"] = tot_q
        old["rank"] = rank
    else:
        pf["holdings"][ticker] = {
            "qty": qty,
            "avg_price": round(eff_unit, 2),
            "buy_date": dt_str,
            "sleeve": sleeve,
            "rank": rank,
        }

    pf["journal"].insert(0, {
        "date": dt_str,
        "plan": pf["id"],
        "action": "BUY",
        "ticker": ticker,
        "sleeve": sleeve,
        "qty": qty,
        "fill_price": round(fill_px, 2),
        "gross_value": round(gross, 0),
        "charges": round(charges, 2),
        "realized_pnl": None,
        "hold_days": None,
        "tax_bucket": "—",
        "reason": reason,
    })


def exec_sell(pf: dict, ticker: str, qty_sell: int, close_px: float, dt_str: str, reason: str):
    if ticker not in pf["holdings"] or qty_sell <= 0 or close_px <= 0:
        return
    h = pf["holdings"][ticker]
    qty_sell = min(qty_sell, h["qty"])
    fill_px = close_px * (1.0 - SLIPPAGE_BPS)
    gross = qty_sell * fill_px
    charges = calc_sell_charges(gross)
    net_proceeds = gross - charges

    cost_basis = qty_sell * h["avg_price"]
    realized = net_proceeds - cost_basis
    hold_days = (pd.Timestamp(dt_str) - pd.Timestamp(h["buy_date"])).days
    tax_bucket = "LTCG (12.5%)" if hold_days >= 365 else "STCG (20%)"

    pf["cash"] += net_proceeds
    pf["realized_pnl"] += realized
    pf["total_charges"] += charges
    pf["total_trades"] += 1
    if realized > 0:
        pf["win_trades"] += 1

    if qty_sell >= h["qty"]:
        del pf["holdings"][ticker]
    else:
        h["qty"] -= qty_sell

    pf["journal"].insert(0, {
        "date": dt_str,
        "plan": pf["id"],
        "action": "SELL",
        "ticker": ticker,
        "sleeve": h["sleeve"],
        "qty": qty_sell,
        "fill_price": round(fill_px, 2),
        "gross_value": round(gross, 0),
        "charges": round(charges, 2),
        "realized_pnl": round(realized, 0),
        "hold_days": int(hold_days),
        "tax_bucket": tax_bucket,
        "reason": reason,
    })


def compute_rankings(c, h, l, v, equities, dt):
    """Compute rankings for Plan A (Sharpe), Plan B/D (Pure-OHLCV Quiet-Accumulation 63d), and Plan S4 (Top-200 Turnover + 252d Return M0)."""
    cu, hu, lu, vu = c[equities], h[equities], l[equities], v[equities]
    adv126 = (cu * vu).rolling(126, min_periods=60).mean().loc[dt]
    adv20 = (cu * vu).rolling(20, min_periods=10).mean().loc[dt]
    valid_days = cu.loc[:dt].notna().sum()
    dr = cu.pct_change(fill_method=None)
    max_jump = dr.abs().max()

    dma200 = cu.rolling(200, min_periods=180).mean().loc[dt]
    dma50 = cu.rolling(50, min_periods=45).mean().loc[dt]
    hi252 = hu.rolling(252, min_periods=180).max().loc[dt]
    ret6m = cu.pct_change(126, fill_method=None).loc[dt]
    ret12m = cu.pct_change(252, fill_method=None).loc[dt]
    vol6m = (dr.rolling(126, min_periods=100).std() * np.sqrt(252)).loc[dt]
    vol12m = (dr.rolling(252, min_periods=200).std() * np.sqrt(252)).loc[dt]
    min1d20 = dr.rolling(20).min().loc[dt]

    # Plan A (Sharpe Dual Momentum)
    sharpe_s = 0.5 * (ret6m / vol6m.replace(0, np.nan)) + 0.5 * (ret12m / vol12m.replace(0, np.nan))

    # Pure-OHLCV Quiet-Accumulation 63d (VW-CLV * Up/Dn Vol Ratio * 52W-High Proximity)
    rng = (hu - lu).replace(0, np.nan)
    clv = ((cu - lu) - (hu - cu)) / rng
    dvol = cu * vu
    vw_clv = ((clv * dvol).rolling(63, min_periods=45).sum() / dvol.rolling(63, min_periods=45).sum().replace(0, np.nan)).loc[dt]
    up_vol = dr.clip(lower=0).rolling(63, min_periods=45).std().loc[dt]
    dn_vol = (-dr.clip(upper=0)).rolling(63, min_periods=45).std().replace(0, np.nan).loc[dt]
    asym = (up_vol / dn_vol).clip(0, 4)
    qa63_s = vw_clv * asym * (cu.loc[dt] / hi252.replace(0, np.nan))

    elig_a, elig_b = [], []
    for t in equities:
        cv = cu.loc[dt, t]
        if (
            pd.notna(cv) and pd.notna(dma200[t])
            and cv > dma200[t]
            and (pd.isna(min1d20[t]) or min1d20[t] > -0.15)
            and (pd.isna(adv20[t]) or adv20[t] > 5e7)
        ):
            sym = t.replace(".NS", "")
            if pd.notna(dma50[t]) and cv > dma50[t] and pd.notna(ret6m[t]) and ret6m[t] > 0 and pd.notna(sharpe_s[t]):
                elig_a.append((sym, float(sharpe_s[t])))
            if pd.notna(qa63_s[t]):
                elig_b.append((sym, float(qa63_s[t])))
    elig_a.sort(key=lambda x: x[1], reverse=True)
    elig_b.sort(key=lambda x: x[1], reverse=True)

    # Plan S4: Top-200 by 126-day rupee turnover (excl <200 valid days, >40% jump, or ASM/circuit-prone >15% 10d shock / >85% 20d vol)
    max10d_abs = dr.abs().rolling(10).max().loc[dt]
    vol20 = (dr.rolling(20, min_periods=15).std() * np.sqrt(252)).loc[dt]
    s4_pool = []
    for t in equities:
        if (
            valid_days[t] >= 200
            and (pd.isna(max_jump[t]) or max_jump[t] <= 0.40)
            and (pd.isna(max10d_abs[t]) or max10d_abs[t] <= 0.15)
            and (pd.isna(vol20[t]) or vol20[t] <= 0.85)
            and pd.notna(adv126[t])
        ):
            s4_pool.append((t, float(adv126[t])))
    s4_pool.sort(key=lambda x: x[1], reverse=True)
    top200 = [t for t, _ in s4_pool[:200]]

    elig_s4 = []
    for t in top200:
        if pd.notna(ret12m[t]) and pd.notna(cu.loc[dt, t]):
            elig_s4.append((t.replace(".NS", ""), float(ret12m[t])))
    elig_s4.sort(key=lambda x: x[1], reverse=True)

    breadth50 = float((cu.loc[dt] > dma50).mean() * 100.0)
    nifty_now = float(c["^NSEI"].loc[dt])
    nifty_200 = float(c["^NSEI"].rolling(200, min_periods=180).mean().loc[dt])
    nifty_e50 = float(c["^NSEI"].ewm(span=50, adjust=False).mean().loc[dt])
    gold_now = float(c["GOLDBEES.NS"].loc[dt])
    gold_200 = float(c["GOLDBEES.NS"].rolling(200, min_periods=180).mean().loc[dt])

    price_map = {t.replace(".NS", ""): float(cu.loc[dt, t]) for t in equities if pd.notna(cu.loc[dt, t])}
    price_map["GOLDBEES"] = gold_now

    return {
        "elig_a": elig_a,
        "elig_b": elig_b,
        "elig_s4": elig_s4,
        "breadth50": breadth50,
        "nifty": nifty_now,
        "nifty_200": nifty_200,
        "nifty_e50": nifty_e50,
        "nifty_bull": nifty_now > nifty_200,
        "gold": gold_now,
        "gold_bull": gold_now > gold_200,
        "prices": price_map,
    }


def rebalance_momentum_plan(pf: dict, elig: list, top_n: int, exit_rank: int, sig: dict, dt_str: str):
    prices = sig["prices"]
    if not sig["nifty_bull"]:
        for t in list(pf["holdings"].keys()):
            if t != "GOLDBEES":
                exec_sell(pf, t, pf["holdings"][t]["qty"], prices.get(t, pf["holdings"][t]["avg_price"]), dt_str, "Nifty < 200-DMA (Bear Regime Exit)")
        if sig["gold_bull"] and "GOLDBEES" not in pf["holdings"]:
            exec_buy(pf, "GOLDBEES", pf["cash"] * 0.98, sig["gold"], dt_str, "Defensive Gold", 0, "Bear Regime Hedge (Gold > 200-DMA)")
        return

    # Bull Regime: sell GOLDBEES if held
    if "GOLDBEES" in pf["holdings"]:
        exec_sell(pf, "GOLDBEES", pf["holdings"]["GOLDBEES"]["qty"], sig["gold"], dt_str, "Bull Regime Resumed")

    rank_map = {sym: idx + 1 for idx, (sym, _) in enumerate(elig)}
    # Sell stocks outside exit_rank
    for t in list(pf["holdings"].keys()):
        r = rank_map.get(t, 999)
        if r > exit_rank:
            exec_sell(pf, t, pf["holdings"][t]["qty"], prices.get(t, pf["holdings"][t]["avg_price"]), dt_str, f"Dropped to Rank #{r} (> {exit_rank})")
        else:
            pf["holdings"][t]["rank"] = r

    # Fill empty slots up to top_n
    open_slots = top_n - len(pf["holdings"])
    if open_slots > 0:
        eq = portfolio_equity(pf, prices)
        slot_val = (eq * 0.98) / top_n
        for sym, sc in elig:
            if open_slots <= 0:
                break
            if sym not in pf["holdings"]:
                exec_buy(pf, sym, slot_val, prices[sym], dt_str, "Momentum", rank_map[sym], f"Top-{top_n} Entry (Rank #{rank_map[sym]})")
                open_slots -= 1


ZERODHA_PLEDGE_FEE = 35.40  # Rs 30 + 18% GST per newly pledged ISIN (unpledge / instant-sell is Rs 0)


def rebalance_s4_plan(pf: dict, elig_s4: list, sig: dict, dt_str: str):
    """
    S4 3-Sleeve Rules (Upgraded for ₹1L–₹2L Zerodha Collateral Pledging):
      - 65% Top-8 Momentum stocks (Exit > Rank 16) — optimal diversification vs pledge cost (-27.5% OOS DD, ₹590/yr fees)
      - 20% GOLDBEES (15–25% band) — crash collateral cushion
      - 15% Cash Reserve
    Real-World Edge-Case Guards:
      1. Ticket Affordability Guard: skip any stock where 1 share > slot budget (picks next ranked stock)
      2. Realistic Zerodha ₹35.40 pledge fee logged on every newly purchased stock ISIN
    """
    prices = sig["prices"]
    rank_map = {sym: idx + 1 for idx, (sym, _) in enumerate(elig_s4)}

    # 1. Momentum Sleeve (65%): Exit rank > 16 first
    for t in list(pf["holdings"].keys()):
        if pf["holdings"][t]["sleeve"] != "Momentum (65%)":
            continue
        r = rank_map.get(t, 999)
        if r > 16:
            exec_sell(pf, t, pf["holdings"][t]["qty"], prices.get(t, pf["holdings"][t]["avg_price"]), dt_str, f"S4 Exit: Rank #{r} (> 16)")
        else:
            pf["holdings"][t]["rank"] = r

    # 2. Gold Sleeve (20%): Rebalance back to 20% ONLY if outside [15%, 25%]
    eq = portfolio_equity(pf, prices)
    gold_qty = pf["holdings"].get("GOLDBEES", {}).get("qty", 0)
    gold_val = gold_qty * sig["gold"]
    gold_w = gold_val / eq if eq > 0 else 0.0
    if gold_w < 0.15:
        buy_amt = (eq * 0.20) - gold_val
        prev_q = gold_qty
        exec_buy(pf, "GOLDBEES", buy_amt, sig["gold"], dt_str, "Gold (20%)", 0, f"S4 Gold Band Rebalance ({gold_w*100:.1f}% -> 20%)")
        if pf["holdings"].get("GOLDBEES", {}).get("qty", 0) > prev_q:
            pf["cash"] -= ZERODHA_PLEDGE_FEE
            pf["total_charges"] += ZERODHA_PLEDGE_FEE
            if pf["journal"] and pf["journal"][0].get("ticker") == "GOLDBEES":
                pf["journal"][0]["charges"] = round(pf["journal"][0]["charges"] + ZERODHA_PLEDGE_FEE, 2)
    elif gold_w > 0.25:
        trim_amt = gold_val - (eq * 0.20)
        q_trim = int(trim_amt // sig["gold"])
        if q_trim > 0:
            exec_sell(pf, "GOLDBEES", q_trim, sig["gold"], dt_str, f"S4 Gold Trim ({gold_w*100:.1f}% -> 20%)")

    # 3. Fill empty Momentum slots (up to 8 stocks, target 8.125% of total equity per slot, preserving ~15% cash reserve!)
    mom_held = [t for t, h in pf["holdings"].items() if h["sleeve"] == "Momentum (65%)"]
    open_slots = 8 - len(mom_held)
    if open_slots > 0:
        eq = portfolio_equity(pf, prices)
        slot_val = (eq * 0.65) / 8.0
        for sym, r12 in elig_s4:
            if open_slots <= 0:
                break
            if sym not in pf["holdings"] and sym in prices:
                px = float(prices[sym])
                # Edge-case guard: skip stocks where 1 share exceeds our slot budget
                if px * (1.0 + SLIPPAGE_BPS) > slot_val:
                    continue
                # Keep at least 14% cash reserve untouched
                budget = slot_val
                if pf["cash"] - slot_val < eq * 0.13:
                    avail = max(0.0, pf["cash"] - eq * 0.14)
                    if avail < max(5000.0, px * 1.01):
                        break
                    budget = avail
                exec_buy(pf, sym, budget, px, dt_str, "Momentum (65%)", rank_map[sym], f"S4 Top-8 Entry (Rank #{rank_map[sym]}, 12M +{r12*100:.0f}%)")
                if sym in pf["holdings"]:
                    # Deduct realistic Zerodha ₹35.40 ISIN pledge fee & record it in the journal row!
                    pf["cash"] -= ZERODHA_PLEDGE_FEE
                    pf["total_charges"] += ZERODHA_PLEDGE_FEE
                    if pf["journal"] and pf["journal"][0].get("ticker") == sym:
                        pf["journal"][0]["charges"] = round(pf["journal"][0]["charges"] + ZERODHA_PLEDGE_FEE, 2)
                    open_slots -= 1


SL_SLEEVE = "Sector-Leader (12.5%)"
SL_PF_NAME = "Core Equity: T2 Sector-Leader Top-8 (Zero Gold)"


def rebalance_sector_leader_plan(pf: dict, sl: dict, dt_str: str):
    """
    T2 Sector-Leader Top-8 Monthly (Zero Gold). `sl` = sector_leader_signal.compute_signal()
    at the previous month-end, with `prices` set to the fill-day closes.
      - Nifty <= 200-DMA: sell everything into LIQUIDBEES.
      - Else keep holdings ranked <= 16 (max 3/sector, max 8), buy up to 8 at 12.5% of equity.
    """
    prices = sl["prices"]
    pf["name"] = SL_PF_NAME

    def sell_all(ticker, reason):
        h = pf["holdings"][ticker]
        exec_sell(pf, ticker, h["qty"], prices.get(ticker, h.get("last_price", h["avg_price"])), dt_str, reason)

    def buy(ticker, amount, rank, reason):
        before = pf["holdings"].get(ticker, {}).get("qty", 0)
        exec_buy(pf, ticker, amount, prices[ticker], dt_str, SL_SLEEVE, rank, reason)
        if pf["holdings"].get(ticker, {}).get("qty", 0) > before:
            pf["holdings"][ticker]["sleeve"] = SL_SLEEVE
            pf["cash"] -= ZERODHA_PLEDGE_FEE
            pf["total_charges"] += ZERODHA_PLEDGE_FEE
            pf["journal"][0]["charges"] = round(pf["journal"][0]["charges"] + ZERODHA_PLEDGE_FEE, 2)

    if not sl["regime"]["bull"]:
        for t in list(pf["holdings"]):
            if t != sls.LIQUID_SYM:
                sell_all(t, "Nifty < 200-DMA (LiquidBees Shield)")
        buy(sls.LIQUID_SYM, pf["cash"], 0, "Bear Shield: 100% LiquidBees")
        return

    for t in (sls.LIQUID_SYM, "GOLDBEES"):
        if t in pf["holdings"]:
            sell_all(t, "Zero-Gold rebalance" if t == "GOLDBEES" else "Bull Regime Resumed")

    rank_map = {r["ticker"]: r["rank"] for r in sl["ranked"]}
    kept, per_sector = [], {}
    for t in sorted(pf["holdings"], key=lambda x: rank_map.get(x, 999)):
        r = rank_map.get(t, 999)
        sec = sls.SECTOR_OF.get(f"{t}.NS")
        if r > sls.EXIT_RANK or per_sector.get(sec, 0) >= sls.SECTOR_CAP or len(kept) >= sls.TOP_N:
            sell_all(t, f"Sector-Leader Exit (Rank #{r}, {sec})")
            continue
        per_sector[sec] = per_sector.get(sec, 0) + 1
        pf["holdings"][t]["rank"] = r
        kept.append(t)

    slot_val = portfolio_equity(pf, prices) / sls.TOP_N
    # One-time migration: lift names carried over from S4 to the 12.5% slot. Later, winners run.
    for t in kept:
        if pf["holdings"][t]["sleeve"] != SL_SLEEVE:
            gap = slot_val - pf["holdings"][t]["qty"] * prices[t]
            buy(t, gap, rank_map[t], "Migration top-up to 12.5% slot")
            pf["holdings"][t]["sleeve"] = SL_SLEEVE

    for p in sls.select_entries(sl["ranked"], kept):
        buy(p["ticker"], slot_val, p["rank"], f"Sector-Leader Entry (Rank #{p['rank']}, {p['sector']})")


def record_mtm_snapshot(pf: dict, sig: dict, dt_str: str):
    prices = sig["prices"]
    invested = 0.0
    unrealized = 0.0
    for t, h in pf["holdings"].items():
        lp = prices.get(t, h["avg_price"])
        mv = h["qty"] * lp
        upnl = mv - (h["qty"] * h["avg_price"])
        h["last_price"] = round(lp, 2)
        h["market_value"] = round(mv, 0)
        h["unrealized_pnl"] = round(upnl, 0)
        h["unrealized_pct"] = round((lp / h["avg_price"] - 1.0) * 100.0, 2) if h["avg_price"] > 0 else 0.0
        invested += mv
        unrealized += upnl

    eq = pf["cash"] + invested
    ret_pct = (eq / pf["initial_capital"] - 1.0) * 100.0
    nifty_pct = (sig["nifty"] / pf["nifty_start"] - 1.0) * 100.0

    snap = {
        "date": dt_str,
        "equity": round(eq, 0),
        "cash": round(pf["cash"], 0),
        "invested": round(invested, 0),
        "unrealized_pnl": round(unrealized, 0),
        "realized_pnl": round(pf["realized_pnl"], 0),
        "total_charges": round(pf["total_charges"], 0),
        "return_pct": round(ret_pct, 2),
        "nifty_pct": round(nifty_pct, 2),
    }
    if pf["equity_history"] and pf["equity_history"][-1]["date"] > dt_str:
        # Never append a stale Yahoo date after a newer GCP Upstox EOD snapshot!
        return
    if pf["equity_history"] and pf["equity_history"][-1]["date"] == dt_str:
        pf["equity_history"][-1] = snap
    else:
        pf["equity_history"].append(snap)


def step_options_paper_plan(
    pf: dict, df_idx_upto: pd.DataFrame, dt_str: str, is_new_day: bool,
    is_bn: bool = False, dte_entry: int = 10, sig_mode: str = "ema_vix",
    exit_mode: str = "wide", lot_cap: int = None, margin_budget: float = None,
    add_liquid_yield: bool = True, update_holdings: bool = True
):
    """
    Generic Audited Bull Put Credit Spread Paper Engine (Nifty 10-DTE OR BankNifty 22-DTE)
    - Explicit leg-by-leg Trade Journal (Step 1 BUY Hedge -> Step 2 SELL Main; Exit Step 1 BUY Short -> Step 2 SELL Hedge)
    - Exact integer NSE lots (Nifty=75, BankNifty=30), true spread max-loss margin, 30% F&O tax bucket
    """
    r = 0.065
    row = df_idx_upto.iloc[-1]
    S = float(row["bn"] if is_bn else row["nifty"])
    vix = float(row["vix"])
    iv = max(0.08, vix / 100.0) * (1.22 if is_bn else 1.0)
    idx_s = df_idx_upto["bn"] if is_bn else df_idx_upto["nifty"]
    ema10 = float(idx_s.ewm(span=10, adjust=False).mean().iloc[-1])
    ema50 = float(idx_s.ewm(span=50, adjust=False).mean().iloc[-1])
    hi10 = float(idx_s.rolling(10).max().shift(1).iloc[-1]) if len(idx_s) > 11 else S * 1.05
    sym_prefix = "BANKNIFTY" if is_bn else "NIFTY"
    lot_qty = 30 if is_bn else 75
    step = 100 if is_bn else 50
    slip = 3.0 if is_bn else 1.5
    min_dte = 3 if dte_entry >= 20 else 1

    if add_liquid_yield and is_new_day and pf["cash"] > 0:
        pf["cash"] += pf["cash"] * (0.055 / 252.0)

    open_opt = pf.get("open_option")
    mtm_pnl = 0.0

    if open_opt is not None:
        if is_new_day:
            open_opt["dte"] = max(0, open_opt["dte"] - 1)
        T = max(0.0, open_opt["dte"] / 252.0)
        leg_prices = [
            bs_price_delta(S, leg["strike"], T, r, skew_iv(iv, S, leg["strike"], leg["type"]), leg["type"])[0]
            for leg in open_opt["legs"]
        ]
        cur_val = sum(p * leg["signed_qty"] for p, leg in zip(leg_prices, open_opt["legs"]))
        mtm_pnl = cur_val - open_opt["entry_val"]
        open_opt["last_mtm"] = round(mtm_pnl, 0)

        exit_reason = None
        if open_opt["dte"] <= min_dte:
            exit_reason = f"Expiry Exit (DTE <= {min_dte} — Avoid ITM Exercise STT)"
        elif exit_mode == "wide":
            if mtm_pnl >= open_opt["credit"] * 0.75:
                exit_reason = "Take Profit Hit (+75% of Credit)"
            elif mtm_pnl <= -open_opt["credit"] * 2.0:
                exit_reason = "Stop-Loss Hit (-2.0x Credit)"

        if exit_reason:
            qty = open_opt["lots"] * lot_qty
            leg_costs = [
                nse_opt_leg_cost(p, abs(leg["signed_qty"]), leg["signed_qty"] > 0, slip)
                for p, leg in zip(leg_prices, open_opt["legs"])
            ]
            ec = sum(leg_costs)
            net_pnl = mtm_pnl - open_opt["entry_cost"] - ec
            hold_days = (pd.Timestamp(dt_str) - pd.Timestamp(open_opt["entry_date"])).days
            pf["cash"] += net_pnl
            pf["realized_pnl"] += net_pnl
            pf["total_charges"] += ec
            pf["total_trades"] += 1
            if net_pnl > 0:
                pf["win_trades"] += 1

            exp_str = open_opt["expiry_str"]
            short_leg, long_leg = open_opt["legs"][0], open_opt["legs"][1]
            p_short_exit, p_long_exit = leg_prices[0], leg_prices[1]
            c_short_exit, c_long_exit = leg_costs[0], leg_costs[1]
            pnl_short = (short_leg["entry_px"] - p_short_exit) * qty - short_leg["entry_cost"] - c_short_exit
            pnl_long = (p_long_exit - long_leg["entry_px"]) * qty - long_leg["entry_cost"] - c_long_exit

            pf["journal"].insert(0, {
                "date": dt_str, "plan": pf["id"], "action": "SELL (Exit Hedge)",
                "ticker": f"{sym_prefix} {exp_str} {long_leg['strike']} PE",
                "sleeve": f"Opt Leg 2/2 ({open_opt['lots']} lots)", "qty": qty,
                "fill_price": round(p_long_exit, 2), "gross_value": round(p_long_exit * qty, 0),
                "charges": round(c_long_exit, 2), "realized_pnl": round(pnl_long, 0),
                "hold_days": int(hold_days), "tax_bucket": "F&O Business (30%)",
                "reason": f"Exit Step 2 (Close Hedge): {exit_reason} | Net Spread P&L: {'+' if net_pnl >= 0 else ''}Rs {net_pnl:,.0f}",
            })
            pf["journal"].insert(0, {
                "date": dt_str, "plan": pf["id"], "action": "BUY (Exit Short)",
                "ticker": f"{sym_prefix} {exp_str} {short_leg['strike']} PE",
                "sleeve": f"Opt Leg 1/2 ({open_opt['lots']} lots)", "qty": qty,
                "fill_price": round(p_short_exit, 2), "gross_value": round(p_short_exit * qty, 0),
                "charges": round(c_short_exit, 2), "realized_pnl": round(pnl_short, 0),
                "hold_days": int(hold_days), "tax_bucket": "F&O Business (30%)",
                "reason": f"Exit Step 1 (Buy Back Short Put First): {exit_reason}",
            })
            pf["open_option"] = None
            if update_holdings:
                pf["holdings"] = {}
            mtm_pnl = 0.0
        else:
            exp_str = open_opt["expiry_str"]
            short_leg, long_leg = open_opt["legs"][0], open_opt["legs"][1]
            qty = open_opt["lots"] * lot_qty
            if update_holdings:
                pf["holdings"] = {
                    f"SELL {sym_prefix} {exp_str} {short_leg['strike']} PE": {
                        "qty": qty, "avg_price": round(short_leg["entry_px"], 2), "last_price": round(leg_prices[0], 2),
                        "buy_date": open_opt["entry_date"], "sleeve": f"Short Put ({open_opt['dte']} DTE left)", "rank": 0,
                        "market_value": round(open_opt["margin_locked"], 0),
                        "unrealized_pnl": round((short_leg["entry_px"] - leg_prices[0]) * qty, 0),
                        "unrealized_pct": round(((short_leg["entry_px"] - leg_prices[0]) / max(short_leg["entry_px"], 1)) * 100.0, 2),
                    },
                    f"BUY {sym_prefix} {exp_str} {long_leg['strike']} PE": {
                        "qty": qty, "avg_price": round(long_leg["entry_px"], 2), "last_price": round(leg_prices[1], 2),
                        "buy_date": open_opt["entry_date"], "sleeve": f"Hedge Put ({open_opt['dte']} DTE left)", "rank": 0,
                        "market_value": round(leg_prices[1] * qty, 0),
                        "unrealized_pnl": round((leg_prices[1] - long_leg["entry_px"]) * qty, 0),
                        "unrealized_pct": round(((leg_prices[1] - long_leg["entry_px"]) / max(long_leg["entry_px"], 1)) * 100.0, 2),
                    },
                }
            pf["status_note"] = f"ACTIVE SPREAD ({open_opt['lots']} lots, {open_opt['dte']} DTE left): SELL {sym_prefix} {exp_str} {short_leg['strike']} PE + BUY {sym_prefix} {exp_str} {long_leg['strike']} PE"

    if pf.get("open_option") is None:
        trig = (ema10 > ema50 and vix >= 15.0) if sig_mode == "ema_vix" else (S > hi10)
        avail_margin = margin_budget if margin_budget is not None else (pf["cash"] * 0.85)
        if trig and avail_margin >= 65_000:
            T0 = float(dte_entry) / 252.0
            k1 = max(step, round((S * np.exp(-0.77 * iv * np.sqrt(T0))) / step) * step)
            k2 = max(step, min(k1 - step * 2, round((S * np.exp(-1.45 * iv * np.sqrt(T0))) / step) * step))
            true_margin = max(65_000.0, (k1 - k2) * lot_qty)
            n_lots = int(avail_margin // true_margin)
            if lot_cap is not None:
                n_lots = min(n_lots, lot_cap)
            if n_lots >= 1:
                qty = n_lots * lot_qty
                exp_dt = pd.Timestamp(dt_str) + pd.Timedelta(days=int(round(dte_entry * 1.4)))
                exp_str = exp_dt.strftime("%d-%b-%Y")
                p_short = bs_price_delta(S, k1, T0, r, skew_iv(iv, S, k1, "P"), "P")[0]
                p_long = bs_price_delta(S, k2, T0, r, skew_iv(iv, S, k2, "P"), "P")[0]
                c_short = nse_opt_leg_cost(p_short, qty, True, slip)
                c_long = nse_opt_leg_cost(p_long, qty, False, slip)
                legs = [
                    {"type": "P", "strike": int(k1), "signed_qty": -qty, "entry_px": float(p_short), "entry_cost": float(c_short)},
                    {"type": "P", "strike": int(k2), "signed_qty": qty, "entry_px": float(p_long), "entry_cost": float(c_long)},
                ]
                ev = (-p_short + p_long) * qty
                ec = c_short + c_long
                credit = -ev
                if credit > 500:
                    label = f"SELL {sym_prefix} {k1} PE / BUY {k2} PE ({exp_str})"
                    pf["total_charges"] += ec
                    pf["open_option"] = {
                        "label": label, "expiry_str": exp_str, "legs": legs, "lots": n_lots,
                        "dte": dte_entry, "entry_date": dt_str, "entry_val": ev, "entry_cost": ec,
                        "credit": credit, "margin_locked": true_margin * n_lots, "last_mtm": 0.0,
                    }
                    trig_desc = f"EMA10>EMA50 & VIX {vix:.1f}>=15" if sig_mode == "ema_vix" else f"{sym_prefix} {S:.0f} > 10D High {hi10:.0f}"
                    pf["journal"].insert(0, {
                        "date": dt_str, "plan": pf["id"], "action": "SELL (Main Leg)",
                        "ticker": f"{sym_prefix} {exp_str} {int(k1)} PE",
                        "sleeve": f"Opt Leg 2/2 ({n_lots} lots)", "qty": qty,
                        "fill_price": round(p_short, 2), "gross_value": round(p_short * qty, 0),
                        "charges": round(c_short, 2), "realized_pnl": None, "hold_days": None,
                        "tax_bucket": "F&O Business (30%)",
                        "reason": f"Entry Step 2 (Sell Put for Income): Net Credit Rs {p_short - p_long:.1f}/u (Rs {credit:,.0f}) | {trig_desc}",
                    })
                    pf["journal"].insert(0, {
                        "date": dt_str, "plan": pf["id"], "action": "BUY (Hedge Leg)",
                        "ticker": f"{sym_prefix} {exp_str} {int(k2)} PE",
                        "sleeve": f"Opt Leg 1/2 ({n_lots} lots)", "qty": qty,
                        "fill_price": round(p_long, 2), "gross_value": round(p_long * qty, 0),
                        "charges": round(c_long, 2), "realized_pnl": None, "hold_days": None,
                        "tax_bucket": "F&O Business (30%)",
                        "reason": f"Entry Step 1 (Buy Hedge First for Margin Benefit): Caps max loss at {int(k1 - k2)} pts",
                    })
                    if update_holdings:
                        pf["holdings"] = {
                            f"SELL {sym_prefix} {exp_str} {int(k1)} PE": {
                                "qty": qty, "avg_price": round(p_short, 2), "last_price": round(p_short, 2),
                                "buy_date": dt_str, "sleeve": f"Short Put ({dte_entry} DTE left)", "rank": 0,
                                "market_value": round(true_margin * n_lots, 0), "unrealized_pnl": round(-c_short, 0), "unrealized_pct": 0.0,
                            },
                            f"BUY {sym_prefix} {exp_str} {int(k2)} PE": {
                                "qty": qty, "avg_price": round(p_long, 2), "last_price": round(p_long, 2),
                                "buy_date": dt_str, "sleeve": f"Hedge Put ({dte_entry} DTE left)", "rank": 0,
                                "market_value": round(p_long * qty, 0), "unrealized_pnl": round(-c_long, 0), "unrealized_pct": 0.0,
                            },
                        }
                    pf["status_note"] = f"OPENED TODAY ({n_lots} lots): Step 1 BUY {sym_prefix} {exp_str} {int(k2)} PE @ Rs {p_long:.1f} -> Step 2 SELL {int(k1)} PE @ Rs {p_short:.1f}"
        elif update_holdings:
            pf["holdings"] = {
                "LIQUIDBEES (Idle Collateral)": {
                    "qty": int(pf["cash"] // 1000), "avg_price": 1000.0, "last_price": 1000.0,
                    "buy_date": pf["start_date"], "sleeve": "5.5% Liquid Yield", "rank": 0,
                    "market_value": round(pf["cash"], 0),
                    "unrealized_pnl": round(pf["cash"] - pf["initial_capital"] - pf["realized_pnl"], 0),
                    "unrealized_pct": round(((pf["cash"] / pf["initial_capital"]) - 1.0) * 100.0, 2),
                }
            }
            if sig_mode == "ema_vix":
                pf["status_note"] = f"WAITING IN LIQUIDBEES (5.5% yield) — Need EMA10 ({ema10:.0f}) > EMA50 ({ema50:.0f}) & VIX >= 15 (currently VIX {vix:.2f})"
            else:
                pf["status_note"] = f"WAITING IN LIQUIDBEES (5.5% yield) — Need {sym_prefix} ({S:.0f}) > 10-Day High ({hi10:.0f})"
        else:
            pf["status_note"] = f"OPTIONS OVERLAY IDLE (VIX {vix:.2f} < 15) — Equity & LiquidBees sleeves compounding normally"

    if update_holdings:
        eq = pf["cash"] + mtm_pnl
        snap = {
            "date": dt_str, "equity": round(eq, 0), "cash": round(pf["cash"], 0),
            "invested": round(pf["open_option"]["margin_locked"], 0) if pf.get("open_option") else 0.0,
            "unrealized_pnl": round(mtm_pnl, 0), "realized_pnl": round(pf["realized_pnl"], 0),
            "total_charges": round(pf["total_charges"], 0),
            "return_pct": round((eq / pf["initial_capital"] - 1.0) * 100.0, 2),
            "nifty_pct": round((float(row["nifty"]) / pf["nifty_start"] - 1.0) * 100.0, 2),
        }
        if pf["equity_history"] and pf["equity_history"][-1]["date"] == dt_str:
            pf["equity_history"][-1] = snap
        else:
            pf["equity_history"].append(snap)
    return mtm_pnl


def step_pledged_dual_engine(pf: dict, sig: dict, df_idx_upto: pd.DataFrame, dt_str: str, ym: str, is_new_day: bool):
    """
    Plan D (Audited Triple-Engine SEBI 50:50 Stack — 37.1% Backtest / ~26-32% Live Est. Post-Tax CAGR, 0 Margin Breaches!):
    - 65% Pledged Equity: Bi-Weekly Top-5 FIP Smooth Momentum + Daily Breadth Crash Shield (to GOLDBEES)
    - 35% LiquidBees Cash Reserve: 5.5% yield + satisfies SEBI mandatory 50:50 cash-to-collateral rule
    - Free Pledged Overnight Margin = cash*0.90 + min(equity*0.70, cash*0.90)
    - Options Overlay (Max 1 spread at a time):
        Priority 1: Nifty 10-DTE Bull Put Spread (EMA10>50 & VIX>=15, 75% TP / 2x SL)
        Priority 2: BankNifty 22-DTE Bull Put Spread (10D-High Breakout, Any VIX, hold to 3 DTE)
    """
    prices = sig["prices"]
    if is_new_day and pf["cash"] > 0:
        pf["cash"] += pf["cash"] * (0.055 / 252.0)
    if is_new_day and pf["last_rebal_date"] is not None:
        pf["days_since_rebal"] += 1

    # 1. Equity Sleeve (65% Target — Bi-Weekly Top-5 FIP + Daily Breadth Crash Shield)
    eq_now = portfolio_equity(pf, prices)
    trig_rebal = (pf["days_since_rebal"] >= 10)
    if not pf["in_crash_shield"] and sig["breadth50"] < 22.0 and sig["nifty"] < sig["nifty_e50"]:
        pf["in_crash_shield"] = True
        for t in list(pf["holdings"].keys()):
            if not t.startswith(("SELL ", "BUY ")) and t != "GOLDBEES":
                exec_sell(pf, t, pf["holdings"][t]["qty"], prices.get(t, pf["holdings"][t]["avg_price"]), dt_str, f"Triple Stack Crash Shield (Breadth {sig['breadth50']:.1f}% < 22%)")
        if sig["gold_bull"] and "GOLDBEES" not in pf["holdings"]:
            avail = max(0.0, pf["cash"] - eq_now * 0.35)
            exec_buy(pf, "GOLDBEES", avail, sig["gold"], dt_str, "Defensive Gold (65%)", 0, "Crash Shield Hedge")
    elif pf["in_crash_shield"] and sig["breadth50"] > 45.0 and sig["nifty"] > sig["nifty_e50"]:
        pf["in_crash_shield"] = False
        trig_rebal = True

    if not pf["in_crash_shield"] and trig_rebal:
        if not sig["nifty_bull"]:
            for t in list(pf["holdings"].keys()):
                if not t.startswith(("SELL ", "BUY ")) and t != "GOLDBEES":
                    exec_sell(pf, t, pf["holdings"][t]["qty"], prices.get(t, pf["holdings"][t]["avg_price"]), dt_str, "Triple Stack: Nifty < 200-DMA")
        else:
            if "GOLDBEES" in pf["holdings"]:
                exec_sell(pf, "GOLDBEES", pf["holdings"]["GOLDBEES"]["qty"], sig["gold"], dt_str, "Bull Regime Resumed")
            rank_map = {sym: idx + 1 for idx, (sym, _) in enumerate(sig["elig_b"])}
            for t in list(pf["holdings"].keys()):
                if t.startswith(("SELL ", "BUY ")):
                    continue
                if rank_map.get(t, 999) > 12:
                    exec_sell(pf, t, pf["holdings"][t]["qty"], prices.get(t, pf["holdings"][t]["avg_price"]), dt_str, f"Triple Stack FIP-5 Exit (Rank > 12)")
                else:
                    pf["holdings"][t]["rank"] = rank_map[t]
            eq_held = [t for t in pf["holdings"] if not t.startswith(("SELL ", "BUY "))]
            open_slots = 5 - len(eq_held)
            if open_slots > 0:
                slot_val = (eq_now * 0.65) / 5.0
                for sym, _ in sig["elig_b"]:
                    if open_slots <= 0:
                        break
                    if sym not in pf["holdings"] and sym in prices:
                        if pf["cash"] - slot_val >= eq_now * 0.32:
                            exec_buy(pf, sym, slot_val, prices[sym], dt_str, "Pledged FIP-5 (65%)", rank_map[sym], f"Triple Stack FIP-5 Entry (Rank #{rank_map[sym]})")
                            open_slots -= 1
        pf["days_since_rebal"] = 0
        pf["last_rebal_date"] = dt_str
        pf["last_rebal_month"] = ym

    # 2. SEBI 50:50 Compliant Usable Overnight F&O Margin
    eq_val_only = sum(h["qty"] * prices.get(t, h["avg_price"]) for t, h in pf["holdings"].items() if not t.startswith(("SELL ", "BUY ")))
    cash_collat = max(0.0, pf["cash"]) * 0.90
    sebi_margin = cash_collat + min(eq_val_only * 0.70, cash_collat)

    # 3. Single-Slot Options Rotation (Priority 1: Nifty 10-DTE when EMA10>50 & VIX>=15; Priority 2: BankNifty 22-DTE on 10D-High)
    open_opt = pf.get("open_option")
    if open_opt is not None:
        is_bn = "BANKNIFTY" in open_opt["label"]
        mtm_opt = step_options_paper_plan(
            pf, df_idx_upto, dt_str, is_new_day,
            is_bn=is_bn, dte_entry=(22 if is_bn else 10),
            sig_mode=("brk_hi10" if is_bn else "ema_vix"), exit_mode=("hold" if is_bn else "wide"),
            margin_budget=sebi_margin * 0.90, add_liquid_yield=False, update_holdings=False
        )
    else:
        # Try Priority 1 (Nifty 10-DTE) first; if not triggered, try Priority 2 (BankNifty 22-DTE)
        mtm_opt = step_options_paper_plan(
            pf, df_idx_upto, dt_str, is_new_day,
            is_bn=False, dte_entry=10, sig_mode="ema_vix", exit_mode="wide",
            margin_budget=sebi_margin * 0.90, add_liquid_yield=False, update_holdings=False
        )
        if pf.get("open_option") is None:
            mtm_opt = step_options_paper_plan(
                pf, df_idx_upto, dt_str, is_new_day,
                is_bn=True, dte_entry=22, sig_mode="brk_hi10", exit_mode="hold",
                margin_budget=sebi_margin * 0.90, add_liquid_yield=False, update_holdings=False
            )

    # 4. Record combined single-account MTM equity snapshot
    invested = 0.0
    unrealized = mtm_opt
    for t, h in pf["holdings"].items():
        if t.startswith(("SELL ", "BUY ")):
            continue
        lp = prices.get(t, h["avg_price"])
        mv = h["qty"] * lp
        upnl = mv - (h["qty"] * h["avg_price"])
        h["last_price"] = round(lp, 2)
        h["market_value"] = round(mv, 0)
        h["unrealized_pnl"] = round(upnl, 0)
        h["unrealized_pct"] = round((lp / h["avg_price"] - 1.0) * 100.0, 2) if h["avg_price"] > 0 else 0.0
        invested += mv
        unrealized += upnl

    eq_tot = pf["cash"] + invested + mtm_opt
    snap = {
        "date": dt_str, "equity": round(eq_tot, 0), "cash": round(pf["cash"], 0),
        "invested": round(invested, 0), "unrealized_pnl": round(unrealized, 0),
        "realized_pnl": round(pf["realized_pnl"], 0), "total_charges": round(pf["total_charges"], 0),
        "return_pct": round((eq_tot / pf["initial_capital"] - 1.0) * 100.0, 2),
        "nifty_pct": round((sig["nifty"] / pf["nifty_start"] - 1.0) * 100.0, 2),
    }
    if pf["equity_history"] and pf["equity_history"][-1]["date"] > dt_str:
        # Never append a stale Yahoo date after a newer GCP Upstox EOD snapshot!
        return
    if pf["equity_history"] and pf["equity_history"][-1]["date"] == dt_str:
        pf["equity_history"][-1] = snap
    else:
        pf["equity_history"].append(snap)


def step_single_day(state: dict, c, h, l, v, equities, df_idx, dt: pd.Timestamp):
    dt_str = str(dt.date())
    ym = dt_str[:7]
    pfs4 = state["portfolios"]["plan_s4"]
    # Stale-date guard BEFORE rebalancing: never let an older Yahoo bar trigger a rebalance after a newer GCP EOD date!
    if pfs4.get("equity_history") and pfs4["equity_history"][-1]["date"] > dt_str:
        return
    sig = compute_rankings(c, h, l, v, equities, dt)

    # Core Equity Sleeve (plan_s4): T2 Sector-Leader Top-8 Monthly, Zero Gold
    # T+1 Pledge Safety: rebalance on 1st Friday of the month (weekday==4) so T+1 settlement lands Monday
    # (never collides with Tuesday NIFTY or Thursday SENSEX expiry!), with fallback at day >= 7 if 1st Friday was a holiday.
    if pfs4["last_rebal_month"] != ym and (dt.weekday() == 4 or dt.day >= 7):
        sl_close, sl_volume = sls.load_pickle_frames()
        month_start = dt.replace(day=1)
        month_end = sl_close.index[sl_close.index < month_start][-1]
        if (month_start - month_end).days > 7:
            raise RuntimeError(f"Sector-Leader data stale: last prior-month close is {month_end.date()}")
        sl = sls.compute_signal(sl_close, sl_volume, as_of=month_end)
        fills = sl_close.loc[:dt].ffill().iloc[-1].dropna()
        sl["prices"] = {**sig["prices"], **{t.replace(".NS", ""): float(x) for t, x in fills.items() if t != "^NSEI"}}
        rebalance_sector_leader_plan(pfs4, sl, dt_str=dt_str)
        sig["prices"] = sl["prices"]
        pfs4["last_rebal_month"] = ym
        pfs4["last_rebal_date"] = dt_str
    record_mtm_snapshot(pfs4, sig, dt_str)

    if not state.get("last_market_date") or dt_str >= state["last_market_date"]:
        state["last_market_date"] = dt_str


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-from", default=None, help="Reset state and replay daily from YYYY-MM-DD (e.g. 2026-12-01)")
    args = ap.parse_args()

    c, o, v, equities = load_250()
    h = pd.read_pickle(os.path.join(ROOT_DIR, "data", "high_250.pkl")).ffill(limit=5)
    l = pd.read_pickle(os.path.join(ROOT_DIR, "data", "low_250.pkl")).ffill(limit=5)
    df_idx = load_indices()

    if args.replay_from:
        replay_dates = c.index[c.index >= pd.Timestamp(args.replay_from)]
        first_dt = replay_dates[0]
        first_str = str(first_dt.date())
        nifty_0 = float(c["^NSEI"].loc[first_dt])
        state = {
            "last_updated_ist": None,
            "last_market_date": None,
            "portfolios": {
                "plan_s4": new_portfolio("plan_s4", SL_PF_NAME, first_str, nifty_0),
            },
        }
        print(f"Replaying {len(replay_dates)} trading days from {first_str} to {replay_dates[-1].date()}...")
        for dt in replay_dates:
            step_single_day(state, c, h, l, v, equities, df_idx, dt)
    else:
        dt = c.index[-1]
        dt_str = str(dt.date())
        nifty_now = float(c["^NSEI"].loc[dt])
        if os.path.exists(STATE_JSON):
            with open(STATE_JSON) as f:
                state = json.load(f)
        else:
            state = {
                "last_updated_ist": None,
                "last_market_date": None,
                "portfolios": {},
            }
        if "plan_s4" not in state["portfolios"]:
            state["portfolios"]["plan_s4"] = new_portfolio("plan_s4", SL_PF_NAME, dt_str, nifty_now)
        # Preserve ONLY our 3 lean sleeves (never touch GCP's plan_opt4_1m or plan_swing!)
        state["portfolios"] = {k: v for k, v in state["portfolios"].items() if k in ("plan_opt4_1m", "plan_swing", "plan_s4")}
        step_single_day(state, c, h, l, v, equities, df_idx, dt)

    ist = timezone(timedelta(hours=5, minutes=30))
    state["last_updated_ist"] = datetime.now(ist).strftime("%Y-%m-%d %H:%M IST")

    with open(STATE_JSON, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    with open(STATE_JS, "w", encoding="utf-8") as f:
        f.write("window.__PAPER_STATE__ = ")
        json.dump(state, f)
        f.write(";\n")

    for k, pf in state["portfolios"].items():
        snap = pf["equity_history"][-1]
        print(f"[{k.upper():<10}] Equity: Rs {snap['equity']:>9,.0f} ({snap['return_pct']:>+6.2f}% vs Nifty {snap['nifty_pct']:>+5.2f}%) | Cash: Rs {snap['cash']:>7,.0f} | Pos: {len(pf['holdings']):>2d} | Charges: Rs {snap['total_charges']:>5,.0f} | Journal: {len(pf['journal'])} trades")


if __name__ == "__main__":
    main()
