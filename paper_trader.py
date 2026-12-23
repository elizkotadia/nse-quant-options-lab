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
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from alpha_research import load_250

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


def compute_rankings(c, v, equities, dt):
    """Compute rankings for Plan A (Sharpe), Plan B (FIP+52W), and Plan S4 (Top-200 Turnover + 252d Return M0)."""
    cu = c[equities]
    vu = v[equities]
    adv126 = (cu * vu).rolling(126, min_periods=60).mean().loc[dt]
    adv20 = (cu * vu).rolling(20, min_periods=10).mean().loc[dt]
    valid_days = cu.loc[:dt].notna().sum()
    dr = cu.pct_change(fill_method=None)
    max_jump = dr.abs().max()

    dma200 = cu.rolling(200, min_periods=180).mean().loc[dt]
    dma50 = cu.rolling(50, min_periods=45).mean().loc[dt]
    hi252 = cu.rolling(252, min_periods=200).max().loc[dt]
    ret6m = cu.pct_change(126, fill_method=None).loc[dt]
    ret12m = cu.pct_change(252, fill_method=None).loc[dt]
    vol6m = (dr.rolling(126, min_periods=100).std() * np.sqrt(252)).loc[dt]
    vol12m = (dr.rolling(252, min_periods=200).std() * np.sqrt(252)).loc[dt]
    min1d20 = dr.rolling(20).min().loc[dt]
    pos6m = (dr > 0).rolling(126, min_periods=100).mean().loc[dt]

    # Plan A (Sharpe Dual Momentum) & Plan B (FIP + 52W)
    sharpe_s = 0.5 * (ret6m / vol6m.replace(0, np.nan)) + 0.5 * (ret12m / vol12m.replace(0, np.nan))
    fip_s = sharpe_s * (0.5 + pos6m) * (cu.loc[dt] / hi252.replace(0, np.nan))

    elig_a, elig_b = [], []
    for t in equities:
        cv = cu.loc[dt, t]
        if (
            pd.notna(cv) and pd.notna(dma200[t]) and pd.notna(dma50[t])
            and cv > dma200[t] and cv > dma50[t]
            and pd.notna(ret6m[t]) and ret6m[t] > 0
            and (pd.isna(min1d20[t]) or min1d20[t] > -0.15)
            and (pd.isna(adv20[t]) or adv20[t] > 5e7)
        ):
            sym = t.replace(".NS", "")
            if pd.notna(sharpe_s[t]):
                elig_a.append((sym, float(sharpe_s[t])))
            if pd.notna(fip_s[t]):
                elig_b.append((sym, float(fip_s[t])))
    elig_a.sort(key=lambda x: x[1], reverse=True)
    elig_b.sort(key=lambda x: x[1], reverse=True)

    # Plan S4: Top-200 by 126-day rupee turnover (excl <200 valid days or >40% daily jump), ranked by 252d return (M0)
    s4_pool = []
    for t in equities:
        if valid_days[t] >= 200 and (pd.isna(max_jump[t]) or max_jump[t] <= 0.40) and pd.notna(adv126[t]):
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


def rebalance_s4_plan(pf: dict, elig_s4: list, sig: dict, dt_str: str):
    """S4 3-Sleeve Rules: 65% Top-10 M0 (keep <= Rank 20) + 20% GOLDBEES (15-25% band) + 15% Cash Reserve."""
    prices = sig["prices"]
    rank_map = {sym: idx + 1 for idx, (sym, _) in enumerate(elig_s4)}

    # 1. Momentum Sleeve (65%): Exit rank > 20 first
    for t in list(pf["holdings"].keys()):
        if pf["holdings"][t]["sleeve"] != "Momentum (65%)":
            continue
        r = rank_map.get(t, 999)
        if r > 20:
            exec_sell(pf, t, pf["holdings"][t]["qty"], prices.get(t, pf["holdings"][t]["avg_price"]), dt_str, f"S4 Exit: Rank #{r} (> 20)")
        else:
            pf["holdings"][t]["rank"] = r

    # 2. Gold Sleeve (20%): Rebalance back to 20% ONLY if outside [15%, 25%]
    eq = portfolio_equity(pf, prices)
    gold_qty = pf["holdings"].get("GOLDBEES", {}).get("qty", 0)
    gold_val = gold_qty * sig["gold"]
    gold_w = gold_val / eq if eq > 0 else 0.0
    if gold_w < 0.15:
        buy_amt = (eq * 0.20) - gold_val
        exec_buy(pf, "GOLDBEES", buy_amt, sig["gold"], dt_str, "Gold (20%)", 0, f"S4 Gold Band Rebalance ({gold_w*100:.1f}% -> 20%)")
    elif gold_w > 0.25:
        trim_amt = gold_val - (eq * 0.20)
        q_trim = int(trim_amt // sig["gold"])
        if q_trim > 0:
            exec_sell(pf, "GOLDBEES", q_trim, sig["gold"], dt_str, f"S4 Gold Trim ({gold_w*100:.1f}% -> 20%)")

    # 3. Fill empty Momentum slots (up to 10 stocks, target 6.5% of total equity per slot, preserving ~15% cash reserve!)
    mom_held = [t for t, h in pf["holdings"].items() if h["sleeve"] == "Momentum (65%)"]
    open_slots = 10 - len(mom_held)
    if open_slots > 0:
        eq = portfolio_equity(pf, prices)
        slot_val = (eq * 0.65) / 10.0
        for sym, r12 in elig_s4:
            if open_slots <= 0:
                break
            if sym not in pf["holdings"] and sym in prices:
                # Keep at least 14% cash reserve untouched
                if pf["cash"] - slot_val < eq * 0.13:
                    avail = max(0.0, pf["cash"] - eq * 0.14)
                    if avail < 5000:
                        break
                    exec_buy(pf, sym, avail, prices[sym], dt_str, "Momentum (65%)", rank_map[sym], f"S4 Top-10 Entry (Rank #{rank_map[sym]}, 12M +{r12*100:.0f}%)")
                else:
                    exec_buy(pf, sym, slot_val, prices[sym], dt_str, "Momentum (65%)", rank_map[sym], f"S4 Top-10 Entry (Rank #{rank_map[sym]}, 12M +{r12*100:.0f}%)")
                open_slots -= 1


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
    if pf["equity_history"] and pf["equity_history"][-1]["date"] == dt_str:
        pf["equity_history"][-1] = snap
    else:
        pf["equity_history"].append(snap)


def main():
    c, o, v, equities = load_250()
    dt = c.index[-1]
    dt_str = str(dt.date())
    ym = dt_str[:7]
    sig = compute_rankings(c, v, equities, dt)

    if os.path.exists(STATE_JSON):
        with open(STATE_JSON) as f:
            state = json.load(f)
    else:
        state = {
            "last_updated_ist": None,
            "last_market_date": None,
            "portfolios": {
                "plan_a": new_portfolio("plan_a", "Plan A: Monthly Top-8 Dual Momentum", dt_str, sig["nifty"]),
                "plan_b": new_portfolio("plan_b", "Plan B: Bi-Weekly Top-5 FIP + Breadth Shield", dt_str, sig["nifty"]),
                "plan_s4": new_portfolio("plan_s4", "Plan S4: 65% Momentum + 20% Gold + 15% Cash", dt_str, sig["nifty"]),
            },
        }

    is_new_day = (state.get("last_market_date") != dt_str)

    # 1. Plan A (Monthly on 1st trading day of month, or initial launch)
    pfa = state["portfolios"]["plan_a"]
    if pfa["last_rebal_month"] != ym:
        rebalance_momentum_plan(pfa, sig["elig_a"], top_n=8, exit_rank=18, sig=sig, dt_str=dt_str)
        pfa["last_rebal_month"] = ym
        pfa["last_rebal_date"] = dt_str
    record_mtm_snapshot(pfa, sig, dt_str)

    # 2. Plan B (Bi-Weekly every 10 trading days + Daily Breadth Crash Shield)
    pfb = state["portfolios"]["plan_b"]
    if is_new_day:
        pfb["days_since_rebal"] += 1
    if not pfb["in_crash_shield"] and sig["breadth50"] < 22.0 and sig["nifty"] < sig["nifty_e50"]:
        pfb["in_crash_shield"] = True
        for t in list(pfb["holdings"].keys()):
            if t != "GOLDBEES":
                exec_sell(pfb, t, pfb["holdings"][t]["qty"], sig["prices"].get(t, pfb["holdings"][t]["avg_price"]), dt_str, f"Daily Crash Shield (Breadth {sig['breadth50']:.1f}% < 22%)")
        if sig["gold_bull"] and "GOLDBEES" not in pfb["holdings"]:
            exec_buy(pfb, "GOLDBEES", pfb["cash"] * 0.98, sig["gold"], dt_str, "Defensive Gold", 0, "Crash Shield Hedge")
    elif pfb["in_crash_shield"] and sig["breadth50"] > 45.0 and sig["nifty"] > sig["nifty_e50"]:
        pfb["in_crash_shield"] = False
        rebalance_momentum_plan(pfb, sig["elig_b"], top_n=5, exit_rank=12, sig=sig, dt_str=dt_str)
        pfb["days_since_rebal"] = 0
        pfb["last_rebal_date"] = dt_str
    elif not pfb["in_crash_shield"] and pfb["days_since_rebal"] >= 10:
        rebalance_momentum_plan(pfb, sig["elig_b"], top_n=5, exit_rank=12, sig=sig, dt_str=dt_str)
        pfb["days_since_rebal"] = 0
        pfb["last_rebal_date"] = dt_str
    record_mtm_snapshot(pfb, sig, dt_str)

    # 3. Plan S4 (65% Top-10 M0 + 20% Gold + 15% Cash — Monthly on 1st trading day of month)
    pfs4 = state["portfolios"]["plan_s4"]
    if pfs4["last_rebal_month"] != ym:
        rebalance_s4_plan(pfs4, sig["elig_s4"], sig=sig, dt_str=dt_str)
        pfs4["last_rebal_month"] = ym
        pfs4["last_rebal_date"] = dt_str
    record_mtm_snapshot(pfs4, sig, dt_str)

    ist = timezone(timedelta(hours=5, minutes=30))
    state["last_updated_ist"] = datetime.now(ist).strftime("%Y-%m-%d %H:%M IST")
    state["last_market_date"] = dt_str

    with open(STATE_JSON, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    with open(STATE_JS, "w", encoding="utf-8") as f:
        f.write("window.__PAPER_STATE__ = ")
        json.dump(state, f)
        f.write(";\n")

    for k, pf in state["portfolios"].items():
        snap = pf["equity_history"][-1]
        print(f"[{k.upper():<7}] Equity: Rs {snap['equity']:>9,.0f} | Cash: Rs {snap['cash']:>7,.0f} | Positions: {len(pf['holdings']):>2d} | Charges: Rs {snap['total_charges']:>5,.0f} | Journal Entries: {len(pf['journal'])}")


if __name__ == "__main__":
    main()
