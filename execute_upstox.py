"""
Upstox Free API v2 Programmatic Execution Bot (NSE Equity CNC + Options)
- Works with Upstox's Rs 0/month API v2 (https://api.upstox.com/v2)
- Reads live signals directly from docs/data.json
- Defaults to --dry-run (paper trade) so no real orders fire unless you explicitly pass --live
- Safety Guardrails:
  * Marketable LIMIT orders only (0.3% price collar on equities — never raw MARKET orders)
  * Sell-first sequencing (frees cash before placing buys)
  * Hold-buffer hysteresis (keeps existing holdings ranked <= 18 to save STCG & DP charges)
  * Auto-logs every order to trade_journal.csv for Indian FY tax filing
"""
import os
import sys
import csv
import json
import time
import argparse
import requests
from datetime import datetime

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_JSON = os.path.join(ROOT_DIR, "docs", "data.json")
JOURNAL_CSV = os.path.join(ROOT_DIR, "trade_journal.csv")
UPSTOX_BASE = "https://api.upstox.com/v2"


def upstox_headers():
    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        env_path = os.path.join(ROOT_DIR, ".env")
        if os.path.exists(env_path):
            for line in open(env_path):
                line = line.strip()
                if line.startswith("UPSTOX_ACCESS_TOKEN="):
                    token = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not token:
        return None
    return {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }


def log_journal(mode, strategy, ticker, side, qty, price, status):
    exists = os.path.exists(JOURNAL_CSV)
    with open(JOURNAL_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["timestamp", "mode", "strategy", "ticker", "side", "qty", "limit_price", "est_value_inr", "status"])
        w.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            mode, strategy, ticker, side, qty, round(price, 2), round(qty * price, 2), status
        ])


def fetch_upstox_holdings(headers):
    """Returns dict of {NSE_SYMBOL: qty} currently held in your Upstox Demat account."""
    r = requests.get(f"{UPSTOX_BASE}/portfolio/long-term-holdings", headers=headers, timeout=10)
    r.raise_for_status()
    holdings = {}
    for item in r.json().get("data", []):
        sym = item.get("tradingsymbol", "")
        qty = int(item.get("quantity", 0))
        if sym and qty > 0:
            holdings[sym] = qty
    return holdings


def place_upstox_equity_order(headers, instrument_token, ticker, qty, side, ltp, live=False):
    """Places a CNC Delivery Marketable Limit Order (+/- 0.3% collar) on Upstox v2."""
    limit_px = round(ltp * (1.003 if side == "BUY" else 0.997), 1)
    if not live:
        print(f"  [DRY-RUN] {side:<4} {qty:>4d} x {ticker:<12} @ Limit Rs {limit_px:>8.1f}  (Est Rs {qty*limit_px:>9,.0f})")
        log_journal("DRY_RUN", "EQUITY_MOMENTUM", ticker, side, qty, limit_px, "SIMULATED")
        return True

    payload = {
        "quantity": qty,
        "product": "D",  # D = Delivery (CNC) on Upstox v2
        "validity": "DAY",
        "price": limit_px,
        "tag": "nse_quant_bot",
        "instrument_token": instrument_token,
        "order_type": "LIMIT",
        "transaction_type": side,
        "disclosed_quantity": 0,
        "trigger_price": 0,
        "is_amo": False,
    }
    r = requests.post(f"{UPSTOX_BASE}/order/place", headers=headers, json=payload, timeout=10)
    ok = r.status_code == 200 and r.json().get("status") == "success"
    status = r.json().get("data", {}).get("order_id", r.text[:80])
    print(f"  [LIVE {'OK' if ok else 'ERR'}] {side:<4} {qty:>4d} x {ticker:<12} @ Limit Rs {limit_px:>8.1f} -> {status}")
    log_journal("LIVE", "EQUITY_MOMENTUM", ticker, side, qty, limit_px, status)
    return ok


def main():
    ap = argparse.ArgumentParser(description="Upstox Free API v2 Execution Bot")
    ap.add_argument("--strategy", choices=["top8", "fip5"], default="top8", help="top8 (Monthly) or fip5 (Bi-Weekly)")
    ap.add_argument("--capital", type=float, default=200_000.0, help="Total capital in INR (default 200000)")
    ap.add_argument("--live", action="store_true", help="DISABLED — legacy script; real order routing deferred to Stage B")
    args = ap.parse_args()
    if args.live:
        print("BLOCKED: execute_upstox.py is a legacy dry-run script (--live disabled until Stage B verified execution).")
        sys.exit(1)

    with open(DATA_JSON) as f:
        data = json.load(f)

    sig = data["live"][args.strategy]
    opt = data["live"]["options"]

    print(f"\n=== UPSTOX EXECUTION BOT ({'LIVE' if args.live else 'SAFE DRY-RUN'}) ===")
    print(f"Strategy  : {args.strategy.upper()} | Signal Date: {sig['as_of']} | Capital: Rs {args.capital:,.0f}")
    print(f"Regime    : {'BULL (Equities)' if sig['nifty_bull'] else 'BEAR (Defensive GOLDBEES/Cash)'} | Nifty {sig['nifty']} vs 200-DMA {sig['nifty_200']}")
    print(f"Options   : Nifty 10-DTE Bull Put -> {opt['grid_bp10']['status']}\n")

    headers = upstox_headers()
    if args.live and not headers:
        print("ERROR: Set UPSTOX_ACCESS_TOKEN environment variable before running with --live.")
        sys.exit(1)

    current_holdings = fetch_upstox_holdings(headers) if (args.live and headers) else {}
    target_tickers = {p["ticker"]: p for p in sig["picks"]}
    buffer_tickers = {b["ticker"] for b in sig["buffer"]}
    keep_set = set(target_tickers.keys()) | buffer_tickers

    # 1. SELL holdings outside the hold buffer (or all equities if Bear Regime)
    sells = []
    for sym, q in current_holdings.items():
        if (not sig["nifty_bull"] and sym != "GOLDBEES") or (sig["nifty_bull"] and sym not in keep_set):
            sells.append((sym, q))

    if sells:
        print("Step 1: Selling exited positions first (frees cash)...")
        for sym, q in sells:
            # In live mode, map sym -> Upstox NSE_EQ|ISIN via Upstox instrument master JSON
            place_upstox_equity_order(headers, f"NSE_EQ|{sym}", sym, q, "SELL", 0.0, live=args.live)
        if args.live:
            time.sleep(10)
    else:
        print("Step 1: No existing positions to sell.")

    # 2. BUY target positions
    print("\nStep 2: Target Buy Orders (Marketable Limit = Close x 1.003):")
    if not sig["nifty_bull"]:
        if sig["gold_bull"]:
            qty = int((args.capital * 0.98) // sig["gold"])
            place_upstox_equity_order(headers, "NSE_EQ|INF204KB17I5", "GOLDBEES", qty, "BUY", sig["gold"], live=args.live)
        else:
            print("  Hold 100% Cash / LIQUIDBEES until Nifty recovers above 200-DMA.")
    else:
        slot = (args.capital * 0.98) / sig["top_n"]
        for p in sig["picks"]:
            if p["ticker"] in current_holdings:
                print(f"  [HOLD]    {p['ticker']:<12} already held (Rank #{p['rank']})")
                continue
            qty = int(slot // p["price"])
            if qty > 0:
                place_upstox_equity_order(headers, f"NSE_EQ|{p['ticker']}", p["ticker"], qty, "BUY", p["price"], live=args.live)

    print(f"\nLogged execution summary to: {JOURNAL_CSV}")


if __name__ == "__main__":
    main()
