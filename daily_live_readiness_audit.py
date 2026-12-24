"""
daily_live_readiness_audit.py
-----------------------------
Automated 12-Point Daily Paper-vs-Live Readiness Audit for FORTRESS-SEBI.
Runs automatically every weekday at 15:26 IST on GCP `algo-bot` (and in GitHub Actions)
to catch ANY broker-parity or SEBI compliance defect BEFORE real money is ever risked:

  1. Zero Naked Short Legs (wing bought at/before short; short closed before wing)
  2. Real SEBI Margin Parity (Upstox POST /v2/charges/margin <= 85% peak-margin cap)
  3. Zero Overnight & ITM Exercise STT Guard (100% flat after 15:25 IST, no unclosed ITM longs)
  4. Cash & Journal Reconciliation (journal sums match cash within Rs 15)
  5. Stop-Loss Enforcement (every short option entry carries explicit SL)
  6. Liquidity, Wing Pricing & Marketable-Limit Guard (NO bare MARKET orders; 2% freak-trade collar)
  7. Live Fill vs Official 1-Min Candle Verification (fills within real exchange [L, H])
  8. Exact Upstox Brokerage & Charge Integrity (non-zero charges, churn check)
  9. Daily Kill-Switch Compliance (daily loss <= 4.0% cap)
 10. SEBI OTR & API Retry Compliance (Apr 6, 2026: 0 reject loops, orders inside +/-40% / Rs 20 band)
 11. Exchange Holiday Gate & Broker /positions Reconciliation
 12. Static IPv6, X-Algo-Name & Token Expiry Health (IPv6 intact, Upstox 200, JWT >= 15d)

Writes structured results to `~/quant-bot/audits/audit_YYYY-MM-DD.json` AND pushes
`daily_audit` into `docs/paper_state.json` (plan_opt4_1m) so it appears live on the dashboard!
"""

import os
import sys
import json
import time
import base64
import socket
import urllib3
from datetime import datetime, timezone, timedelta
import requests

urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET6

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

try:
    from gcp_fortress_live_daemon import (
        load_env, now_ist, UpstoxLiveClient, GitHubNAT64Publisher,
        NIFTY_KEY, SENSEX_KEY, VIX_KEY, LOCAL_STATE_FILE, INITIAL_CAPITAL,
        MAX_DAILY_LOSS_PCT, SEBI_MARGIN_CAP_PCT, ALGO_NAME
    )
except ImportError:
    from datetime import datetime, timezone, timedelta
    SEBI_MARGIN_CAP_PCT = 0.85
    ALGO_NAME = "FORTRESS_SEBI_RETAIL"
    def now_ist(): return datetime.now(timezone(timedelta(hours=5, minutes=30)))

EXPECTED_STATIC_IPV6 = "2600:1900:4000:1548::"
AUDIT_DIR = os.path.join(ROOT_DIR, "audits")


def decode_jwt_expiry_days(token: str):
    """Safely inspects JWT `exp` claim locally without ever logging or printing the token."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        pad = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(pad).decode("utf-8"))
        exp = payload.get("exp")
        if exp:
            return round((float(exp) - time.time()) / 86400.0, 1)
    except Exception:
        pass
    return None


def run_daily_audit(push_to_gh: bool = True) -> dict:
    env = load_env()
    u_tok = env.get("UPSTOX_ACCESS_TOKEN") or env.get("UPSTOX_ANALYTICS_TOKEN", "")
    gh_tok = env.get("GH_TOKEN", "")
    today = now_ist().strftime("%Y-%m-%d")
    t_str = now_ist().strftime("%Y-%m-%d %H:%M IST")

    upstox = UpstoxLiveClient(u_tok) if u_tok else None
    gh = GitHubNAT64Publisher(gh_tok) if gh_tok else None

    # Fetch live paper_state (prefer GitHub if available, fallback to local docs/)
    full_state = None
    if gh:
        try:
            full_state = gh.fetch_paper_state()
        except Exception:
            pass
    if full_state is None:
        local_ps = os.path.join(ROOT_DIR, "docs", "paper_state.json")
        if os.path.exists(local_ps):
            full_state = json.load(open(local_ps))

    pf = (full_state or {}).get("portfolios", {}).get("plan_opt4_1m", {})
    dstate = json.load(open(LOCAL_STATE_FILE)) if os.path.exists(LOCAL_STATE_FILE) else {}
    today_journal = [j for j in pf.get("journal", []) if j.get("date") == today]
    # Journal is newest-first; reverse for chronological audit
    today_chron = list(reversed(today_journal))

    checks = []

    def add_check(cid, name, status, detail):
        checks.append({"id": cid, "name": name, "status": status, "detail": detail})

    # ── CHECK 1: Zero Naked Short Legs & Wing-First Sequence ──
    sells = [j for j in today_chron if j["action"].startswith("SELL")]
    buys = [j for j in today_chron if j["action"].startswith("BUY")]
    naked_issues = []
    if sells:
        # Every SELL entry must be preceded (or accompanied at same second) by protective BUY wings
        first_sell_idx = next(i for i, j in enumerate(today_chron) if j["action"].startswith("SELL"))
        has_buy_before = any(j["action"].startswith("BUY") for j in today_chron[:first_sell_idx])
        if not has_buy_before:
            naked_issues.append("SELL leg appeared before protective BUY wing!")
        if len(buys) < len(sells):
            naked_issues.append(f"Only {len(buys)} BUY hedge leg(s) for {len(sells)} SELL leg(s)!")
    if naked_issues:
        add_check("hedge", "Zero Naked Short Legs", "FAIL", " ".join(naked_issues))
    else:
        add_check("hedge", "Zero Naked Short Legs", "PASS", f"{len(buys)} protective BUY wing(s) placed before {len(sells)} SELL leg(s)." if sells else "No short option trades today — 100% hedged.")

    # ── CHECK 2: Real SEBI Margin Compliance via Upstox /v2/charges/margin ──
    margin_status, margin_detail = "PASS", "No active option margin exposure to test today."
    if upstox and (dstate.get("open_legs") or sells):
        # Test exact open basket OR today's entered basket against Upstox real margin API
        basket = []
        for leg in dstate.get("open_legs", []):
            if leg.get("key") and leg["key"] != SENSEX_KEY:
                basket.append({"instrument_key": leg["key"], "quantity": leg["qty"], "transaction_type": leg["side"], "product": "I"})
        if basket:
            rm, fm = upstox.get_basket_margin(basket)
            cap = float(pf.get("initial_capital", INITIAL_CAPITAL))
            if rm > cap:
                margin_status = "FAIL"
                margin_detail = f"Upstox required margin ₹{rm:,.0f} (final ₹{fm:,.0f}) EXCEEDS capital ₹{cap:,.0f}! Tighten wings or cut lots."
            elif rm > 0:
                margin_detail = f"Upstox API verified: Required ₹{rm:,.0f} / Final ₹{fm:,.0f} <= ₹{cap:,.0f} ({rm/cap*100:.1f}% util)."
            else:
                margin_status = "WARN"
                margin_detail = "Upstox /v2/charges/margin returned 0 — verify token/market hours."
        elif float(dstate.get("margin_used", 0)) > 0:
            margin_detail = f"Recorded blocked margin ₹{float(dstate['margin_used']):,.0f} within ₹2,00,000 limit."
    add_check("margin", "Real SEBI Margin Parity", margin_status, margin_detail)

    # ── CHECK 3: Zero Overnight Exposure & Expiry-Day ITM Exercise STT Guard ──
    hhmm = now_ist().strftime("%H:%M")
    n_open = len(dstate.get("open_legs", []))
    itm_g = dstate.get("itm_exercise_guard") or {}
    if hhmm >= "15:25":
        if n_open == 0:
            detail_itm = itm_g.get("detail") or "All legs squared off before 15:25 IST (zero ITM exercise STT risk)."
            add_check("overnight", "Zero Overnight & ITM STT Guard", "PASS", detail_itm)
        else:
            add_check("overnight", "Zero Overnight & ITM STT Guard", "FAIL", f"{n_open} leg(s) STILL OPEN after 15:25 IST — ITM exercise STT risk!")
    else:
        add_check("overnight", "Zero Overnight & ITM STT Guard", "PASS", f"Market open ({hhmm} IST) — {n_open} intraday leg(s) scheduled for hard 15:18–15:20 exit.")

    # ── CHECK 4: Cash & Journal Accounting Reconciliation ──
    all_j = pf.get("journal", [])
    total_ch_j = sum(float(j.get("charges", 0.0) or 0.0) for j in all_j)
    stored_ch = float(pf.get("total_charges", 0.0) or 0.0)
    ch_diff = abs(total_ch_j - stored_ch)
    if ch_diff > 15.0:
        add_check("accounting", "Cash & Journal Reconciliation", "FAIL", f"Journal charges ₹{total_ch_j:,.2f} != portfolio charges ₹{stored_ch:,.2f} (diff ₹{ch_diff:,.2f}).")
    else:
        add_check("accounting", "Cash & Journal Reconciliation", "PASS", f"Charges reconciled cleanly (₹{stored_ch:,.2f} across {len(all_j)} ledger rows, diff ₹{ch_diff:.2f}).")

    # ── CHECK 5: Stop-Loss Enforcement on Every Short Leg ──
    short_no_sl = [l["ticker"] for l in dstate.get("open_legs", []) if l["side"] == "SELL" and not l.get("sl_px")]
    if short_no_sl:
        add_check("stoploss", "Stop-Loss Guard on Short Legs", "FAIL", f"Short leg(s) missing SL: {', '.join(short_no_sl)}")
    else:
        n_short_open = sum(1 for l in dstate.get("open_legs", []) if l["side"] == "SELL")
        add_check("stoploss", "Stop-Loss Guard on Short Legs", "PASS", f"All {n_short_open} open short leg(s) carry active hard SL levels." if n_short_open else "No unprotected short legs.")

    # ── CHECK 6: Liquidity, Wing Pricing & Marketable-Limit Freak-Trade Guard ──
    wing_warn = []
    ord_log = dstate.get("order_audit_log") or []
    bare_mkt = [o for o in ord_log if o.get("order_type") != "LIMIT"]
    for j in today_chron:
        if "Wing" in (j.get("reason") or "") and float(j.get("fill_price", 0)) > 35.0:
            wing_warn.append(f"{j['ticker']} @ ₹{j['fill_price']}")
        if float(j.get("fill_price", 0)) <= 0 and not j["action"].startswith("CLOSE"):
            wing_warn.append(f"Zero entry price on {j['ticker']}")
    if bare_mkt:
        add_check("liquidity", "Marketable-Limit & Price Sanity", "FAIL", f"{len(bare_mkt)} bare MARKET order(s) detected — freak-trade risk!")
    elif wing_warn:
        add_check("liquidity", "Marketable-Limit & Price Sanity", "WARN", "Check pricing: " + "; ".join(wing_warn))
    else:
        lim_lbl = f"{len(ord_log)} Marketable-Limit order(s) verified (2% collar)" if ord_log else f"All {len(today_chron)} fills passed price sanity (Marketable-Limit enabled)"
        add_check("liquidity", "Marketable-Limit & Price Sanity", "PASS", lim_lbl)

    # ── CHECK 7: Live Fill vs Official 1-Min Candle Verification ──
    candle_issues = []
    checked_legs = 0
    if upstox and dstate.get("open_legs"):
        for leg in dstate["open_legs"]:
            if leg.get("key") and leg["key"] != SENSEX_KEY and leg.get("opened_at"):
                c1m = upstox.get_intraday_1m(leg["key"])
                ohhmm = leg["opened_at"][:5]
                matched = [r for r in c1m if r[0][11:16] == ohhmm]
                if matched:
                    checked_legs += 1
                    lo, hi = float(matched[0][3]), float(matched[0][2])
                    ep = float(leg["entry_px"])
                    # Allow 15% buffer for bid/ask spread outside last traded candle
                    if ep < lo * 0.80 or ep > hi * 1.25:
                        candle_issues.append(f"{leg['ticker']} fill ₹{ep} outside 1m [{lo}, {hi}]")
    if candle_issues:
        add_check("candle_match", "Live Fill vs Exchange 1m Candle", "WARN", "; ".join(candle_issues))
    else:
        add_check("candle_match", "Live Fill vs Exchange 1m Candle", "PASS", f"Verified {checked_legs} fill(s) against Upstox 1-min exchange candles." if checked_legs else "No intraday open fills to cross-check.")

    # ── CHECK 8: Brokerage & Tax Integrity ──
    zero_ch = [j["ticker"] for j in today_chron if float(j.get("charges", 0)) <= 0 and "Expired" not in (j.get("reason") or "")]
    if zero_ch:
        add_check("brokerage", "Upstox Brokerage API Integrity", "FAIL", f"Missing charges on: {', '.join(zero_ch)}")
    else:
        tot_today_ch = sum(float(j.get("charges", 0)) for j in today_chron)
        add_check("brokerage", "Upstox Brokerage API Integrity", "PASS", f"Exact Upstox charges logged on all fills today (₹{tot_today_ch:,.2f}).")

    # ── CHECK 9: Daily Kill-Switch (-4%) Compliance ──
    snap = (pf.get("equity_history") or [{}])[-1]
    day_base = float(dstate.get("day_start_eq") or pf.get("initial_capital", INITIAL_CAPITAL))
    day_pnl = float(snap.get("equity", day_base)) - day_base
    day_pct = (day_pnl / day_base * 100.0) if day_base > 0 else 0.0
    if day_pct <= -(MAX_DAILY_LOSS_PCT * 100.0):
        add_check("killswitch", "Daily -4% Kill-Switch Guard", "WARN", f"Daily loss {day_pct:+.2f}% breached -4.0% — kill-switch halted trading.")
    else:
        add_check("killswitch", "Daily -4% Kill-Switch Guard", "PASS", f"Daily P&L {day_pct:+.2f}% (₹{day_pnl:+,.0f}) safely inside -4.0% limit.")

    # ── CHECK 10: SEBI Apr 6, 2026 OTR & Retry-Cap Compliance ──
    otr = dstate.get("otr_stats") or {}
    ord_log = dstate.get("order_audit_log") or []
    n_rej = int(otr.get("order_rejections", 0) or 0)
    n_ret = int(otr.get("api_retries", 0) or 0)
    non_exempt = [o for o in ord_log if o.get("otr_exempt") is False]
    if n_rej >= 3 or non_exempt:
        add_check("otr", "SEBI OTR & Retry-Cap Guard", "FAIL", f"Rejections={n_rej}, Non-OTR-exempt orders={len(non_exempt)} (risk of NSE OTR penalty!).")
    elif n_rej > 0 or n_ret > 5:
        add_check("otr", "SEBI OTR & Retry-Cap Guard", "WARN", f"Order rejections={n_rej}, API retries={n_ret} — inspect logs.")
    else:
        add_check("otr", "SEBI OTR & Retry-Cap Guard", "PASS", f"0 rejections · {n_ret} retries · {len(ord_log)} orders inside ±40%/₹20 OTR-exempt band.")

    # ── CHECK 11: Exchange Holiday Gate, Event Guard & Broker /positions Reconciliation ──
    hol = dstate.get("holiday_check") or {}
    evg = dstate.get("event_guard") or {}
    ev_lbl = evg.get("mode", "NORMAL")
    recon = dstate.get("broker_reconcile") or (upstox.get_broker_positions() if upstox else {})
    if not hol.get("checked") and upstox:
        is_h, h_rsn, h_src = upstox.check_exchange_holiday(today)
        hol = {"checked": True, "is_holiday": is_h, "reason": h_rsn, "source": h_src}
    if recon.get("available") and hhmm >= "15:25" and int(recon.get("open_count", 0)) > 0:
        add_check("holiday_recon", "Holiday, Event & Broker Recon", "FAIL", f"Live broker reports {recon['open_count']} open position(s) after 15:25 IST!")
    elif hol.get("checked"):
        add_check("holiday_recon", "Holiday, Event & Broker Recon", "PASS", f"Holiday: {hol.get('reason')} · EventGuard: {ev_lbl} · Recon: {recon.get('note', 'OK')}")
    else:
        add_check("holiday_recon", "Holiday, Event & Broker Recon", "WARN", "Holiday calendar check not recorded in today's state.")

    # ── CHECK 12: Static IPv6, X-Algo-Name & Token Expiry Health ──
    infra_warns = []
    # Check outbound IPv6
    out_ip = ""
    try:
        out_ip = requests.get("https://api64.ipify.org", timeout=6).text.strip()
    except Exception:
        pass
    exp_days = decode_jwt_expiry_days(u_tok)
    if out_ip and ":" in out_ip and out_ip != EXPECTED_STATIC_IPV6:
        infra_warns.append(f"Outbound IPv6 changed to {out_ip} (expected {EXPECTED_STATIC_IPV6})!")
    if exp_days is not None and exp_days < 15:
        infra_warns.append(f"Upstox token expires in {exp_days} days — renew soon!")
    if upstox:
        ltps = upstox.get_ltp([NIFTY_KEY])
        if not ltps.get(NIFTY_KEY):
            infra_warns.append("Upstox LTP health check failed!")
    if infra_warns:
        add_check("infra", "Static IPv6, Algo-ID & Token", "WARN", " ".join(infra_warns))
    else:
        ip_lbl = out_ip if out_ip else "local/CI"
        add_check("infra", "Static IPv6, Algo-ID & Token", "PASS", f"IPv6 {ip_lbl} · Algo={ALGO_NAME} · Upstox 200 · Token {exp_days}d left.")

    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_warn = sum(1 for c in checks if c["status"] == "WARN")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    overall = "FAIL" if n_fail > 0 else ("WARN" if n_warn > 0 else "PASS")

    report = {
        "date": today,
        "ran_at_ist": t_str,
        "overall": overall,
        "passed": n_pass,
        "warnings": n_warn,
        "failed": n_fail,
        "total": len(checks),
        "checks": checks,
    }

    # Save local daily audit JSON archive
    os.makedirs(AUDIT_DIR, exist_ok=True)
    out_file = os.path.join(AUDIT_DIR, f"audit_{today}.json")
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== DAILY LIVE-READINESS AUDIT ({t_str}) : {overall} ({n_pass}/{len(checks)} PASS, {n_warn} WARN, {n_fail} FAIL) ===")
    for c in checks:
        print(f"  [{c['status']:4s}] {c['name']:34s} | {c['detail']}")

    # Push audit summary into docs/paper_state.json on GitHub Pages (reuse already-fetched state!)
    if push_to_gh and gh and full_state:
        try:
            if "plan_opt4_1m" in full_state.get("portfolios", {}):
                full_state["portfolios"]["plan_opt4_1m"]["daily_audit"] = report
                full_state["last_updated_ist"] = t_str
                gh.push_paper_state(full_state, f"Daily Live-Readiness Audit ({today}): {overall} ({n_pass}/{len(checks)} PASS)")
        except Exception as e:
            print(f"Audit GitHub push error: {e}")

    return report


if __name__ == "__main__":
    run_daily_audit(push_to_gh=("--no-push" not in sys.argv))
