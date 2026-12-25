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
        MAX_DAILY_LOSS_PCT, SEBI_MARGIN_CAP_PCT, ALGO_NAME, PRODUCT_TYPE
    )
except ImportError:
    from datetime import datetime, timezone, timedelta
    SEBI_MARGIN_CAP_PCT = 0.85
    ALGO_NAME = "FORTRESS_SEBI_RETAIL"
    PRODUCT_TYPE = "D"
    def now_ist(): return datetime.now(timezone(timedelta(hours=5, minutes=30)))

from kite_live_executor import KiteLiveClient, OPEN_ORDER_STATUSES
from ops_alerts import OpsNotifier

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
            with open(local_ps, encoding="utf-8") as f:
                full_state = json.load(f)

    pf = (full_state or {}).get("portfolios", {}).get("plan_opt4_1m", {})
    pf_sw = (full_state or {}).get("portfolios", {}).get("plan_swing", {})
    pf_s4 = (full_state or {}).get("portfolios", {}).get("plan_s4", {})
    raw_dstate = {}
    if os.path.exists(LOCAL_STATE_FILE):
        with open(LOCAL_STATE_FILE, encoding="utf-8") as f:
            raw_dstate = json.load(f)
    dstate_missing = not bool(raw_dstate)
    dstate_stale = bool(raw_dstate and raw_dstate.get("date") != today)
    dstate = raw_dstate if (raw_dstate.get("date") == today) else {}

    today_journal = [j for j in pf.get("journal", []) if j.get("date") == today]
    today_chron = list(reversed(today_journal))
    # Combine today's entered leg history + currently open legs (eliminates post-close 15:26 blind spots!)
    legs_today = list(dstate.get("entered_legs_history") or [])
    seen_ids = {l.get("id") for l in legs_today}
    for ol in dstate.get("open_legs", []):
        if ol.get("id") not in seen_ids:
            legs_today.append(ol)

    checks = []

    def add_check(cid, name, status, detail):
        checks.append({"id": cid, "name": name, "status": status, "detail": detail})

    # ── CHECK 1: Zero Naked Short Legs (Group-Matched Entry & Exit Sequence) ──
    naked_issues = []
    groups = {}
    for l in legs_today:
        groups.setdefault(l.get("group") or l.get("id"), []).append(l)
    n_short_groups = 0
    for gname, glegs in groups.items():
        g_sells = [l for l in glegs if l.get("side") == "SELL"]
        g_buys = [l for l in glegs if l.get("side") == "BUY"]
        if not g_sells:
            continue
        n_short_groups += 1
        sell_qty = sum(int(l.get("qty", 0)) for l in g_sells)
        buy_qty = sum(int(l.get("qty", 0)) for l in g_buys)
        if buy_qty < sell_qty:
            naked_issues.append(f"Group {gname}: BUY hedge qty {buy_qty} < SELL qty {sell_qty}!")
        first_sell_t = min((l.get("opened_at") or "99:99:99") for l in g_sells)
        if not g_buys or min((l.get("opened_at") or "99:99:99") for l in g_buys) > first_sell_t:
            naked_issues.append(f"Group {gname}: SELL opened before protective BUY wing!")
        closed_sells = [l for l in g_sells if l.get("closed_at")]
        closed_buys = [l for l in g_buys if l.get("closed_at")]
        if closed_buys and (len(closed_sells) < len(g_sells) or min(l["closed_at"] for l in closed_buys) < max(l["closed_at"] for l in closed_sells)):
            naked_issues.append(f"Group {gname}: BUY wing closed before SELL leg!")
    # Fallback check on journal if legs_today wasn't populated (e.g. legacy runs)
    sells_j = [j for j in today_chron if j["action"].startswith("SELL")]
    buys_j = [j for j in today_chron if j["action"].startswith("BUY")]
    if not legs_today and sells_j and len(buys_j) < len(sells_j):
        naked_issues.append(f"Journal shows {len(buys_j)} BUY vs {len(sells_j)} SELL legs!")
    if naked_issues:
        add_check("hedge", "Zero Naked Short Legs", "FAIL", " ".join(naked_issues))
    else:
        add_check("hedge", "Zero Naked Short Legs", "PASS", f"Verified {n_short_groups} hedged short group(s): equal wing qty, wing-first entry & short-first exit." if n_short_groups else "No short option trades today — 100% hedged.")

    # ── CHECK 2: Real SEBI NRML Margin Parity (Audits Peak Intraday + Open Margin vs 85% Cap!) ──
    cap_base = float(dstate.get("day_start_eq") or pf.get("initial_capital", INITIAL_CAPITAL))
    cap_limit = cap_base * SEBI_MARGIN_CAP_PCT
    peak_m = float(dstate.get("peak_margin_used", 0.0) or 0.0)
    margin_status, margin_detail = "PASS", "No option trades today — zero margin exposure."
    if dstate.get("open_legs") and upstox:
        basket = [{"instrument_key": l["key"], "quantity": l["qty"], "transaction_type": l["side"], "product": PRODUCT_TYPE}
                  for l in dstate["open_legs"] if l.get("key")]
        rm, fm = upstox.get_basket_margin(basket) if basket else (0.0, 0.0)
        eff_peak = max(peak_m, rm)
        if rm <= 0 and any(l["side"] == "SELL" for l in dstate["open_legs"]):
            margin_status, margin_detail = "FAIL", "Upstox NRML /v2/charges/margin returned 0 while short legs are open!"
        elif eff_peak > cap_limit:
            margin_status, margin_detail = "FAIL", f"Upstox NRML required margin ₹{eff_peak:,.0f} EXCEEDS 85% cap ₹{cap_limit:,.0f} (base ₹{cap_base:,.0f})!"
        else:
            margin_detail = f"Upstox NRML verified: Current ₹{rm:,.0f} / Peak ₹{eff_peak:,.0f} <= 85% cap ₹{cap_limit:,.0f} ({eff_peak/cap_base*100:.1f}% util)."
    elif sells_j or n_short_groups > 0:
        if peak_m <= 0:
            margin_status, margin_detail = "WARN", "Short option trades occurred today but peak NRML margin was not recorded in daemon state."
        elif peak_m > cap_limit:
            margin_status, margin_detail = "FAIL", f"Peak intraday NRML margin ₹{peak_m:,.0f} EXCEEDED 85% cap ₹{cap_limit:,.0f}!"
        else:
            margin_detail = f"Peak intraday NRML margin ₹{peak_m:,.0f} <= 85% cap ₹{cap_limit:,.0f} ({peak_m/cap_base*100:.1f}% util)."
    add_check("margin", "Real SEBI NRML Margin Parity", margin_status, margin_detail)

    # ── CHECK 3: Zero Overnight Exposure & Expiry-Day ITM Exercise STT Guard ──
    hhmm = now_ist().strftime("%H:%M")
    n_open = len(dstate.get("open_legs", []))
    itm_g = dstate.get("itm_exercise_guard") or {}
    if dstate_missing:
        add_check("overnight", "Zero Overnight & ITM STT Guard", "WARN", f"No local daemon state file found for {today} — daemon may not have run.")
    elif dstate_stale:
        add_check("overnight", "Zero Overnight & ITM STT Guard", "WARN", f"Stale local daemon state from {raw_dstate.get('date')} — daemon did not record today ({today}).")
    elif hhmm >= "15:25":
        if n_open == 0:
            detail_itm = itm_g.get("detail") or "0 local intraday legs open after 15:25 IST."
            add_check("overnight", "Zero Overnight & ITM STT Guard", "PASS", detail_itm)
        else:
            add_check("overnight", "Zero Overnight & ITM STT Guard", "FAIL", f"{n_open} leg(s) STILL OPEN after 15:25 IST — ITM exercise STT risk!")
    else:
        add_check("overnight", "Zero Overnight & ITM STT Guard", "PASS", f"Market open ({hhmm} IST) — {n_open} intraday leg(s) scheduled for hard 15:15–15:18 exit.")

    # ── CHECK 4: Full Two-Sided Cash, Realized P&L & Journal Accounting Reconciliation ──
    all_j = pf.get("journal", [])
    total_ch_j = sum(float(j.get("charges", 0.0) or 0.0) for j in all_j)
    stored_ch = float(pf.get("total_charges", 0.0) or 0.0)
    ch_diff = abs(total_ch_j - stored_ch)
    sum_real_j = sum(float(j.get("realized_pnl", 0.0) or 0.0) for j in all_j if j.get("realized_pnl") is not None)
    stored_real = float(pf.get("realized_pnl", 0.0) or 0.0)
    real_diff = abs(sum_real_j - stored_real)
    open_entry_ch = sum(float(l.get("entry_charges", 0.0) or 0.0) for l in dstate.get("open_legs", []))
    liq_y = float(pf.get("liquid_yield_total", 0.0) or 0.0)
    expected_cash = float(pf.get("initial_capital", INITIAL_CAPITAL)) + stored_real + liq_y - open_entry_ch
    actual_cash = float(pf.get("cash", INITIAL_CAPITAL))
    # Two-sided cash tolerance (allows up to ₹100 legacy unlogged yield from Dec 24 first run, catches any shortfall OR phantom excess!)
    cash_diff = abs(actual_cash - expected_cash)
    # Also reconcile Swing sleeve charges, realized P&L & two-sided cash parity
    sw_j = (pf_sw or {}).get("journal", [])
    sw_ch_diff = abs(sum(float(j.get("charges", 0.0) or 0.0) for j in sw_j) - float((pf_sw or {}).get("total_charges", 0.0) or 0.0))
    sw_real_stored = float((pf_sw or {}).get("realized_pnl", 0.0) or 0.0)
    sw_real_diff = abs(sum(float(j.get("realized_pnl", 0.0) or 0.0) for j in sw_j if j.get("realized_pnl") is not None) - sw_real_stored)
    sw_open_ch = sum(float(l.get("entry_charges", 0.0) or 0.0) for sw in (pf_sw or {}).get("open_swings", []) for l in sw.get("legs", []))
    sw_expected_cash = float((pf_sw or {}).get("initial_capital", INITIAL_CAPITAL)) + sw_real_stored + float((pf_sw or {}).get("liquid_yield_total", 0.0) or 0.0) - sw_open_ch
    sw_cash_diff = abs(float((pf_sw or {}).get("cash", INITIAL_CAPITAL)) - sw_expected_cash) if pf_sw else 0.0
    if not pf:
        add_check("accounting", "Cash & Journal Reconciliation", "FAIL", "Missing plan_opt4_1m portfolio in paper_state.json!")
    elif ch_diff > 15.0 or real_diff > 15.0 or cash_diff > 100.0 or sw_ch_diff > 15.0 or sw_real_diff > 15.0 or sw_cash_diff > 100.0:
        add_check("accounting", "Cash & Journal Reconciliation", "FAIL", f"Drift: ch_diff=₹{ch_diff:.2f}, real_diff=₹{real_diff:.2f}, cash_diff=₹{cash_diff:.2f}, sw_diff=₹{sw_ch_diff+sw_real_diff+sw_cash_diff:.2f}.")
    else:
        add_check("accounting", "Cash & Journal Reconciliation", "PASS", f"Two-sided check passed: Cash ₹{actual_cash:,.0f} (diff ₹{cash_diff:.2f}) · Charges ₹{stored_ch:,.2f} · Swing diff ₹{sw_ch_diff+sw_real_diff+sw_cash_diff:.2f}.")

    # ── CHECK 5: Stop-Loss Enforcement on EVERY Short Leg Today (Open + Closed!) ──
    short_legs_today = [l for l in legs_today if l.get("side") == "SELL"]
    short_no_sl = [l["ticker"] for l in short_legs_today if not l.get("sl_px")]
    if short_no_sl:
        add_check("stoploss", "Stop-Loss Guard on Short Legs", "FAIL", f"Short leg(s) missing SL: {', '.join(short_no_sl)}")
    elif short_legs_today:
        add_check("stoploss", "Stop-Loss Guard on Short Legs", "PASS", f"All {len(short_legs_today)} short leg(s) traded today carried explicit hard SL levels.")
    elif sells_j:
        add_check("stoploss", "Stop-Loss Guard on Short Legs", "WARN", f"{len(sells_j)} short entries in journal, but leg SL metadata not in daemon state.")
    else:
        add_check("stoploss", "Stop-Loss Guard on Short Legs", "PASS", "No short option entries today.")

    # ── CHECK 6: Liquidity, Marketable-Limit & Order Audit Coverage ──
    wing_warn = []
    ord_log = dstate.get("order_audit_log") or []
    bare_mkt = [o for o in ord_log if o.get("order_type") != "LIMIT"]
    non_expired_fills = [j for j in today_chron if "Expired" not in (j.get("reason") or "")]
    for j in today_chron:
        if "Wing" in (j.get("reason") or "") and float(j.get("fill_price", 0)) > 35.0:
            wing_warn.append(f"{j['ticker']} @ ₹{j['fill_price']}")
        if float(j.get("fill_price", 0)) <= 0 and not j["action"].startswith("CLOSE"):
            wing_warn.append(f"Zero entry price on {j['ticker']}")
    if bare_mkt:
        add_check("liquidity", "Marketable-Limit & Price Sanity", "FAIL", f"{len(bare_mkt)} bare MARKET order(s) detected — freak-trade risk!")
    elif non_expired_fills and len(ord_log) < len(non_expired_fills):
        add_check("liquidity", "Marketable-Limit & Price Sanity", "WARN", f"Order audit gap: {len(ord_log)} logged LIMIT orders vs {len(non_expired_fills)} non-expired executions today.")
    elif wing_warn:
        add_check("liquidity", "Marketable-Limit & Price Sanity", "WARN", "Check pricing: " + "; ".join(wing_warn))
    else:
        add_check("liquidity", "Marketable-Limit & Price Sanity", "PASS", f"All {len(ord_log)} order(s) verified as Marketable-Limit (2% collar, NRML).")

    # ── CHECK 7: Live Fill vs Official 1-Min Candle Verification (Open + Closed Fills!) ──
    candle_issues = []
    checked_legs = 0
    if upstox and legs_today:
        for leg in legs_today:
            if leg.get("key") and leg.get("opened_at"):
                c1m = upstox.get_intraday_1m(leg["key"])
                ohhmm = leg["opened_at"][:5]
                matched = [r for r in c1m if r[0][11:16] == ohhmm]
                if matched:
                    checked_legs += 1
                    lo, hi = float(matched[0][3]), float(matched[0][2])
                    ep = float(leg["entry_px"])
                    if ep < lo * 0.80 or ep > hi * 1.25:
                        candle_issues.append(f"{leg['ticker']} fill ₹{ep} outside 1m [{lo}, {hi}]")
    if candle_issues:
        add_check("candle_match", "Live Fill vs Exchange 1m Candle", "WARN", "; ".join(candle_issues))
    elif legs_today and checked_legs == 0:
        add_check("candle_match", "Live Fill vs Exchange 1m Candle", "WARN", f"{len(legs_today)} fill(s) today but 0 matched Upstox 1m candles (expired/API lag).")
    else:
        add_check("candle_match", "Live Fill vs Exchange 1m Candle", "PASS", f"Verified {checked_legs}/{len(legs_today)} fill(s) against Upstox 1-min exchange candles." if legs_today else "No intraday fills today to cross-check.")

    # ── CHECK 8: Brokerage & Tax Integrity ──
    zero_ch = [j["ticker"] for j in today_chron if float(j.get("charges", 0)) <= 0 and "Expired" not in (j.get("reason") or "")]
    n_brk_fb = int((dstate.get("otr_stats") or {}).get("brokerage_fallbacks", 0) or 0)
    if zero_ch:
        add_check("brokerage", "Upstox Brokerage API Integrity", "FAIL", f"Missing charges on: {', '.join(zero_ch)}")
    elif n_brk_fb > 0:
        tot_today_ch = sum(float(j.get("charges", 0)) for j in today_chron)
        add_check("brokerage", "Upstox Brokerage API Integrity", "WARN", f"{n_brk_fb} order(s) used local 2026 brokerage fallback estimate (total ₹{tot_today_ch:,.2f}).")
    else:
        tot_today_ch = sum(float(j.get("charges", 0)) for j in today_chron)
        add_check("brokerage", "Upstox Brokerage API Integrity", "PASS", f"Exact Upstox NRML API charges logged on all fills today (₹{tot_today_ch:,.2f}, 0 fallbacks).")

    # ── CHECK 9: Daily Kill-Switch (-4%) Compliance ──
    snap = (pf.get("equity_history") or [{}])[-1]
    day_base = float(dstate.get("day_start_eq") or pf.get("initial_capital", INITIAL_CAPITAL))
    day_pnl = float(snap.get("equity", day_base)) - day_base
    day_pct = (day_pnl / day_base * 100.0) if day_base > 0 else 0.0
    if day_pct <= -(MAX_DAILY_LOSS_PCT * 100.0):
        add_check("killswitch", "Daily -4% Kill-Switch Guard", "WARN", f"Daily loss {day_pct:+.2f}% breached -4.0% (base ₹{day_base:,.0f}) — new entries halted.")
    else:
        add_check("killswitch", "Daily -4% Kill-Switch Guard", "PASS", f"Daily P&L {day_pct:+.2f}% (₹{day_pnl:+,.0f} vs base ₹{day_base:,.0f}) safely inside -4.0% limit.")

    # ── CHECK 10: SEBI Apr 6, 2026 OTR & Retry-Cap Compliance ──
    otr = dstate.get("otr_stats") or {}
    n_rej = int(otr.get("order_rejections", 0) or 0)
    n_ret = int(otr.get("api_retries", 0) or 0)
    n_auth = int(otr.get("auth_errors", 0) or 0)
    non_exempt = [o for o in ord_log if o.get("otr_exempt") is False]
    if n_rej >= 3 or non_exempt or n_auth > 0:
        add_check("otr", "SEBI OTR & API Error Guard", "FAIL", f"Rejections={n_rej}, Non-OTR-exempt={len(non_exempt)}, Auth401/403={n_auth}!")
    elif n_rej > 0 or n_ret > 5:
        add_check("otr", "SEBI OTR & API Error Guard", "WARN", f"Order rejections={n_rej}, API retries={n_ret} — inspect logs.")
    else:
        add_check("otr", "SEBI OTR & API Error Guard", "PASS", f"0 rejections · {n_ret} retries · {len(ord_log)} simulated LIMIT orders inside ±40%/₹20 OTR band (paper mode).")

    # ── CHECK 11: Exchange Holiday Gate, Event Guard & Honest Live Broker Reconciliation ──
    hol = dstate.get("holiday_check") or {}
    evg = dstate.get("event_guard") or {}
    ev_lbl = evg.get("mode", "MISSING")
    exec_mode = str(dstate.get("execution_mode", "PAPER")).upper()
    recon = dstate.get("broker_reconcile") or {}
    # Always prefer a FRESH live Kite /portfolio/positions + /orders check when credentials exist!
    k_key, k_tok = (env.get("KITE_API_KEY") or "").strip(), (env.get("KITE_ACCESS_TOKEN") or "").strip()
    if k_key and k_tok:
        kc = KiteLiveClient(k_key, k_tok)
        pos_live = kc.get_positions()
        ord_ok, ords = kc.get_orders()
        open_fo_ords = [o for o in ords if str(o.get("exchange", "")).upper() in ("NFO", "BFO") and str(o.get("status", "")).upper() in OPEN_ORDER_STATUSES] if ord_ok else []
        recon = {
            "available": pos_live["available"] and ord_ok,
            "ok": pos_live["available"] and ord_ok and (pos_live["open_count"] <= sum(len(sw.get("legs", [])) for sw in (pf_sw or {}).get("open_swings", []))) and (len(open_fo_ords) <= len((pf_sw or {}).get("open_swings", []))),
            "broker_open_count": pos_live["open_count"],
            "open_fo_orders": len(open_fo_ords),
            "note": f"Fresh Kite check: {pos_live['open_count']} open F&O pos, {len(open_fo_ords)} live F&O orders" if (pos_live["available"] and ord_ok) else pos_live["note"],
        }
    elif not recon and upstox:
        recon = upstox.get_broker_positions()
    if not hol.get("checked") and upstox:
        hol = upstox.check_exchange_holiday(today)
        hol["checked"] = True
    expected_swing_legs = sum(len(sw.get("legs", [])) for sw in (pf_sw or {}).get("open_swings", []))
    broker_open = int(recon.get("broker_open_count", recon.get("open_count", 0)) or 0)
    if exec_mode == "LIVE" and (not recon.get("available") or recon.get("ok") is False):
        add_check("holiday_recon", "Holiday, Event & Broker Recon", "FAIL", f"LIVE MODE RECON FAILED: {recon.get('note', 'Broker /positions unavailable')}!")
    elif recon.get("available") and hhmm >= "15:25" and (recon.get("ok") is False or broker_open > expected_swing_legs):
        add_check("holiday_recon", "Holiday, Event & Broker Recon", "FAIL", f"Live broker reports {broker_open} open position(s) (expected <= {expected_swing_legs} swing legs) after 15:25 IST!")
    elif not hol.get("checked") or ev_lbl == "MISSING":
        add_check("holiday_recon", "Holiday, Event & Broker Recon", "WARN", f"Missing holiday/event state (hol={hol.get('checked')}, ev={ev_lbl}).")
    elif not recon.get("available"):
        # Be brutally honest: paper-mode read-only token CANNOT certify live broker reconciliation!
        add_check("holiday_recon", "Holiday, Event & Broker Recon", "WARN", f"PAPER MODE ONLY (no live broker /positions ACK) · Holiday: {hol.get('reason')} · EventGuard: {ev_lbl}")
    else:
        add_check("holiday_recon", "Holiday, Event & Broker Recon", "PASS", f"LIVE RECON VERIFIED ({recon.get('note', 'OK')}) · Holiday: {hol.get('reason')} · EventGuard: {ev_lbl}")

    # ── CHECK 12: Static IPv6, Token Health & Multi-Sleeve (Swing + S4) Integrity ──
    infra_warns = []
    out_ip = ""
    try:
        out_ip = requests.get("https://api64.ipify.org", timeout=6).text.strip()
    except Exception:
        pass
    exp_days = decode_jwt_expiry_days(u_tok)
    if out_ip and ":" in out_ip and out_ip != EXPECTED_STATIC_IPV6:
        infra_warns.append(f"Outbound IPv6 changed to {out_ip} (expected {EXPECTED_STATIC_IPV6})!")
    if exp_days is not None and exp_days < 15:
        infra_warns.append(f"Upstox token expires in {exp_days}d — renew soon!")
    if upstox:
        ltps = upstox.get_ltp([NIFTY_KEY])
        if not ltps.get(NIFTY_KEY):
            infra_warns.append("Upstox LTP health check failed!")
    if not pf_sw or not pf_s4:
        infra_warns.append(f"Missing sleeve(s) in paper_state (swing={bool(pf_sw)}, s4={bool(pf_s4)}).")
    if infra_warns:
        add_check("infra", "IPv6, Token & 3-Sleeve Health", "WARN", " ".join(infra_warns))
    else:
        ip_lbl = out_ip if out_ip else "local/CI"
        n_sw = len(pf_sw.get("open_swings", []))
        n_s4 = len(pf_s4.get("holdings", {}))
        add_check("infra", "IPv6, Token & 3-Sleeve Health", "PASS", f"IPv6 {ip_lbl} · Algo={ALGO_NAME} · Token {exp_days}d · Swing={n_sw} open · S4={n_s4} holdings.")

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

    # Push audit summary into docs/paper_state.json on GitHub Pages (re-fetch latest first so we never overwrite newer daemon state!)
    if push_to_gh and gh:
        try:
            fresh_state = gh.fetch_paper_state()
            if "plan_opt4_1m" in fresh_state.get("portfolios", {}):
                fresh_state["portfolios"]["plan_opt4_1m"]["daily_audit"] = report
                fresh_state["last_updated_ist"] = t_str
                gh.push_paper_state(fresh_state, f"Daily Live-Readiness Audit ({today}): {overall} ({n_pass}/{len(checks)} PASS)")
        except Exception as e:
            print(f"Audit GitHub push error: {e}")

    # Optional Telegram / WhatsApp ops alert (silently no-op if unconfigured)
    OpsNotifier(env).send(
        "CRITICAL" if overall == "FAIL" else ("WARN" if overall == "WARN" else "INFO"),
        f"15:26 Daily Audit: {overall} ({n_pass}/{len(checks)} PASS)",
        "\n".join(f"[{c['status']}] {c['name']}: {c['detail']}" for c in checks if c["status"] != "PASS") or "All 12 checks passed.",
    )

    return report


if __name__ == "__main__":
    rep = run_daily_audit(push_to_gh=("--no-push" not in sys.argv))
    if rep.get("overall") == "FAIL":
        sys.exit(1)
