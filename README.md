# FORTRESS-SEBI — Indian NSE/BSE Programmatic Trading System (₹2L)

**Live Dashboard:** https://elizkotadia.github.io/nse-quant-options-lab/

Zero-cost (`₹0/mo`), 100% wing-hedged programmatic trading & live paper-trading platform built for Indian NSE/BSE markets (**₹2,00,000 capital**, Zero MTF, SEBI 50:50 collateral model, SEBI Apr 2026 OTR compliant).

> **For AI Agents & Contributors:** Read [AGENTS.md](AGENTS.md) (architecture, strict safety invariants, rejected strategies) and [HANDOFF.md](HANDOFF.md) (live status, exact next steps, and operations runbook) before making changes.

---

## 3-Sleeve Production Architecture

1. **Intraday Options — `FORTRESS-SEBI` (`plan_opt4_1m`, Zero Overnight Risk):**
   - `09:20` NIFTY & SENSEX 0-DTE Hedged ATM Straddles (`35%` per-leg SL → `15:15` exit; delayed to `10:30` on RBI MPC days; skipped on Budget/Shock days).
   - `13:00` SENSEX 0-DTE ±400pt Hedged Hero-Zero (`300%` tail SL → `15:15` exit).
   - `12:45–14:30` NIFTY & SENSEX 0-DTE Positive-Skew PM Breakout Option Buyer (`35%` SL / `180%` TP).
2. **Swing Options (`plan_swing`, 1–2 Hedged Spreads/Month):**
   - `NIFTY VIX-Crush` (+8% 3d VIX surge & EMA10 > EMA50) + `BANKNIFTY PutWall` (>10D High & VIX ≥ 14.5), both `60%` early profit-take / `2× credit` hard SL.
3. **Core Equity (`plan_s4`, 65/20/15 Momentum + Gold + Cash):**
   - `Top-8 (Exit > 16)` NSE momentum equity basket (1st-Friday monthly rebalance, real ₹35.40/ISIN Zerodha pledge fees) + GoldBees + Cash; daily EOD MTM over native IPv6.

---

## Infrastructure (`₹0/month` Native IPv6 Stack)

- **Compute:** GCP Always-Free `e2-micro` VM (`algo-bot`, permanent static IPv6, `systemd` timers at `09:14` & `15:26 IST`).
- **Market Data:** Upstox Read-Only Analytics API over direct native IPv6 (quotes, option chains, 1m candles, holiday calendar, NRML margin & brokerage).
- **Live Execution (Stage B — Double-Guarded, Paper Mode Default):** Zerodha Kite Connect Personal API (`₹0/mo`) over direct native IPv6 (`kite_live_executor.py` + `kite_morning_auth.py`).
- **Monitoring & Dashboard:** 12-point automated `15:26 IST` daily readiness audit (`daily_live_readiness_audit.py`), optional Telegram/WhatsApp alerts (`ops_alerts.py`), and minimalist Light Mode GitHub Pages dashboard (`docs/index.html`).

---

## Quick Commands

```bash
# Run all 59 offline scenario & Stage B fault-injection tests (<3s, zero network)
MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python -m unittest discover -s tests -v

# Morning Zerodha OAuth & pre-market readiness verification
.venv/bin/python kite_morning_auth.py --login-url
.venv/bin/python kite_morning_auth.py --request-token <REQUEST_TOKEN> --verify

# Run 12-point daily readiness audit locally (no GitHub push)
.venv/bin/python daily_live_readiness_audit.py --no-push
```
