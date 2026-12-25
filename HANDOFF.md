# HANDOFF.md — Project Status, Roadmap & Operations Runbook

**Last Updated:** 2026-12-25 IST
**Git HEAD:** `fcfce4f` (`origin/main` in `elizkotadia/nse-quant-options-lab`)
**Local Workspace:** `/Users/eliz.kotadia/.gemini/antigravity/scratch/indian_algo_backtest`
**Live Dashboard:** https://elizkotadia.github.io/nse-quant-options-lab/

---

## 1. Current Stage & Readiness Snapshot

| Stage | Scope | Status | Evidence |
|---|---|---|---|
| **Stage A** | 3-sleeve lean paper system (`Intraday FORTRESS`, `Swing Options`, `Core Equity S4 Top-8`), 12-point daily audit, GCP `algo-bot` IPv6 deployment | **COMPLETE & LIVE** | Day 1 live paper SENSEX trade closed `+₹2,139 (+1.07%)` net of exact ₹169.23 Upstox charges; Dec 25 Christmas holiday gate verified live on `algo-bot` at `09:14:30 IST`. |
| **Stage B** | Zerodha Kite Connect v3 live execution engine, daily NFO/BFO instruments mapper, wing-fill-confirmed entries, broker-side `SL` orders, race-safe exits, 50:50 collateral & open-order reconciliation, morning OAuth + GCP sync, ops alerts, 2027 NSE holiday calendar, versioned `systemd` units | **COMPLETE, DUAL-AUDITED & DEPLOYED (PAPER DEFAULT)** | **59/59 offline tests passing** (`tests/test_algo_bot_scenarios.py`), audited independently by both **OpenAI Codex** and **Claude Code** (2 rounds — all Critical/High findings fixed & regression-tested), compiled on `algo-bot`, and **`https://api.kite.trade/` verified `HTTP 200` over direct native IPv6 (`2600:1900:4000:1548::`)**. |
| **Stage B.5** | Private Mobile/Mac Web Control Panel (`control_panel.py`, `127.0.0.1:8080` behind Tailscale Serve HTTPS, ₹0/mo): 1-tap Kite morning login (`/kite/callback` + paste fallback), live monitor, single-writer `control_command.json` queue (`pause`, `resume`, `emergency_flatten`, `sync_now`), systemd start/stop/restart, audit trigger, redacted logs, CSRF/Origin/Host/PIN guards | **COMPLETE, CODEX-AUDITED & DEPLOYED** | Built by Claude Code, independently audited by **OpenAI Codex** (0 Critical/High/Medium findings), **82/82 total tests passing** (`tests/test_algo_bot_scenarios.py` + `tests/test_control_panel.py`). Needs one-time Tailscale install on `algo-bot` + phone to activate mobile HTTPS access. |
| **Stage C** | 4–6 week paper burn-in → 1-lot controlled `--live` trial → full ₹2L production | **PENDING** | Waiting for 4–6 weeks of clean paper runs (next trading day: **Monday, Dec 28, 2026**) + Zerodha F&O/DDPI/Static-IP confirmation. |

---

## 2. Exact Next Steps (In Priority Order)

1. **Confirm Zerodha Account Prerequisites (User Action + 1-Command Verify):**
   - User submitted Zerodha **F&O (`NFO` + `BFO`) + DDPI** activation on Dec 24 (~24–48h approval).
   - Confirm Zerodha Developer Console Static IP accepted `2600:1900:4000:1548::`.
   - Verify anytime via morning OAuth:
     ```bash
     .venv/bin/python kite_morning_auth.py --login-url
     # Login in browser -> copy request_token from redirect URL:
     .venv/bin/python kite_morning_auth.py --request-token <REQUEST_TOKEN> --verify
     ```
     Target output: `Profile & Segments : PASS` showing `NFO`, `BFO`, and `NRML` enabled.

2. **Optional — Enable Free Ops Alerts on `algo-bot`:**
   - Ask user preference: **Telegram Bot** (recommended — fast, reliable, free) vs **WhatsApp via CallMeBot**.
   - Add keys (`TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`, or `CALLMEBOT_PHONE` + `CALLMEBOT_APIKEY`) to `algo-bot:~/quant-bot/.env` (`chmod 600`). `ops_alerts.py` activates automatically with zero code changes.

3. **Enable Mobile Control Panel (`control_panel.py`) via Tailscale Free (3-Min One-Time Setup):**
   - Install Tailscale on your phone (iOS/Android) and on `algo-bot` (`curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up`).
   - Install `deploy/fortress-panel.service` (plus updated `deploy/fortress-live.service`, `fortress-live.timer`, `fortress-audit.timer` — still Paper Mode default!) on `algo-bot`.
   - Expose panel privately with auto-HTTPS (NEVER use `tailscale funnel`): `sudo tailscale serve --bg 8080`.
   - Set `CONTROL_PANEL_PIN=<your-pin>` in `algo-bot:~/quant-bot/.env` (`chmod 600`) to protect flatten/start/stop/restart.
   - Optional 1-tap zero-copy-paste morning login: set Zerodha Kite Redirect URL to `https://algo-bot.<your-tailnet>.ts.net/kite/callback`, then open the URL on phone Safari/Chrome → **Add to Home Screen**.

4. **Run 4–6 Week Paper Burn-In (Starting Monday, Dec 28, 2026):**
   - Watch `15:26 IST` daily 12-point audit on the dashboard (Check 11 will honestly show `WARN: PAPER MODE ONLY` until live Kite token is active, and `PASS` once live Kite reconciliation runs).
   - Verify zero unexpected `FAIL`s, zero crash gaps, clean 0-DTE Tuesday/Thursday cycles, and clean Jan 1st-Friday `Plan S4 Top-8` monthly rebalance.

5. **Pre-Stage-C Polish (Before Flipping `--live`):**
   - Optional: Reconcile live Zerodha executed tradebook charges/fills directly at EOD (currently brokerage/STT uses the exact ₹20/order + statutory fee API calculator, which matches Zerodha F&O within ~₹1/order, while live fill prices and day MTM already come directly from Zerodha Kite).
   - Run one final independent Claude + Codex sign-off right before the first 1-lot `--live` session.
   - Start Stage C with **1-lot trial sizing** first before scaling up to full ₹2,00,000 collateral + cash deployment.

---

## 3. Operations Runbook (Copy-Paste Commands)

### Run All 59 Offline Tests Locally
```bash
cd /Users/eliz.kotadia/.gemini/antigravity/scratch/indian_algo_backtest
MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python -m unittest discover -s tests -v
```

### Push Commits to GitHub (Account-Safe!)
```bash
gh auth switch --user elizkotadia \
  && git -C /Users/eliz.kotadia/.gemini/antigravity/scratch/indian_algo_backtest push origin main \
  ; gh auth switch --user hivenauttechnologies
```

### Daily Morning Zerodha Login & Secure Sync to GCP `algo-bot`
```bash
cd /Users/eliz.kotadia/.gemini/antigravity/scratch/indian_algo_backtest
.venv/bin/python kite_morning_auth.py --login-url
.venv/bin/python kite_morning_auth.py --request-token <REQUEST_TOKEN> --push-gcp --verify
```

### Deploy Updated Code to GCP `algo-bot` (Always Use `--tunnel-through-iap`)
```bash
/Users/eliz.kotadia/google-cloud-sdk/bin/gcloud compute scp --tunnel-through-iap \
  --project=project-e440cb0f-1919-4500-930 --zone=us-central1-a \
  kite_live_executor.py kite_morning_auth.py ops_alerts.py gcp_fortress_live_daemon.py daily_live_readiness_audit.py \
  algo-bot:~/quant-bot/
```

### Inspect Live Logs & Timers on GCP `algo-bot`
```bash
/Users/eliz.kotadia/google-cloud-sdk/bin/gcloud compute ssh algo-bot --tunnel-through-iap \
  --project=project-e440cb0f-1919-4500-930 --zone=us-central1-a \
  --command "systemctl --user list-timers --all; journalctl --user -u fortress-live.service -n 50 --no-pager"
```
*(Note: If services were installed system-wide instead of `--user`, drop `--user` and use `sudo journalctl -u fortress-live.service -n 50 --no-pager`.)*

### How to Enable Stage B `--live` ONLY When Ready for Stage C
1. Complete 4–6 weeks of clean paper runs and verify `kite_morning_auth.py --verify` passes (`NFO`, `BFO`, `NRML`).
2. Add `LIVE_TRADING_ENABLED=true` to `algo-bot:~/quant-bot/.env` (`chmod 600`).
3. Append `--live` to `ExecStart` in `fortress-live.service` and reload `systemd`.
4. **Emergency Kill / Revert to Paper Mode:** Remove `--live` (or set `LIVE_TRADING_ENABLED=false`) and restart service; manually flatten any open F&O position + cancel open SL orders directly in Zerodha Kite web/app.

---

## 4. Known Untracked Local Research Artifacts

These 4 local research files are intentionally untracked (do not accidentally commit them unless requested):
- `data/bg_options_discovery_report.json`
- `data/round3_equity_options_discovery.json`
- `data/sebi_fortress_reaudit.json`
- `test_combined_cagr_boost.py`
