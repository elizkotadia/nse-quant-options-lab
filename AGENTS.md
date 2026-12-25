# AGENTS.md — Operating Guide for AI Coding Agents

Read this file **first** alongside [HANDOFF.md](HANDOFF.md) before modifying code, running deployments, or proposing strategy changes in this repository.

---

## 1. Mission & Capital Architecture

This repository implements **FORTRESS-SEBI**, a ₹0/month programmatic Indian NSE/BSE trading system designed for **₹2,00,000 total capital**:

- **Zero MTF, Zero Naked Options, Zero Paid Infrastructure.**
- **SEBI 50:50 Collateral Model (Zerodha):**
  - **₹1,00,000 Equity Sleeve (`plan_s4`)** — `Core Equity S4 (65/20/15)` Top-8 (`Exit > 16`) NSE momentum stocks + GoldBees + Cash, pledged at Zerodha (₹35.40/ISIN one-time pledge fee, ₹0 unpledge, 0% interest under 50:50 rule).
  - **₹1,00,000 Cash + Liquid Collateral** — ~₹20k unpledged cash + ~₹80k pledged `LIQUIDCASE`, powering 100% wing-hedged index options.
- **3 Active Production Sleeves (Dashboard: `https://elizkotadia.github.io/nse-quant-options-lab/`):**
  1. **`plan_opt4_1m` — Intraday Options (FORTRESS-SEBI, Zero Overnight):**
     - `09:20` NIFTY & SENSEX 0-DTE Hedged ATM Straddles (`35%` per-leg SL → `15:15` exit; delayed to `10:30` on RBI MPC days; skipped on Budget/Shock days).
     - `13:00` SENSEX 0-DTE ±400pt Hedged Hero-Zero (`300%` tail SL → `15:15` exit).
     - `12:45–14:30` NIFTY & SENSEX 0-DTE Positive-Skew PM Breakout Option Buyer (`35%` SL / `180%` TP).
  2. **`plan_swing` — Swing Options (1–2 hedged spreads/month):**
     - `NIFTY VIX-Crush` (+8% 3-day VIX surge & EMA10 > EMA50, 1.0σ Bull Put Spread, `60%` TP / `2× credit` SL).
     - `BANKNIFTY PutWall` (Close > 10D completed high & VIX ≥ 14.5, Max Put-OI Bull Put Spread, `60%` TP / `2× credit` SL).
  3. **`plan_s4` — Core Equity (S4 65/20/15, Top-8 `Exit > 16`):**
     - Monthly rebalance on 1st trading Friday (`update-data.yml`), daily EOD MTM over native IPv6 via Upstox (`nse_eq_keys.json`).

---

## 2. File Map (Production vs Legacy/Research)

### Active Production Files (Touch Carefully — Always Test!)
| File | Role |
|---|---|
| `gcp_fortress_live_daemon.py` | Main Mon–Fri `09:14–15:25 IST` trading daemon (Paper default; double-guarded `--live` Stage B). Runs on GCP `algo-bot` over native IPv6. |
| `kite_live_executor.py` | Stage B Zerodha Kite Connect v3 execution engine: daily NFO/BFO instruments mapper, idempotent orders, wing-fill-confirmed hedged entries, broker-side `SL` limit orders, delta fill accounting, race-safe exits, 50:50 margin & open-order reconciliation. |
| `kite_morning_auth.py` | Daily SEBI-required morning Zerodha OAuth login helper (`--login-url`, `--request-token <TOK> --push-gcp`, `--verify`). |
| `control_panel.py` | Stage B.5 private loopback (`127.0.0.1:8080`) Minimalist Light Mode web control panel for mobile/Mac (behind Tailscale Serve HTTPS): daily Kite auth (`/kite/callback` + paste fallback), live monitor, pause/resume/flatten/sync via atomic `control_command.json`, systemd controls, audit trigger, redacted log tail. |
| `ops_alerts.py` | Zero-dependency optional Telegram & CallMeBot WhatsApp operational notifier with secret redaction. |
| `daily_live_readiness_audit.py` | Automated 12-point `15:26 IST` daily audit scorecard (publishes into `docs/paper_state.json` and exits non-zero on `FAIL`). |
| `paper_trader.py` | Monthly `Plan S4` Top-8 equity rebalance & signal engine (runs via GitHub Actions). |
| `update_github_pages.py` / `build_gh_pages.py` | Refreshes `docs/data.json`, `docs/data.js`, `docs/paper_state.json`, `docs/paper_state.js`. |
| `docs/index.html` | Minimalist **Light Mode** GitHub Pages live dashboard (3 clean sleeves). |
| `nse_eq_keys.json` | NSE equity symbol → Upstox `NSE_EQ|ISIN` mapping for native IPv6 EOD MTM. |
| `deploy/*.service`, `deploy/*.timer` | Version-controlled `systemd` units for `algo-bot` (`Asia/Kolkata` timezone, `RestartPreventExitStatus=78`, Paper Mode default, plus `fortress-panel.service`). |
| `tests/test_algo_bot_scenarios.py`, `tests/test_control_panel.py` | **82 automated offline scenario, Stage B & control-panel tests** (runs in ~3s, zero external calls). |
| `.github/workflows/ci-tests.yml` | CI test runner on push/PR. |
| `.github/workflows/update-data.yml` | Monthly 1st-Friday Plan S4 equity rebalance workflow (explicit weekday check; avoids POSIX cron OR bug). |

### Legacy / Research Files (Do NOT Use for Live Execution)
- `live_1m_options_bot.py` and `execute_upstox.py` — legacy Stage 0 scripts; `--live` is **hard-blocked** (raises/exits non-zero).
- `kite_readonly_check.py` — standalone read-only Kite diagnostic helper.
- `lab_*.py`, `hunt_*.py`, `backtest_engine.py`, `option_chain_*.py`, `intraday_1m_*.py` — historical backtesting & research labs.

---

## 3. Infrastructure & Architecture Facts

- **Compute (₹0/mo):** GCP Always-Free VM `algo-bot` (`e2-micro`, Ubuntu 24.04, IST clock, project `project-e440cb0f-1919-4500-930`, zone `us-central1-a`).
- **Networking (Pure Native IPv6):**
  - `algo-bot` has **0 external IPv4** and **1 permanent static IPv6: `2600:1900:4000:1548::`**.
  - Both **Upstox API** (`api.upstox.com`) and **Zerodha Kite Connect API** (`api.kite.trade`) support native IPv6 (`HTTP 200` verified directly from `algo-bot`). **Broker APIs NEVER touch NAT64.**
  - `api.github.com` is IPv4-only, so `GitHubNAT64Publisher` in `gcp_fortress_live_daemon.py` routes ONLY `api.github.com` over RFC 6052 NAT64 with full TLS/SNI verification and atomic `0600` `.gh_curl_hdr`.
  - SSH/SCP from Mac to `algo-bot` **requires `--tunnel-through-iap`** (because there is no external IPv4).
- **Broker Split (₹0/mo):**
  - **Upstox** (`UPSTOX_ANALYTICS_TOKEN`, read-only): Live quotes, option chains, 1m candles, holiday calendar, NRML margin & brokerage APIs.
  - **Zerodha Kite Connect Personal** (`KITE_API_KEY`, `KITE_API_SECRET`, daily `KITE_ACCESS_TOKEN`): Live order placement, margins, holdings, positions, daily NFO/BFO instruments CSV.
- **Python Env:** Local Mac uses `.venv/bin/python`; GCP VM uses `~/quant-bot/.venv/bin/python`.

---

## 4. Non-Negotiable Safety & Operational Rules

1. **Paper Mode Default & Double-Guarded Live Opt-In:**
   - Never enable `--live` by default in `deploy/fortress-live.service` or `gcp_fortress_live_daemon.py`.
   - Live mode MUST require BOTH `--live` CLI flag AND `LIVE_TRADING_ENABLED=true` in `.env` AND verified same-day Kite token (`KITE_TOKEN_DATE == today`) AND `NFO`/`BFO`/`NRML` enabled in `/user/profile`.
2. **Sacred Options Risk Invariants (Never Violate):**
   - **Zero naked shorts:** Both CE and PE protective wings MUST fill `COMPLETE` + `all_terminal` BEFORE any short order is sent.
   - **Short-first exits:** Never close a protective BUY wing while its paired SELL short is open or ambiguous/non-terminal (`wing_locked_ambiguous_short` / `ambiguous_short_locked`).
   - **Exchange-held SL on every live short:** Immediately place a Zerodha `NRML` `SL` limit order (`price > trigger_price`, inside SEBI `±40% / ₹20` OTR band). Route every SL placement/re-placement through `apply_sl_placement_result()`.
   - **Zero duplicate orders & zero reverse positions:** Never blindly retry `POST /orders/regular` on 5xx/timeout; never retry `400/401/403/422`; track cumulative fills per order ID (`sl_accounted_qty`); resolve `pending_exit_order_ids` before placing `C{n+1}`; use unique monotonic exit tags.
   - **Product parity:** Use `PRODUCT_TYPE = "D"` (Upstox) / `product = "NRML"` (Kite) everywhere — avoids ₹59/leg MIS RMS auto-square-off fees.
   - **Hard 15:15 IST intraday exit** (15:18 ITM long STT guard) and **SEBI 2026 freeze limits** (`NIFTY 1755`, `BANKNIFTY 600`, `SENSEX 1000`).
   - **Unified `-4%` daily kill-switch:** Keep `day_start_eq` (local cash base) strictly separate from `broker_day_start_eq` (Kite net margin) — never subtract broker net from local cash.
   - **Crash-safe state:** Always use `atomic_write_json()`, persist legs incrementally on fill, prefer local backup on timestamp tie (`lb_ts >= gh_ts`), and strip private Kite order metadata before publishing to public GitHub Pages.
3. **Security & Secrets Hygiene:**
   - **NEVER** print, log, echo, or commit `.env`, `.gh_curl_hdr`, `UPSTOX_*`, `KITE_API_SECRET`, `KITE_ACCESS_TOKEN`, `GH_TOKEN`, Telegram/WhatsApp keys, or client personal details.
   - Always create `.env` and `.gh_curl_hdr` atomically with `0o600` permissions.
4. **GitHub CLI Account Hygiene (CRITICAL):**
   - Active default `gh` account on this Mac is **`hivenauttechnologies`**.
   - Before pushing to `elizkotadia/nse-quant-options-lab`, switch to `elizkotadia` and **ALWAYS switch immediately back to `hivenauttechnologies`**:
     ```bash
     gh auth switch --user elizkotadia && git push origin main ; gh auth switch --user hivenauttechnologies
     ```
5. **UI & Communication Preferences:**
   - Dashboard (`docs/index.html`) must stay **Minimalist Light Mode** (clean, uncluttered, 3 sleeves only).
   - Keep explanations concise, plain-English, and brutally honest about risks and readiness.

---

## 5. Empirically Rejected Strategies (Do Not Re-Add)

All tested on real historical NSE/BSE data (273 real 1m 0-DTE days or 10Y NSE equity data):
- **`SENSEX M30 Fade`** — removed during 8→3 sleeve consolidation (weak risk-adjusted edge vs core straddle/hero-zero).
- **Facebook "VWAP Wave" (`±1σ → ±2σ`)** — failed OOS (`-10.46%` NIFTY OOS, `-6.64%` SENSEX OOS).
- **1-min / 2-min candle-close SL confirmation** — failed OOS (`-2.5%` to `-9.7%` OOS vs instant 5s tick SL `+9.85%` / `+3.43%` OOS).
- **Matteo Conti NQ prop-firm scalper** — relies on prop-firm eval asymmetry; negative expectancy on personal capital.
- **Plan S4 concentrated `Top-3..6` stocks** — blows OOS drawdown to `-37%..-44.5%`; **`Top-8 (Exit > 16)`** is optimal (`26.86%` 10Y CAGR, `32.79%` OOS CAGR, `-27.55%` OOS DD, ₹590/yr pledge fees).

---

## 6. Verification Standard Before Any Commit or Live Change

1. Compile & run full offline regression suite (must be `100% OK`, zero warnings):
   ```bash
   .venv/bin/python -m py_compile control_panel.py kite_live_executor.py kite_morning_auth.py ops_alerts.py gcp_fortress_live_daemon.py daily_live_readiness_audit.py
   MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python -m unittest discover -s tests -v
   ```
2. For any change touching live execution, risk, or persistence, run independent adversarial audits via local **OpenAI Codex CLI** (`/Users/eliz.kotadia/.local/bin/codex`) and **Claude Code CLI** (`/Users/eliz.kotadia/.local/bin/claude`), fix all real findings, and add offline regression tests for every bug found.
