"""
gcp_fortress_live_daemon.py
---------------------------
TRUE REAL-TIME INTRADAY LIVE PAPER-TRADING DAEMON for Google Cloud Always-Free IPv6 VM (`algo-bot`).
Runs Mon-Fri 09:15 -> 15:25 IST using:
  - DIRECT NATIVE IPv6 to Upstox API (exact static IPv6: 2600:1900:4000:1548::)
  - Live Bid/Ask fills + Upstox official `/v2/charges/brokerage` API
  - Real-time open position MTM & instant Trade Journal publishing to GitHub Pages
    (`docs/paper_state.json` & `docs/paper_state.js` via single-commit GitHub Git Data API
    over NAT64 strictly for `api.github.com` — broker APIs NEVER touch NAT64!).

FORTRESS-SEBI Pure Index-Options Engines (100% Wing-Hedged, ZERO Naked Options):
  Intraday Sleeve (`plan_opt4_1m` — ZERO Overnight Risk):
    1. NIFTY 0-DTE 09:20 Hedged ATM Straddle (35% per-leg SL -> 15:15 exit)
    2. SENSEX 0-DTE 09:20 Hedged ATM Straddle (35% per-leg SL -> 15:15 exit)
    3. SENSEX 0-DTE 13:00 ±400pt Hedged Hero-Zero (300% tail SL -> 15:15 exit)
    4. NIFTY & SENSEX 0-DTE PM Breakout Option Buyer (12:45-14:30, 35% SL / 180% TP)
  Swing Sleeve (`plan_swing` — 1-2 Spreads/Month, 1.96 OOS Sharpe):
    1. NIFTY VIX-Spike Vol-Crush (+8% 3d VIX surge & EMA10 > EMA50, 60% TP)
    2. BANKNIFTY Max Put-OI Wall (Close > 10D High & VIX >= 14.5, 60% TP)
  Equity Sleeve (`plan_s4` — Core 65/20/15 Momentum + Gold + Cash):
    - Daily EOD MTM updated natively over IPv6 via Upstox NSE_EQ LTP API!
"""

import os
import sys
import json
import time
import fcntl
import base64
import socket
import signal
import urllib.parse
import urllib3
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests

# Force instant IPv6 socket resolution on IPv6-only GCP VM (avoids 20s IPv4 connect timeouts!)
urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET6

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_STATE_FILE = os.path.join(ROOT_DIR, "live_daemon_state.json")
LOCAL_PF_BACKUP_FILE = os.path.join(ROOT_DIR, "local_pf_backup.json")
LOCK_FILE = os.path.join(ROOT_DIR, "live_daemon.lock")

UPSTOX_V2 = "https://api.upstox.com/v2"
UPSTOX_V3 = "https://api.upstox.com/v3"
NIFTY_KEY = "NSE_INDEX|Nifty 50"
BANKNIFTY_KEY = "NSE_INDEX|Nifty Bank"
SENSEX_KEY = "BSE_INDEX|SENSEX"
VIX_KEY = "NSE_INDEX|India VIX"

GH_OWNER = "elizkotadia"
GH_REPO = "nse-quant-options-lab"
GH_BRANCH = "main"
NAT64_PREFIXES = [
    "2602:fc59:b0:64::",        # US Level66 NAT64 (verified 124KB in 1.75s from us-central1!)
    "2001:67c:2b0:db32:0:1:",   # TREX Finland fallback
]

IST = timezone(timedelta(hours=5, minutes=30))
INITIAL_CAPITAL = 200_000.0
LIQUIDBEES_YIELD = 0.055
MAX_DAILY_LOSS_PCT = 0.04  # -4% (-Rs 8,000) daily kill-switch, identical to live prop desk!
SEBI_MARGIN_CAP_PCT = 0.85 # Keep >=15% free cash buffer for SEBI's 4 random peak-margin snapshots
POLL_SECS = 5              # 5-second live tick SL/TP monitoring (4x faster!)
PUSH_INTERVAL_SECS = 900   # Push live MTM to GitHub Pages every 15 mins (instant on any trade open/close!)
NSE_EQ_KEYS_FILE = os.path.join(ROOT_DIR, "nse_eq_keys.json")

# SEBI Apr 2026 Retail Algo & OTR Safeguards
ALGO_NAME = "FORTRESS_SEBI_RETAIL"
MAX_API_RETRIES = 2                # Strict cap on transient 429/502/503/504 retries (protects OTR!)
MAX_ORDER_REJECTIONS_PER_DAY = 3   # Circuit-breaker: halt NEW entries if broker rejects >=3 orders
MARKET_PROTECTION_PCT = 0.02       # 2% Marketable Limit collar (blocks freak trades, inside SEBI +/-40% OTR band)
# Exact NSE/BSE 2026 freeze limits (all exact multiples of lot size: NIFTY 27x65=1755, BN 20x30=600, SENSEX 50x20=1000)
FREEZE_QTY = {"NIFTY": 1755, "BANKNIFTY": 600, "SENSEX": 1000}
PRODUCT_TYPE = "D"                 # NRML / Carryforward consistently across margin, brokerage & orders (0 RMS fee!)

# Built-in fallback NSE/BSE 2026 trading holidays (used only if Upstox holiday API is unreachable)
NSE_HOLIDAYS_2026_FALLBACK = {
    "2026-01-26": "Republic Day",
    "2026-03-03": "Holi",
    "2026-03-26": "Shri Ram Navami",
    "2026-03-31": "Shri Mahavir Jayanti",
    "2026-04-03": "Good Friday",
    "2026-04-14": "Dr. Baba Saheb Ambedkar Jayanti",
    "2026-05-01": "Maharashtra Day",
    "2026-05-28": "Bakri Id",
    "2026-06-26": "Muharram",
    "2026-09-14": "Ganesh Chaturthi",
    "2026-10-02": "Mahatma Gandhi Jayanti",
    "2026-10-20": "Dussehra",
    "2026-11-10": "Diwali-Balipratipada",
    "2026-11-24": "Prakash Gurpurb Sri Guru Nanak Dev",
    "2026-12-25": "Christmas",
}

# Macro Event-Day Protection (empirically validated 2021-2026):
# 1. Union Budget / Major Election Days (2.4x–4.6x normal whipsaw): SKIP all short-option selling!
MACRO_BLACKOUT_DATES = {
    "2026-02-01": "Union Budget Day",
    "2027-02-01": "Union Budget Day",
    "2028-02-01": "Union Budget Day",
}
# 2. RBI MPC Policy Announcement Days (10:00 AM IST speech): delay 09:20 straddle entry to 10:30 IST!
RBI_MPC_DATES = {
    "2026-02-06", "2026-04-08", "2026-06-05", "2026-08-07", "2026-10-07", "2026-12-04",
    "2027-02-05", "2027-04-07", "2027-06-04", "2027-08-06", "2027-10-06", "2027-12-03",
}
# 3. Dynamic Unscheduled Shock Guard: auto-pause new short selling if VIX >= 22 or intraday gap/move >= 1.8%!
SHOCK_VIX_LIMIT = 22.0
SHOCK_MOVE_PCT = 0.018


def now_ist() -> datetime:
    return datetime.now(IST)


def load_env() -> dict:
    env = dict(os.environ)
    env_p = os.path.join(ROOT_DIR, ".env")
    if os.path.exists(env_p):
        with open(env_p) as f:
            for line in f:
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def log(msg: str):
    print(f"[{now_ist().strftime('%Y-%m-%d %H:%M:%S IST')}] {msg}", flush=True)


def atomic_write_json(path: str, data: dict):
    """Crash-safe atomic JSON write (temp file + fsync + os.replace + parent dir fsync)."""
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(os.path.dirname(os.path.abspath(path)) or ".", os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


# ==============================================================================
# GITHUB API CLIENT OVER NAT64 (STRICTLY ONLY FOR api.github.com!)
# ==============================================================================
class GitHubNAT64Publisher:
    """
    Publishes `docs/paper_state.json` & `docs/paper_state.js` atomically to GitHub Pages
    using GitHub's Git Data API (1 commit for both files, zero conflicts).
    On IPv6-only VMs, automatically synthesizes RFC 6052 NAT64 address ONLY for api.github.com
    while keeping full HTTPS TLS certificate & SNI verification!
    """
    def __init__(self, token: str):
        self.token = token
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        self._nat64_ip = None

    def _resolve_gh_nat64(self) -> str:
        if self._nat64_ip:
            return self._nat64_ip
        # Resolve api.github.com IPv4 via DNS A-record
        infos = socket.getaddrinfo("api.github.com", 443, socket.AF_INET, socket.SOCK_STREAM)
        ipv4 = infos[0][4][0]
        parts = [int(x) for x in ipv4.split(".")]
        hex_tail = f"{(parts[0]<<8)|parts[1]:x}:{(parts[2]<<8)|parts[3]:x}"
        for pref in NAT64_PREFIXES:
            cand = f"{pref}{hex_tail}"
            try:
                s = socket.create_connection((cand, 443), timeout=5)
                s.close()
                self._nat64_ip = cand
                log(f"GitHub NAT64 ready -> {cand} (for api.github.com {ipv4})")
                return cand
            except Exception:
                continue
        raise RuntimeError("Could not reach api.github.com via any NAT64 prefix")

    def _write_hdr_file(self, hdr_file: str):
        """Writes curl header file atomically with strict 0o600 permissions (no TOCTOU race, auto-refreshes on token rotation!)."""
        content = (
            f'header = "Authorization: Bearer {self.token}"\n'
            'header = "Accept: application/vnd.github+json"\n'
            'header = "X-GitHub-Api-Version: 2022-11-28"\n'
        )
        if getattr(self, "_hdr_written_content", None) == content and os.path.exists(hdr_file):
            return
        tmp = f"{hdr_file}.tmp.{os.getpid()}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, content.encode("utf-8"))
        finally:
            os.close(fd)
        os.replace(tmp, hdr_file)
        self._hdr_written_content = content

    def _req(self, method: str, path: str, payload: dict = None):
        """Uses system curl -6 --resolve over fast US NAT64 with atomic 0600 header file (never exposes token in ps)."""
        import subprocess
        url = f"https://api.github.com{path}"
        hdr_file = os.path.join(ROOT_DIR, ".gh_curl_hdr")
        self._write_hdr_file(hdr_file)

        cands = []
        if not self._nat64_ip:
            try:
                self._resolve_gh_nat64()
            except Exception:
                pass
        if self._nat64_ip:
            cands.append(self._nat64_ip)
        for fb in ["2602:fc59:b0:64::8c52:7006", "2602:fc59:b0:64::8c52:7105", "2001:67c:2b0:db32:0:1:8c52:7006"]:
            if fb not in cands:
                cands.append(fb)

        last_err = None
        for ip6 in cands:
            cmd = [
                "curl", "-6", "-sS", "-m", "25", "--compressed", "-K", hdr_file,
                "--resolve", f"api.github.com:443:[{ip6}]",
                "-X", method,
                "-w", "\n__HTTP_CODE__:%{http_code}",
                url,
            ]
            stdin_data = None
            if payload is not None:
                cmd += ["-H", "Content-Type: application/json", "--data-binary", "@-"]
                stdin_data = json.dumps(payload).encode("utf-8")
            res = subprocess.run(cmd, input=stdin_data, capture_output=True, timeout=30)
            out = res.stdout.decode("utf-8", errors="replace")
            if res.returncode == 0 and "__HTTP_CODE__:" in out:
                body, code_s = out.rsplit("__HTTP_CODE__:", 1)
                code = int(code_s.strip() or 0)
                if code > 0:
                    self._nat64_ip = ip6
                    class _Resp:
                        status_code = code
                        text = body
                        def json(self_r): return json.loads(body) if body.strip() else {}
                    return _Resp()
            last_err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"GitHub NAT64 request failed: {last_err}")

    def fetch_paper_state(self) -> dict:
        r = self._req("GET", f"/repos/{GH_OWNER}/{GH_REPO}/contents/docs/paper_state.json?ref={GH_BRANCH}")
        if r.status_code != 200:
            raise RuntimeError(f"GitHub GET paper_state.json failed: {r.status_code} {r.text[:200]}")
        raw = base64.b64decode(r.json()["content"]).decode("utf-8")
        return json.loads(raw)

    def push_paper_state(self, state: dict, commit_msg: str) -> bool:
        try:
            # 1. Get latest HEAD ref & tree SHA
            r_ref = self._req("GET", f"/repos/{GH_OWNER}/{GH_REPO}/git/ref/heads/{GH_BRANCH}")
            if r_ref.status_code != 200:
                log(f"GH ref error: {r_ref.status_code}")
                return False
            parent_sha = r_ref.json()["object"]["sha"]
            r_cm = self._req("GET", f"/repos/{GH_OWNER}/{GH_REPO}/git/commits/{parent_sha}")
            base_tree = r_cm.json()["tree"]["sha"]

            # 2. Prepare JSON & JS content
            json_str = json.dumps(state, indent=2)
            js_str = "window.__PAPER_STATE__ = " + json.dumps(state) + ";\n"

            # 3. Create blobs
            b1 = self._req("POST", f"/repos/{GH_OWNER}/{GH_REPO}/git/blobs", {"content": json_str, "encoding": "utf-8"})
            b2 = self._req("POST", f"/repos/{GH_OWNER}/{GH_REPO}/git/blobs", {"content": js_str, "encoding": "utf-8"})
            if b1.status_code != 201 or b2.status_code != 201:
                log(f"GH blob error: {b1.status_code} / {b2.status_code}")
                return False

            # 4. Create new tree
            r_tr = self._req("POST", f"/repos/{GH_OWNER}/{GH_REPO}/git/trees", {
                "base_tree": base_tree,
                "tree": [
                    {"path": "docs/paper_state.json", "mode": "100644", "type": "blob", "sha": b1.json()["sha"]},
                    {"path": "docs/paper_state.js", "mode": "100644", "type": "blob", "sha": b2.json()["sha"]},
                ],
            })
            if r_tr.status_code != 201:
                log(f"GH tree error: {r_tr.status_code}")
                return False

            # 5. Create commit & fast-forward main
            r_nc = self._req("POST", f"/repos/{GH_OWNER}/{GH_REPO}/git/commits", {
                "message": commit_msg,
                "tree": r_tr.json()["sha"],
                "parents": [parent_sha],
            })
            if r_nc.status_code != 201:
                log(f"GH commit error: {r_nc.status_code}")
                return False

            r_up = self._req("PATCH", f"/repos/{GH_OWNER}/{GH_REPO}/git/refs/heads/{GH_BRANCH}", {
                "sha": r_nc.json()["sha"], "force": False,
            })
            if r_up.status_code == 200:
                log(f"Pushed live update to GitHub Pages -> {r_nc.json()['sha'][:7]} ({commit_msg})")
                return True
            log(f"GH ref update error: {r_up.status_code} {r_up.text[:150]}")
            return False
        except Exception as e:
            log(f"GH push exception: {e}")
            return False


# ==============================================================================
# DIRECT NATIVE IPv6 UPSTOX CLIENT (NEVER USES NAT64!)
# ==============================================================================
class UpstoxLiveClient:
    def __init__(self, token: str):
        self.s = requests.Session()
        self.s.headers.update({
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
            "X-Algo-Name": ALGO_NAME,
        })
        self.stats = {
            "api_retries": 0,
            "rate_limits_429": 0,
            "timeouts_5xx": 0,
            "orders_sent": 0,
            "orders_filled": 0,
            "order_rejections": 0,
            "auth_errors": 0,
            "brokerage_fallbacks": 0,
        }

    def _req(self, method: str, url: str, *, is_order: bool = False, timeout: int = 10, **kwargs):
        """
        Central HTTP wrapper with strict MAX_API_RETRIES=2 and exponential backoff on 429/502/503/504.
        OTR Safety: NEVER retries broker-rejected orders (400/422) — prevents infinite retry loops & NSE bans!
        """
        attempts = 1 + MAX_API_RETRIES
        last_resp = None
        for attempt in range(attempts):
            try:
                r = self.s.request(method, url, timeout=timeout, **kwargs)
                last_resp = r
                if r.status_code == 200:
                    return r
                if r.status_code == 429:
                    self.stats["rate_limits_429"] += 1
                elif r.status_code in (502, 503, 504):
                    self.stats["timeouts_5xx"] += 1
                else:
                    # Do NOT retry 400/401/403/404/422 (critical for SEBI OTR compliance!)
                    if r.status_code in (401, 403) and "/portfolio/" not in url:
                        log(f"CRITICAL AUTH ERROR: Upstox returned HTTP {r.status_code} on {url} — check token expiry/permissions!")
                        self.stats["auth_errors"] = self.stats.get("auth_errors", 0) + 1
                    if is_order:
                        self.stats["order_rejections"] += 1
                    return r
            except requests.RequestException:
                self.stats["timeouts_5xx"] += 1
            if attempt < attempts - 1:
                self.stats["api_retries"] += 1
                time.sleep(0.8 * (2 ** attempt))
        if is_order:
            self.stats["order_rejections"] += 1
        return last_resp

    def check_exchange_holiday(self, date_str: str) -> dict:
        """
        Queries Upstox's official GET /v2/market/holidays/{date} API FIRST (handles special Budget Sunday / Muhurat sessions!).
        Checks NSE/NFO and BSE/BFO independently and FAILS CLOSED if holiday API is unreachable outside known calendar year.
        """
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        r = self._req("GET", f"{UPSTOX_V2}/market/holidays/{date_str}", timeout=8)
        if r is not None and r.status_code == 200:
            data = r.json().get("data") or []
            nse_closed, bse_closed = False, False
            reasons = []
            for item in data:
                htype = str(item.get("holiday_type", "")).upper()
                closed = {str(x).upper() for x in (item.get("closed_exchanges") or [])}
                if htype == "TRADING_HOLIDAY":
                    if closed & {"NSE", "NFO"}:
                        nse_closed = True
                        reasons.append(str(item.get("description", "NSE Holiday")))
                    if closed & {"BSE", "BFO"}:
                        bse_closed = True
                        reasons.append(str(item.get("description", "BSE Holiday")))
            if nse_closed and bse_closed:
                return {"is_holiday": True, "nse_open": False, "bse_open": False, "reason": " / ".join(dict.fromkeys(reasons)), "source": "upstox_api"}
            if dt.weekday() >= 5 and not data:
                # Regular weekend (no special trading session entry)
                return {"is_holiday": True, "nse_open": False, "bse_open": False, "reason": f"Weekend ({dt.strftime('%A')})", "source": "upstox_api"}
            return {
                "is_holiday": False, "nse_open": not nse_closed, "bse_open": not bse_closed,
                "reason": "Trading Day (Upstox Holiday API verified)" if not reasons else f"Partial Holiday: {', '.join(dict.fromkeys(reasons))}",
                "source": "upstox_api",
            }
        # API failed: only allow fallback within known 2026 calendar, otherwise FAIL CLOSED!
        if dt.weekday() >= 5:
            return {"is_holiday": True, "nse_open": False, "bse_open": False, "reason": f"Weekend ({dt.strftime('%A')})", "source": "fallback_calendar"}
        if date_str in NSE_HOLIDAYS_2026_FALLBACK:
            return {"is_holiday": True, "nse_open": False, "bse_open": False, "reason": NSE_HOLIDAYS_2026_FALLBACK[date_str], "source": "fallback_calendar"}
        if date_str.startswith("2026-"):
            return {"is_holiday": False, "nse_open": True, "bse_open": True, "reason": "Trading Day (2026 fallback calendar)", "source": "fallback_calendar"}
        return {"is_holiday": True, "nse_open": False, "bse_open": False, "reason": "FAIL-CLOSED: Upstox Holiday API unreachable outside 2026 fallback", "source": "fail_closed"}

    def get_broker_positions(self) -> dict:
        """
        Queries live broker positions (GET /v2/portfolio/short-term-positions) for live reconciliation.
        Gracefully reports read-only Analytics token status without failing in paper mode.
        """
        r = self._req("GET", f"{UPSTOX_V2}/portfolio/short-term-positions", timeout=8)
        if r is None:
            return {"available": False, "open_count": 0, "positions": [], "note": "Broker positions endpoint timeout"}
        if r.status_code == 200:
            rows = r.json().get("data") or []
            open_pos = [p for p in rows if int(p.get("quantity", 0) or 0) != 0]
            return {"available": True, "open_count": len(open_pos), "positions": open_pos, "note": f"Live broker API verified ({len(open_pos)} open)"}
        if r.status_code in (401, 403):
            return {"available": False, "open_count": 0, "positions": [], "note": "Paper mode (read-only Analytics token — live reconciliation activates with trading token)"}
        return {"available": False, "open_count": 0, "positions": [], "note": f"HTTP {r.status_code}"}

    def build_marketable_limit_orders(self, instrument_key: str, symbol: str, side: str, qty: int, quote: dict) -> list:
        """
        Builds freak-trade-safe, freeze-sliced Marketable Limit order payloads compliant with
        SEBI Apr 2026 rules (X-Algo-Name, NO bare MARKET orders, inside +/-40% or Rs 20 OTR band).
        """
        limit_px, otr_exempt = compute_marketable_limit(quote, side, symbol)
        max_slice = FREEZE_QTY.get(symbol, 900)
        rem = int(qty)
        slices = []
        while rem > 0:
            sq = min(rem, max_slice)
            slices.append({
                "quantity": sq,
                "product": "D",          # NRML / Delivery: ZERO ₹59/leg broker RMS auto-square-off penalty!
                "validity": "IOC",
                "price": limit_px,
                "tag": ALGO_NAME,
                "instrument_token": instrument_key,
                "order_type": "LIMIT",
                "transaction_type": side,
                "disclosed_quantity": 0,
                "trigger_price": 0,
                "is_amo": False,
                "otr_exempt": otr_exempt,
            })
            rem -= sq
        return slices

    def get_ltp(self, keys: list) -> dict:
        if not keys:
            return {}
        r = self._req("GET", f"{UPSTOX_V2}/market-quote/ltp", params={"instrument_key": ",".join(keys)}, timeout=10)
        if r is None or r.status_code != 200:
            return {}
        out = {}
        for k, v in r.json().get("data", {}).items():
            tok = v.get("instrument_token", k)
            out[tok] = float(v.get("last_price", 0.0) or 0.0)
        return out

    def get_quotes(self, keys: list) -> dict:
        """Full market quote including live top-of-book bid & ask!"""
        if not keys:
            return {}
        r = self._req("GET", f"{UPSTOX_V2}/market-quote/quotes", params={"instrument_key": ",".join(keys)}, timeout=10)
        if r is None or r.status_code != 200:
            return {}
        out = {}
        for k, v in r.json().get("data", {}).items():
            tok = v.get("instrument_token", k)
            depth = v.get("depth") or {}
            buys = depth.get("buy") or []
            sells = depth.get("sell") or []
            bid = float(buys[0].get("price", 0.0) or 0.0) if buys else 0.0
            ask = float(sells[0].get("price", 0.0) or 0.0) if sells else 0.0
            ltp = float(v.get("last_price", 0.0) or 0.0)
            out[tok] = {"ltp": ltp, "bid": bid, "ask": ask}
        return out

    def get_expiries(self, underlying: str) -> list:
        r = self._req("GET", f"{UPSTOX_V2}/option/contract", params={"instrument_key": underlying}, timeout=10)
        if r is None or r.status_code != 200:
            return []
        return sorted({c["expiry"] for c in r.json().get("data", []) if "expiry" in c})

    def get_chain_map(self, underlying: str, expiry: str) -> dict:
        r = self._req("GET", f"{UPSTOX_V2}/option/chain", params={"instrument_key": underlying, "expiry_date": expiry}, timeout=12)
        if r is None or r.status_code != 200:
            return {}
        out = {}
        for item in r.json().get("data", []):
            k = int(round(float(item.get("strike_price", 0))))
            for ot, field in [("CE", "call_options"), ("PE", "put_options")]:
                opt = item.get(field) or {}
                md = opt.get("market_data") or {}
                key = opt.get("instrument_key", "")
                if key:
                    out[(k, ot)] = {
                        "key": key,
                        "ltp": float(md.get("ltp", 0.0) or 0.0),
                        "bid": float(md.get("bid_price", 0.0) or 0.0),
                        "ask": float(md.get("ask_price", 0.0) or 0.0),
                        "oi": float(md.get("oi", 0.0) or 0.0),
                    }
        return out

    def get_daily_closes(self, instrument_key: str, days_back: int = 120, exclude_today: bool = True) -> list:
        """Fetches official COMPLETED daily candles from Upstox v3 historical API (oldest -> newest close list)."""
        today_str = now_ist().strftime("%Y-%m-%d")
        from_d = (now_ist() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        ek = urllib.parse.quote(instrument_key)
        r = self._req("GET", f"{UPSTOX_V3}/historical-candle/{ek}/days/1/{today_str}/{from_d}", timeout=12)
        if r is None or r.status_code != 200:
            return []
        candles = r.json().get("data", {}).get("candles", [])
        out = []
        for row in reversed(candles):
            c_date = str(row[0])[:10]
            if exclude_today and c_date >= today_str:
                continue
            out.append(float(row[4]))
        return out

    def get_intraday_1m(self, instrument_key: str):
        ek = urllib.parse.quote(instrument_key)
        r = self._req("GET", f"{UPSTOX_V3}/historical-candle/intraday/{ek}/minutes/1", timeout=12)
        if r is None or r.status_code != 200:
            return []
        candles = r.json().get("data", {}).get("candles", [])
        return list(reversed(candles))  # oldest -> newest

    def get_basket_margin(self, legs_payload: list) -> tuple:
        """Calls Upstox's official POST /v2/charges/margin API -> returns (required_margin, final_margin)."""
        try:
            r = self._req("POST", f"{UPSTOX_V2}/charges/margin", json={"instruments": legs_payload}, timeout=10)
            if r is not None and r.status_code == 200:
                d = r.json().get("data", {})
                rm = float(d.get("required_margin", 0.0) or 0.0)
                fm = float(d.get("final_margin", rm) or rm)
                if rm > 0:
                    return rm, fm
        except Exception:
            pass
        return 0.0, 0.0

    def get_exact_brokerage(self, instrument_key: str, qty: int, side: str, price: float, product: str = PRODUCT_TYPE) -> float:
        try:
            r = self._req(
                "GET",
                f"{UPSTOX_V2}/charges/brokerage",
                params={
                    "instrument_token": instrument_key, "quantity": int(qty),
                    "product": product, "transaction_type": side,
                    "price": round(max(0.05, float(price)), 2),
                },
                timeout=8,
            )
            if r is not None and r.status_code == 200:
                tot = r.json().get("data", {}).get("charges", {}).get("total", None)
                if tot is not None:
                    return float(tot)
        except Exception:
            pass
        # Apr 2026 Indian options fallback: 0.15% sell-side STT + Rs 20 brokerage + NSE txn + 18% GST
        self.stats["brokerage_fallbacks"] = self.stats.get("brokerage_fallbacks", 0) + 1
        to = max(0.05, price) * qty
        return 20.0 + to * 0.00035 + 0.18 * (20.0 + to * 0.00035) + (to * 0.0015 if side == "SELL" else to * 0.00003)


def round_tick(price: float, tick: float = 0.05) -> float:
    return round(max(tick, round(float(price) / tick) * tick), 2)


def compute_marketable_limit(q: dict, side: str, symbol: str) -> tuple:
    """
    Computes a freak-trade-safe Marketable Limit price (never bare MARKET!) rounded to 0.05 tick.
    Also verifies the limit sits inside SEBI's Apr 6, 2026 OTR-exempt band (+/-40% of LTP or Rs 20).
    Returns (limit_price: float, otr_exempt: bool).
    """
    ltp = float(q.get("ltp", 0.0) or 0.0)
    bid = float(q.get("bid", 0.0) or 0.0)
    ask = float(q.get("ask", 0.0) or 0.0)
    ref = ltp if ltp > 0 else (ask if side == "BUY" else bid)
    if ref <= 0:
        return 0.05, True
    collar = max(1.00 if symbol == "NIFTY" else 2.00, ref * MARKET_PROTECTION_PCT)
    if side == "BUY":
        base = ask if (ask > 0 and ask <= ref * 1.15) else ref
        lim = round_tick(min(base + collar, ref * 1.15))
    else:
        base = bid if (bid > 0 and bid >= ref * 0.85) else ref
        lim = round_tick(max(0.05, max(base - collar, ref * 0.85)))
    # SEBI Apr 6, 2026 OTR exemption band for options: within +/-40% of LTP or Rs 20 (whichever is higher)
    band = max(20.0, ref * 0.40)
    otr_exempt = abs(lim - ref) <= band
    return lim, otr_exempt


def live_fill(q: dict, side: str, symbol: str) -> float:
    """Uses exact real-time top-of-book ask (for BUY) / bid (for SELL), clamped inside our own Marketable Limit price."""
    ltp = float(q.get("ltp", 0.0) or 0.0)
    bid = float(q.get("bid", 0.0) or 0.0)
    ask = float(q.get("ask", 0.0) or 0.0)
    lim_px, _ = compute_marketable_limit(q, side, symbol)
    min_s = 0.50 if symbol == "NIFTY" else 1.00
    if side == "BUY":
        if ask > 0 and (ltp <= 0 or ask <= ltp * 1.15):
            raw = round(max(ask, ltp), 2)
        else:
            raw = round(ltp + max(min_s, 0.005 * ltp), 2)
        return round(min(raw, lim_px), 2) if lim_px > 0 else raw
    else:
        if bid > 0 and (ltp <= 0 or bid >= ltp * 0.85):
            raw = round(max(0.05, min(bid, ltp)), 2)
        else:
            raw = round(max(0.05, ltp - max(min_s, 0.005 * ltp)), 2)
        return round(max(0.05, max(raw, lim_px)), 2) if lim_px > 0 else raw


def find_wing(cmap: dict, ref_k: int, ot: str, target_dist: int, max_dist: int):
    """Picks a liquid protective wing close to target_dist (e.g. 400pt NIFTY / 1000pt SENSEX) so BSE/NSE SPAN gives full hedge margin benefit!"""
    sign = 1 if ot == "CE" else -1
    cands = []
    for (k, o_t), info in cmap.items():
        dist = (k - ref_k) * sign
        if o_t == ot and (target_dist * 0.7) <= dist <= max_dist and info["ltp"] >= 0.4:
            cands.append((abs(dist - target_dist), info["ltp"], k, info))
    if cands:
        cands.sort()
        return cands[0][2], cands[0][3]
    fb = [(abs((k - ref_k) * sign - target_dist), k, info) for (k, o_t), info in cmap.items() if o_t == ot and (k - ref_k) * sign >= target_dist * 0.5 and info["ltp"] >= 0.1]
    if fb:
        fb.sort()
        return fb[0][1], fb[0][2]
    return None, None


# ==============================================================================
# LIVE FORTRESS-5 ENGINE STATE MACHINE
# ==============================================================================
class FortressLivePaperDaemon:
    def __init__(self, upstox: UpstoxLiveClient, gh: GitHubNAT64Publisher):
        self.upstox = upstox
        self.gh = gh
        self.today = now_ist().strftime("%Y-%m-%d")
        self.running = True
        self.last_push_ts = 0.0
        self.last_margin_poll_ts = 0.0
        self.dirty = False

        # Local per-day state (crash-safe atomic persistence!)
        self.dstate = self._load_local_state()
        # Sync base portfolios (with local backup fallback so GitHub/NAT64 outage NEVER crashes startup!)
        self.pf, self.pf_swing = self._load_pfs_from_github()
        # Set true day_start_eq from today's actual opening cash on new trading day (never hardcoded ₹2L!)
        if not self.dstate.get("day_start_eq_initialized"):
            self.dstate["day_start_eq"] = round(float(self.pf.get("cash", INITIAL_CAPITAL)), 2)
            self.dstate["day_start_eq_initialized"] = True
        # Restore cumulative daily OTR stats across restarts
        prev_otr = self.dstate.get("otr_stats") or {}
        for k in self.upstox.stats:
            self.upstox.stats[k] = int(prev_otr.get(k, 0) or 0)

        # Safeguard 1: Official NSE/BSE Exchange Holiday Gate (checks NSE & BSE separately, fails closed on unknown years)
        hol_info = self.upstox.check_exchange_holiday(self.today)
        self.is_holiday = bool(hol_info["is_holiday"])
        self.nse_open = bool(hol_info["nse_open"])
        self.bse_open = bool(hol_info["bse_open"])
        hol_reason, hol_src = hol_info["reason"], hol_info["source"]
        self.dstate["holiday_check"] = {
            "checked": True, "is_holiday": self.is_holiday,
            "nse_open": self.nse_open, "bse_open": self.bse_open,
            "reason": hol_reason, "source": hol_src,
        }
        self.dstate.setdefault("order_audit_log", [])
        self.dstate.setdefault("entered_legs_history", [])
        self.dstate.setdefault("peak_margin_used", 0.0)
        self.dstate.setdefault("otr_stats", dict(self.upstox.stats))
        self.dstate.setdefault("itm_exercise_guard", {"verified": False, "detail": "Pending 15:18 IST check"})
        self.dstate["broker_reconcile"] = self.upstox.get_broker_positions()
        self._save_local_state()

        if self.is_holiday:
            log(f"HOLIDAY GATE ACTIVE ({hol_src}): {hol_reason} — daemon will NOT trade today.")
            self.n_exps, self.s_exps = [], []
            self.n_near, self.s_near = None, None
            self.n_is_0dte, self.s_is_0dte = False, False
            self.morning_hl = {"NIFTY": None, "SENSEX": None}
            self.prev_close = {"NIFTY": 0.0, "SENSEX": 0.0}
            return

        # Expiries & morning range cache (retried inside run_loop if startup API hiccups!)
        self.n_exps, self.s_exps = [], []
        self.n_near, self.s_near = None, None
        self.n_is_0dte, self.s_is_0dte = False, False
        self.morning_hl = {"NIFTY": None, "SENSEX": None}
        self.prev_close = {"NIFTY": 0.0, "SENSEX": 0.0}
        self._refresh_reference_data()

        # Macro Event-Day & Dynamic Shock Guard state (PRESERVE same-day shock latch across restarts!)
        self.is_macro_blackout = (self.today in MACRO_BLACKOUT_DATES) or (self.today[5:] == "02-01")
        self.macro_reason = MACRO_BLACKOUT_DATES.get(self.today, "Union Budget Day" if self.today[5:] == "02-01" else "")
        self.is_rbi_mpc = self.today in RBI_MPC_DATES
        ev_mode = f"BLACKOUT ({self.macro_reason})" if self.is_macro_blackout else ("RBI_MPC (delay 09:20 -> 10:30)" if self.is_rbi_mpc else "NORMAL")
        if not self.dstate.get("event_guard", {}).get("shock_triggered"):
            self.dstate["event_guard"] = {"mode": ev_mode, "shock_triggered": False}
        else:
            ev_mode = self.dstate["event_guard"].get("mode", ev_mode)
        self._save_local_state()

        log(
            f"Started FORTRESS-SEBI Paper Daemon | Algo={ALGO_NAME} | {hol_reason} | EventGuard={ev_mode} | "
            f"NIFTY Exp={self.n_near} (0DTE={self.n_is_0dte}) | SENSEX Exp={self.s_near} (0DTE={self.s_is_0dte}) | "
            f"Equity=₹{self.pf['cash']:,.0f} | DayBase=₹{self.dstate['day_start_eq']:,.0f} | BrokerRecon={self.dstate['broker_reconcile']['note']}"
        )

    def _refresh_reference_data(self):
        """Refreshes expiry calendars & completed prior-day closes if missing on startup."""
        if not self.n_near and self.nse_open:
            self.n_exps = self.upstox.get_expiries(NIFTY_KEY)
            self.n_near = self.n_exps[0] if self.n_exps else None
            self.n_is_0dte = (self.n_near == self.today)
        if not self.s_near and self.bse_open:
            self.s_exps = self.upstox.get_expiries(SENSEX_KEY)
            self.s_near = self.s_exps[0] if self.s_exps else None
            self.s_is_0dte = (self.s_near == self.today)
        if self.prev_close["NIFTY"] <= 0:
            nf_hist = self.upstox.get_daily_closes(NIFTY_KEY, 10, exclude_today=True)
            if nf_hist:
                self.prev_close["NIFTY"] = nf_hist[-1]
        if self.prev_close["SENSEX"] <= 0:
            sx_hist = self.upstox.get_daily_closes(SENSEX_KEY, 10, exclude_today=True)
            if sx_hist:
                self.prev_close["SENSEX"] = sx_hist[-1]

    def _load_local_state(self) -> dict:
        if os.path.exists(LOCAL_STATE_FILE):
            try:
                d = json.load(open(LOCAL_STATE_FILE))
                if d.get("date") == self.today:
                    return d
                if d.get("open_legs"):
                    log(f"WARNING: Prior date ({d.get('date')}) had {len(d['open_legs'])} unclosed open_legs — flagging for immediate exit!")
                    for ol in d["open_legs"]:
                        ol["force_exit_now"] = True
                    return {
                        "date": self.today, "entered": {}, "open_legs": d["open_legs"],
                        "entered_legs_history": [], "order_audit_log": [],
                        "margin_used": 0.0, "peak_margin_used": 0.0,
                        "day_start_eq": INITIAL_CAPITAL, "day_start_eq_initialized": False,
                        "halted": False, "finalized": False,
                    }
            except Exception as e:
                # FAIL CLOSED on corrupt state file: halt NEW entries so we never double-enter!
                log(f"CRITICAL: Corrupt {LOCAL_STATE_FILE} ({e}) — halting NEW entries until inspected!")
                return {
                    "date": self.today, "entered": {}, "open_legs": [], "entered_legs_history": [],
                    "margin_used": 0.0, "peak_margin_used": 0.0, "day_start_eq": INITIAL_CAPITAL,
                    "day_start_eq_initialized": False, "halted": True, "finalized": False,
                }
        return {
            "date": self.today,
            "entered": {},       # engine_tag -> True
            "open_legs": [],     # list of active leg dicts
            "entered_legs_history": [],  # full day's leg ledger (survives EOD close for 15:26 audit!)
            "margin_used": 0.0,  # real SEBI margin blocked via Upstox /v2/charges/margin (product="D")
            "peak_margin_used": 0.0,
            "day_start_eq": INITIAL_CAPITAL,
            "day_start_eq_initialized": False,
            "halted": False,
            "finalized": False,
        }

    def _save_local_state(self):
        self.dstate["otr_stats"] = dict(self.upstox.stats)
        atomic_write_json(LOCAL_STATE_FILE, self.dstate)
        if hasattr(self, "pf") and hasattr(self, "pf_swing"):
            ts_now = round(time.time(), 3)
            self.pf["updated_ts"] = ts_now
            self.pf_swing["updated_ts"] = ts_now
            atomic_write_json(LOCAL_PF_BACKUP_FILE, {
                "saved_at": now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
                "saved_ts": ts_now,
                "plan_opt4_1m": self.pf,
                "plan_swing": self.pf_swing,
            })

    def _load_pfs_from_github(self) -> tuple:
        ports = {}
        gh_ok = False
        try:
            full = self.gh.fetch_paper_state()
            ports = full.get("portfolios", {})
            gh_ok = True
        except Exception as e:
            log(f"WARNING: GitHub startup fetch failed ({e}) — loading local crash-recovery backup!")
        local_bak = {}
        if os.path.exists(LOCAL_PF_BACKUP_FILE):
            try:
                local_bak = json.load(open(LOCAL_PF_BACKUP_FILE))
            except Exception:
                pass
        if not gh_ok and not local_bak:
            raise RuntimeError("ABORT STARTUP: GitHub fetch failed AND no local_pf_backup.json exists — refusing to create blank ₹2L books that could overwrite live history!")
        def pick_newer(gh_p, lb_p):
            if lb_p and not gh_p:
                return lb_p
            if gh_p and not lb_p:
                return gh_p
            if lb_p and gh_p:
                lb_ts = float(lb_p.get("updated_ts", 0.0) or 0.0)
                gh_ts = float(gh_p.get("updated_ts", 0.0) or 0.0)
                if lb_ts > gh_ts or len(lb_p.get("journal", [])) > len(gh_p.get("journal", [])):
                    return lb_p
                return gh_p
            return None

        pf = pick_newer(ports.get("plan_opt4_1m"), local_bak.get("plan_opt4_1m"))
        if not pf:
            pf = {
                "id": "plan_opt4_1m",
                "name": "FORTRESS-SEBI Intraday Options (100% Hedged, Zero Overnight)",
                "start_date": self.today, "nifty_start": 25320.0,
                "initial_capital": INITIAL_CAPITAL, "cash": INITIAL_CAPITAL,
                "realized_pnl": 0.0, "total_charges": 0.0, "total_trades": 0, "win_trades": 0,
                "last_processed_date": None, "status_note": "", "holdings": {}, "journal": [],
                "equity_history": [{"date": self.today, "equity": INITIAL_CAPITAL, "cash": INITIAL_CAPITAL,
                                    "invested": 0, "unrealized_pnl": 0, "realized_pnl": 0, "total_charges": 0,
                                    "return_pct": 0.0, "nifty_pct": 0.0}],
            }
        pf["name"] = "FORTRESS-SEBI Intraday Options (100% Hedged, Zero Overnight)"

        pf_sw = pick_newer(ports.get("plan_swing"), local_bak.get("plan_swing"))
        if not pf_sw:
            pf_sw = {
                "id": "plan_swing",
                "name": "Ultra-Safe Swing Options (NIFTY VIX-Crush + BN PutWall, 1-2/mo)",
                "start_date": self.today, "nifty_start": pf.get("nifty_start", 25320.0),
                "initial_capital": INITIAL_CAPITAL, "cash": INITIAL_CAPITAL,
                "realized_pnl": 0.0, "total_charges": 0.0, "total_trades": 0, "win_trades": 0,
                "last_processed_date": None, "status_note": "WAITING — Monitoring VIX (+8% 3d surge) & BANKNIFTY (>10D High, VIX >= 14.5) daily at 15:05 IST. Idle cash earns 5.5% LiquidBees.",
                "holdings": {}, "open_swings": [], "journal": [],
                "equity_history": [{"date": self.today, "equity": INITIAL_CAPITAL, "cash": INITIAL_CAPITAL,
                                    "invested": 0, "margin_used": 0, "free_margin": INITIAL_CAPITAL,
                                    "unrealized_pnl": 0, "realized_pnl": 0, "total_charges": 0,
                                    "return_pct": 0.0, "nifty_pct": 0.0}],
            }
        if pf.get("open_swings"):
            pf_sw.setdefault("open_swings", []).extend(pf.pop("open_swings"))
        pf_sw.setdefault("open_swings", [])
        return pf, pf_sw

    def _add_journal(self, action, ticker, sleeve, qty, fill_px, charges, pnl, reason, target_pf=None, plan_id="plan_opt4_1m"):
        dst = target_pf if target_pf is not None else self.pf
        dst["journal"].insert(0, {
            "date": self.today, "plan": plan_id, "action": action, "ticker": ticker,
            "sleeve": sleeve, "qty": int(qty), "fill_price": round(float(fill_px), 2),
            "gross_value": round(float(qty * fill_px), 2), "charges": round(float(charges), 2),
            "realized_pnl": round(float(pnl), 2) if pnl is not None else None,
            "hold_days": 0, "tax_bucket": "F&O Business (30%)", "reason": reason,
        })

    def _record_order_audit(self, instrument_key: str, symbol: str, side: str, qty: int, quote: dict, fill_px: float):
        """Validates & logs Marketable Limit collar, SEBI OTR-exempt status, X-Algo-Name, and freeze slices."""
        slices = self.upstox.build_marketable_limit_orders(instrument_key, symbol, side, qty, quote)
        self.upstox.stats["orders_sent"] += len(slices)
        self.upstox.stats["orders_filled"] += len(slices)
        self.dstate["otr_stats"] = dict(self.upstox.stats)
        self.dstate.setdefault("order_audit_log", []).append({
            "time": now_ist().strftime("%H:%M:%S"),
            "instrument_key": instrument_key,
            "side": side,
            "qty": int(qty),
            "order_type": "LIMIT",
            "algo_name": ALGO_NAME,
            "fill_px": round(float(fill_px), 2),
            "limit_px": slices[0]["price"] if slices else round_tick(fill_px),
            "slices": len(slices),
            "otr_exempt": all(s["otr_exempt"] for s in slices),
        })
        if self.upstox.stats["order_rejections"] >= MAX_ORDER_REJECTIONS_PER_DAY:
            log(f"OTR CIRCUIT BREAKER: {self.upstox.stats['order_rejections']} rejections reached — halting new entries!")
            self.dstate["halted"] = True

    def _open_leg(self, leg_id, symbol, ticker, key, side, qty, fill_px, sl_px, tp_px, exit_hhmm, sleeve, group, reason, quote=None):
        q = quote or {"ltp": fill_px, "bid": fill_px, "ask": fill_px}
        self._record_order_audit(key, symbol, side, qty, q, fill_px)
        ch = self.upstox.get_exact_brokerage(key, qty, side, fill_px, product=PRODUCT_TYPE)
        self.pf["cash"] -= ch
        self.pf["total_charges"] += ch
        leg = {
            "id": leg_id, "symbol": symbol, "ticker": ticker, "key": key,
            "side": side, "qty": int(qty), "entry_px": round(float(fill_px), 2),
            "last_px": round(float(fill_px), 2), "entry_charges": round(float(ch), 2),
            "sl_px": round(float(sl_px), 2) if sl_px else None,
            "tp_px": round(float(tp_px), 2) if tp_px else None,
            "exit_hhmm": exit_hhmm, "sleeve": sleeve, "group": group,
            "opened_at": now_ist().strftime("%H:%M:%S"),
        }
        self.dstate["open_legs"].append(leg)
        self.dstate.setdefault("entered_legs_history", []).append(dict(leg))
        self._add_journal(f"{side} (PAPER)", ticker, sleeve, qty, fill_px, ch, None, f"[{leg['opened_at']}] {reason}")
        log(f"OPEN {side:4s} {ticker} x{qty} @ ₹{fill_px:.2f} [LIMIT {self.dstate['order_audit_log'][-1]['limit_px']:.2f}] (SL={leg['sl_px']} TP={leg['tp_px']} Ch=₹{ch:.2f})")
        self.dirty = True
        self._save_local_state()

    def _close_leg(self, leg: dict, fill_px: float, reason: str, quote=None):
        close_side = "BUY" if leg["side"] == "SELL" else "SELL"
        qty = leg["qty"]
        if fill_px <= 0.05 and reason.startswith("Expired"):
            ch = 0.0
            fill_px = 0.0
        else:
            q = quote or {"ltp": fill_px, "bid": fill_px, "ask": fill_px}
            self._record_order_audit(leg["key"], leg["symbol"], close_side, qty, q, fill_px)
            ch = self.upstox.get_exact_brokerage(leg["key"], qty, close_side, fill_px, product=PRODUCT_TYPE)
        gross = (leg["entry_px"] - fill_px) * qty if leg["side"] == "SELL" else (fill_px - leg["entry_px"]) * qty
        # Entry charges were already deducted from cash; net realized for trade journal includes both sides
        realized = gross - leg["entry_charges"] - ch
        self.pf["cash"] += gross - ch
        self.pf["realized_pnl"] += realized
        self.pf["total_charges"] += ch
        self.pf["total_trades"] += 1
        if realized > 0:
            self.pf["win_trades"] += 1
        closed_at = now_ist().strftime("%H:%M:%S")
        for hist in self.dstate.get("entered_legs_history", []):
            if hist.get("id") == leg["id"] and not hist.get("closed_at"):
                hist["closed_at"] = closed_at
                hist["close_px"] = round(float(fill_px), 2)
                hist["close_reason"] = reason
                break
        self._add_journal(f"CLOSE ({close_side})", leg["ticker"], leg["sleeve"], qty, fill_px, ch, realized, f"[{closed_at}] {reason}")
        log(f"CLOSE {leg['ticker']} x{qty} @ ₹{fill_px:.2f} | Net P&L=₹{realized:+,.2f} | {reason}")
        self.dirty = True
        self._save_local_state()

    def _free_margin_now(self) -> float:
        """Computes conservative free margin accounting for blocked short margin AND upfront long-option buy premium."""
        open_buy_prem = sum(l["entry_px"] * l["qty"] for l in self.dstate.get("open_legs", []) if l["side"] == "BUY")
        return max(0.0, float(self.pf["cash"]) - float(self.dstate.get("margin_used", 0.0)) - open_buy_prem)

    def _enter_hedged_straddle_or_herozero(self, tag, symbol, expiry, otm_offset, sl_pct, margin_lot, lot_sz, exit_hhmm, sleeve):
        ltps = self.upstox.get_ltp([NIFTY_KEY if symbol == "NIFTY" else SENSEX_KEY])
        spot = ltps.get(NIFTY_KEY if symbol == "NIFTY" else SENSEX_KEY, 0.0)
        if spot <= 0:
            return
        cmap = self.upstox.get_chain_map(NIFTY_KEY if symbol == "NIFTY" else SENSEX_KEY, expiry)
        if not cmap:
            return
        step = 50 if symbol == "NIFTY" else 100
        atm = int(round(spot / step) * step)
        ce_k, pe_k = atm + otm_offset, atm - otm_offset
        ce_info, pe_info = cmap.get((ce_k, "CE")), cmap.get((pe_k, "PE"))
        if not ce_info or not pe_info or ce_info["ltp"] < 3.0 or pe_info["ltp"] < 3.0:
            log(f"Skip {tag}: strikes {ce_k}CE/{pe_k}PE unavailable or too cheap.")
            self.dstate["entered"][tag] = True
            self._save_local_state()
            return

        # STEP 1: HARD-REQUIRE BOTH protective wings (NEVER allow silent naked shorts!)
        tgt_d = 400 if symbol == "NIFTY" else 1000
        max_d = 700 if symbol == "NIFTY" else 1600
        cw_k, cw_info = find_wing(cmap, ce_k, "CE", tgt_d, max_d)
        pw_k, pw_info = find_wing(cmap, pe_k, "PE", tgt_d, max_d)
        if not cw_info or not pw_info:
            log(f"ABORT {tag}: Missing protective CE or PE wing (cw={cw_k}, pw={pw_k}) — ZERO naked shorts allowed!")
            self.dstate["entered"][tag] = True
            self._save_local_state()
            return

        # Verify EXACT Upstox NRML ("D") combined basket margin (existing open legs + new basket) — FAIL CLOSED if API fails!
        free_margin = self._free_margin_now()
        existing_basket = [
            {"instrument_key": l["key"], "quantity": l["qty"], "transaction_type": l["side"], "product": PRODUCT_TYPE}
            for l in self.dstate.get("open_legs", [])
        ]
        chosen_lots = 0
        chosen_req_margin = 0.0
        for try_lots in range(4, 0, -1):
            q_try = try_lots * lot_sz
            basket = existing_basket + [
                {"instrument_key": cw_info["key"], "quantity": q_try, "transaction_type": "BUY", "product": PRODUCT_TYPE},
                {"instrument_key": pw_info["key"], "quantity": q_try, "transaction_type": "BUY", "product": PRODUCT_TYPE},
                {"instrument_key": ce_info["key"], "quantity": q_try, "transaction_type": "SELL", "product": PRODUCT_TYPE},
                {"instrument_key": pe_info["key"], "quantity": q_try, "transaction_type": "SELL", "product": PRODUCT_TYPE},
            ]
            req_m, _fin_m = self.upstox.get_basket_margin(basket)
            if req_m <= 0:
                log(f"ABORT {tag}: Upstox /v2/charges/margin returned 0/error — failing closed (no hardcoded margin bypass!)")
                self.dstate["entered"][tag] = True
                self._save_local_state()
                return
            if req_m <= float(self.pf["cash"]) * SEBI_MARGIN_CAP_PCT and req_m <= (free_margin + float(self.dstate.get("margin_used", 0.0))) * SEBI_MARGIN_CAP_PCT:
                chosen_lots = try_lots
                chosen_req_margin = req_m
                break

        if chosen_lots <= 0:
            log(f"REJECTED {tag}: Upstox NRML required margin exceeds 85% cap (cash ₹{self.pf['cash']:,.0f}, free ₹{free_margin:,.0f})")
            self.dstate["entered"][tag] = True
            self._save_local_state()
            return

        qty = chosen_lots * lot_sz
        self.dstate["margin_used"] = round(chosen_req_margin, 2)
        self.dstate["peak_margin_used"] = round(max(float(self.dstate.get("peak_margin_used", 0.0)), chosen_req_margin), 2)
        log(f"UPSTOX NRML MARGIN APPROVED {tag}: {chosen_lots} lot(s) (q={qty}) | Required=₹{chosen_req_margin:,.0f} | Cash=₹{self.pf['cash']:,.0f}")

        # Lock entered[tag] BEFORE opening leg 1 so a mid-entry crash can NEVER re-enter the whole straddle!
        self.dstate["entered"][tag] = True
        self._save_local_state()

        # STEP 2: BUY BOTH PROTECTIVE WINGS FIRST (exact live hedge order sequence!)
        for wk, winfo, ot in [(cw_k, cw_info, "CE"), (pw_k, pw_info, "PE")]:
            wfill = live_fill(winfo, "BUY", symbol)
            self._open_leg(f"{tag}_W{ot}", symbol, f"{symbol} {expiry} {wk}{ot}", winfo["key"], "BUY", qty,
                           wfill, None, None, exit_hhmm, sleeve, tag, "Step 1 Protective Wing (Upstox NRML Margin Verified)", quote=winfo)

        # STEP 3: SELL MAIN CE & PE LEGS AT LIVE BID
        for mk, minfo, ot in [(ce_k, ce_info, "CE"), (pe_k, pe_info, "PE")]:
            sfill = live_fill(minfo, "SELL", symbol)
            sl_px = sfill * (1.0 + sl_pct)
            self._open_leg(f"{tag}_{ot}", symbol, f"{symbol} {expiry} {mk}{ot}", minfo["key"], "SELL", qty,
                           sfill, sl_px, None, exit_hhmm, sleeve, tag, f"Step 2 Short {ot} ({int(sl_pct*100)}% SL @ ₹{sl_px:.1f})", quote=minfo)

        self._save_local_state()

    def _compute_morning_hl(self, symbol: str):
        if self.morning_hl[symbol] is not None:
            return self.morning_hl[symbol]
        key = NIFTY_KEY if symbol == "NIFTY" else SENSEX_KEY
        candles = self.upstox.get_intraday_1m(key)
        m_rows = [row for row in candles if "09:15" <= row[0][11:16] < "12:45"]
        # Require substantial morning bar coverage (>= 120 of 210 bars) before locking range!
        if len(m_rows) < 120:
            return None
        hi = max(float(row[2]) for row in m_rows)
        lo = min(float(row[3]) for row in m_rows)
        if hi > 0 and lo > 0:
            self.morning_hl[symbol] = (hi, lo)
            log(f"Morning Range (09:15-12:45) locked for {symbol}: High={hi:,.2f}, Low={lo:,.2f} ({len(m_rows)} bars)")
        return self.morning_hl[symbol]

    def _check_pm_breakout_buyer(self, symbol: str, expiry: str, spot: float):
        tag = f"{symbol}_PM_BUY"
        if self.dstate["entered"].get(tag):
            return
        hl = self._compute_morning_hl(symbol)
        if not hl or spot <= 0:
            return
        m_hi, m_lo = hl
        otype = "CE" if spot > m_hi * 1.0012 else ("PE" if spot < m_lo * 0.9988 else None)
        if otype is None:
            return
        step = 50 if symbol == "NIFTY" else 100
        lot_sz = 65 if symbol == "NIFTY" else 20
        atm = int(round(spot / step) * step)
        cmap = self.upstox.get_chain_map(NIFTY_KEY if symbol == "NIFTY" else SENSEX_KEY, expiry)
        info = cmap.get((atm, otype))
        if not info or not (8.0 <= info["ltp"] <= 180.0):
            return
        bfill = live_fill(info, "BUY", symbol)
        # Verify free unpledged cash covers upfront option buy premium!
        buy_cost = bfill * lot_sz + 40.0
        free_cash = self._free_margin_now()
        if buy_cost > free_cash:
            log(f"Skip {tag}: upfront option buy premium ₹{buy_cost:,.0f} exceeds free cash ₹{free_cash:,.0f}")
            self.dstate["entered"][tag] = True
            self._save_local_state()
            return
        self.dstate["entered"][tag] = True
        self._save_local_state()
        self._open_leg(tag, symbol, f"{symbol} {expiry} {atm}{otype}", info["key"], "BUY", lot_sz,
                       bfill, bfill * 0.65, bfill * 2.80, "15:15", f"FORTRESS {symbol} PM Buyer", tag,
                       f"Positive-Skew Breakout ({spot:,.1f} broke {'High '+str(round(m_hi,1)) if otype=='CE' else 'Low '+str(round(m_lo,1))})", quote=info)

    def _manage_open_legs(self, hhmm: str, force_kill: bool = False):
        if not self.dstate["open_legs"]:
            self.dstate["margin_used"] = 0.0
            return
        keys = list({leg["key"] for leg in self.dstate["open_legs"]})
        quotes = self.upstox.get_quotes(keys)

        # Real-broker peak-margin parity: ALWAYS process & exit SHORT legs BEFORE BUY wings!
        ordered_legs = sorted(self.dstate["open_legs"], key=lambda x: 0 if x["side"] == "SELL" else 1)
        still_open = []
        any_closed = False

        for idx, leg in enumerate(ordered_legs):
            q = quotes.get(leg["key"])
            if not q or q["ltp"] <= 0:
                if leg.get("force_exit_now"):
                    # Only settle at ₹0 if the option's expiry date in ticker is strictly BEFORE today (truly expired, NOT a live 401/429 outage!)
                    parts = str(leg.get("ticker", "")).split()
                    exp_s = parts[1] if len(parts) >= 2 and len(parts[1]) == 10 and parts[1][4] == "-" else ""
                    if exp_s and exp_s < self.today:
                        self.dstate["open_legs"] = still_open + ordered_legs[idx + 1:]
                        self._close_leg(leg, 0.0, f"Expired Prior-Day Carryover Settlement ({exp_s})")
                        any_closed = True
                        continue
                still_open.append(leg)
                continue
            ltp = q["ltp"]
            leg["last_px"] = ltp
            close_reason = None
            close_side = "BUY" if leg["side"] == "SELL" else "SELL"

            # Peak-margin invariant: NEVER close a protective BUY wing while its paired SELL leg is still open!
            has_short_sibling = (
                leg["side"] == "BUY"
                and any(l["group"] == leg["group"] and l["side"] == "SELL" for l in still_open)
            )

            if leg.get("force_exit_now"):
                if not has_short_sibling:
                    close_reason = "Immediate Prior-Day Carryover Exit"
            elif force_kill:
                if not has_short_sibling:
                    close_reason = "Daily -4% Kill-Switch Square-Off"
            elif hhmm >= "15:18" and leg["side"] == "BUY" and ltp > 0.50:
                if not has_short_sibling:
                    close_reason = "15:18 ITM Exercise STT Guard (Sell-to-Close Long Option)"
            elif hhmm >= leg["exit_hhmm"]:
                if not has_short_sibling:
                    close_reason = f"Scheduled EOD Square-Off @ {leg['exit_hhmm']} IST"
            elif leg["side"] == "SELL":
                if leg["sl_px"] and ltp >= leg["sl_px"]:
                    close_reason = f"Live SL Hit (LTP ₹{ltp:.2f} >= ₹{leg['sl_px']:.2f})"
                elif leg["tp_px"] and ltp <= leg["tp_px"]:
                    close_reason = f"Live TP Hit (LTP ₹{ltp:.2f} <= ₹{leg['tp_px']:.2f})"
            else:  # BUY (PM Buyer with SL/TP; wings have sl_px=None, tp_px=None)
                if leg["sl_px"] and ltp <= leg["sl_px"]:
                    close_reason = f"Live SL Hit (LTP ₹{ltp:.2f} <= ₹{leg['sl_px']:.2f})"
                elif leg["tp_px"] and ltp >= leg["tp_px"]:
                    close_reason = f"Live TP Hit (LTP ₹{ltp:.2f} >= ₹{leg['tp_px']:.2f})"

            if close_reason:
                bid_px = float(q.get("bid", 0.0) or 0.0)
                is_otm_dust_wing = (hhmm >= "15:15" and leg["side"] == "BUY" and (ltp <= 0.25 or (bid_px <= 0.10 and ltp <= 0.50)))
                xfill = 0.0 if is_otm_dust_wing else live_fill(q, close_side, leg["symbol"])
                if xfill == 0.0:
                    close_reason = "Expired Worthless OTM Wing @ ₹0.00 (₹0 Brokerage)"
                # Remove leg from dstate["open_legs"] BEFORE _close_leg() saves state (zero crash double-booking!)
                self.dstate["open_legs"] = still_open + ordered_legs[idx + 1:]
                self._close_leg(leg, xfill, close_reason, quote=q)
                any_closed = True
            else:
                still_open.append(leg)

        self.dstate["open_legs"] = still_open

        # Refresh exact live NRML blocked margin on leg close OR every 15 min while shorts are open (captures VIX/SPAN expansion!)
        now_ts = time.time()
        if not still_open:
            self.dstate["margin_used"] = 0.0
        elif any_closed or not self.dstate.get("margin_used") or (now_ts - self.last_margin_poll_ts >= 900):
            basket = [{"instrument_key": l["key"], "quantity": l["qty"], "transaction_type": l["side"], "product": PRODUCT_TYPE}
                      for l in still_open]
            has_short = any(l["side"] == "SELL" for l in still_open)
            if not has_short:
                self.dstate["margin_used"] = 0.0
            elif basket:
                rm, _fm = self.upstox.get_basket_margin(basket)
                if rm > 0:
                    self.dstate["margin_used"] = round(rm, 2)
                    self.dstate["peak_margin_used"] = round(max(float(self.dstate.get("peak_margin_used", 0.0)), rm), 2)
                    self.last_margin_poll_ts = now_ts

        # Daily -4% Kill-Switch check: runs EVEN WHEN still_open is empty (latches halted=True so no new afternoon entries!)
        upnl_still_open = sum(
            (l["entry_px"] - l["last_px"]) * l["qty"] if l["side"] == "SELL" else (l["last_px"] - l["entry_px"]) * l["qty"]
            for l in still_open
        )
        day_base = float(self.dstate.get("day_start_eq") or self.pf["initial_capital"])
        if (self.pf["cash"] + upnl_still_open - day_base) <= -(day_base * MAX_DAILY_LOSS_PCT):
            if not self.dstate.get("halted"):
                log(f"KILL-SWITCH TRIGGERED: Daily P&L breached -{MAX_DAILY_LOSS_PCT*100:.0f}% (eq ₹{self.pf['cash']+upnl_still_open:,.0f} vs base ₹{day_base:,.0f}) — halting new entries & squaring off!")
                self.dstate["halted"] = True
                self._save_local_state()
            if not force_kill and still_open:
                self._manage_open_legs(hhmm, force_kill=True)
                return

        self._save_local_state()

    def _manage_swing_overlays(self, hhmm: str, allow_new_entries: bool = True):
        """
        Manages dedicated `plan_swing` Sleeve (1.96 OOS Sharpe, 94.5% win rate, -4.5% OOS DD, 1-2 spreads/mo):
          1. NIFTY VIX-Spike Vol-Crush (+8% 3d VIX surge & EMA10 > EMA50, 1.0σ Bull Put Spread, 60% TP / 2x SL)
          2. BANKNIFTY Max Put-OI Wall (Close > 10D High & VIX >= 14.5, 800pt wing, 60% TP / 2x SL)
        Exits ALWAYS run even on macro blackout / halted days!
        """
        swings = self.pf_swing.get("open_swings", [])
        if swings:
            keys = list({l["key"] for sw in swings for l in sw["legs"]})
            quotes = self.upstox.get_quotes(keys)
            keep = []
            for sw in swings:
                cur_val = 0.0
                ok_q = True
                for leg in sw["legs"]:
                    q = quotes.get(leg["key"])
                    if not q or q["ltp"] <= 0:
                        ok_q = False; break
                    leg["last_px"] = q["ltp"]
                    cur_val += (q["ltp"] if leg["side"] == "SELL" else -q["ltp"]) * leg["qty"]
                is_exp = (self.today >= sw["expiry"] and hhmm >= "15:10")
                hit_tp = (ok_q and sw["init_credit"] > 0 and cur_val <= sw["init_credit"] * 0.40)
                hit_sl = (ok_q and sw["init_credit"] > 0 and cur_val >= sw["init_credit"] * 3.00)  # 2x credit max loss SL!
                if is_exp or hit_tp or hit_sl:
                    reason = "60% Early Profit-Take Hit!" if hit_tp else ("Swing Hard Stop-Loss (2x Credit)" if hit_sl else f"Expiry Settlement ({sw['expiry']})")
                    for leg in sorted(sw["legs"], key=lambda x: 0 if x["side"] == "SELL" else 1):
                        q = quotes.get(leg["key"], {"ltp": leg.get("last_px", 0.05), "bid": 0, "ask": 0})
                        cs = "BUY" if leg["side"] == "SELL" else "SELL"
                        is_otm_wing = (is_exp and leg["side"] == "BUY" and q["ltp"] <= 0.25)
                        xf = 0.0 if is_otm_wing else live_fill(q, cs, sw["symbol"])
                        if xf > 0:
                            self._record_order_audit(leg["key"], sw["symbol"], cs, leg["qty"], q, xf)
                        ch = 0.0 if xf == 0.0 else self.upstox.get_exact_brokerage(leg["key"], leg["qty"], cs, xf, product=PRODUCT_TYPE)
                        gross = (leg["entry_px"] - xf) * leg["qty"] if leg["side"] == "SELL" else (xf - leg["entry_px"]) * leg["qty"]
                        realized = gross - leg["entry_charges"] - ch
                        self.pf_swing["cash"] += gross - ch
                        self.pf_swing["realized_pnl"] += realized
                        self.pf_swing["total_charges"] += ch
                        self.pf_swing["total_trades"] += 1
                        if realized > 0: self.pf_swing["win_trades"] += 1
                        self._add_journal(f"CLOSE ({cs})", leg["ticker"], sw["sleeve"], leg["qty"], xf, ch, realized,
                                          f"[{now_ist().strftime('%H:%M:%S')}] {reason}", target_pf=self.pf_swing, plan_id="plan_swing")
                    log(f"CLOSED SWING {sw['tag']}: {reason}")
                    self.dirty = True
                else:
                    keep.append(sw)
            self.pf_swing["open_swings"] = keep
            self._save_local_state()

        if not allow_new_entries or not ("15:05" <= hhmm <= "15:12") or self.dstate["entered"].get("SWING_CHECKED"):
            return
        self.dstate["entered"]["SWING_CHECKED"] = True
        self._save_local_state()

        vix_c = self.upstox.get_daily_closes(VIX_KEY, 30, exclude_today=True)
        ltps = self.upstox.get_ltp([NIFTY_KEY, BANKNIFTY_KEY, VIX_KEY])
        vix_now = ltps.get(VIX_KEY, vix_c[-1] if vix_c else 0.0)
        # vix_c contains strictly COMPLETED prior days -> 3 trading days ago is vix_c[-3]
        vix_3d_ago = vix_c[-3] if len(vix_c) >= 3 else vix_now
        vix_chg3 = (vix_now / vix_3d_ago - 1.0) if vix_3d_ago > 0 else 0.0
        active_tags = {sw["tag"] for sw in self.pf_swing.get("open_swings", [])}

        # Overlay A: NIFTY VIX-Spike Volatility Crush (+8% 3d VIX surge & EMA10 > EMA50)
        if "NF_VIX_CRUSH" not in active_tags and vix_chg3 >= 0.08:
            nf_c = self.upstox.get_daily_closes(NIFTY_KEY, 120, exclude_today=True)
            sp_n = ltps.get(NIFTY_KEY, nf_c[-1] if nf_c else 0.0)
            if len(nf_c) >= 50 and sp_n > 0:
                s_nf = pd.Series(nf_c + [sp_n])
                if float(s_nf.ewm(span=10, adjust=False).mean().iloc[-1]) > float(s_nf.ewm(span=50, adjust=False).mean().iloc[-1]):
                    cands = [e for e in self.upstox.get_expiries(NIFTY_KEY) if 8 <= (datetime.strptime(e, "%Y-%m-%d").date() - now_ist().date()).days <= 20]
                    if cands:
                        exp = cands[0]
                        dte = (datetime.strptime(exp, "%Y-%m-%d").date() - now_ist().date()).days
                        dist = max(100, int(round(sp_n * (vix_now / 100.0) * ((dte / 365.0) ** 0.5) / 50.0) * 50))
                        atm = int(round(sp_n / 50.0) * 50)
                        ks, kb = atm - dist, atm - dist - 400
                        cmap = self.upstox.get_chain_map(NIFTY_KEY, exp)
                        si, bi = cmap.get((ks, "PE")), cmap.get((kb, "PE"))
                        if si and bi and si["ltp"] >= 5.0 and bi["ltp"] >= 1.5:
                            self._open_swing_spread("NF_VIX_CRUSH", "NIFTY", exp, ks, kb, si, bi, 65, "NIFTY VIX-Crush (TP60)", f"VIX +3d={vix_chg3*100:+.1f}% >= +8% | 1.0σ Bull Put")

        # Overlay B: BANKNIFTY Max Put-OI Wall (Close > 10-Day Completed High & VIX >= 14.5)
        if "BN_PUTWALL" not in active_tags and vix_now >= 14.5:
            bn_c = self.upstox.get_daily_closes(BANKNIFTY_KEY, 40, exclude_today=True)
            sp_b = ltps.get(BANKNIFTY_KEY, bn_c[-1] if bn_c else 0.0)
            # bn_c excludes today -> last 10 completed closes are bn_c[-10:] (includes yesterday!)
            if len(bn_c) >= 10 and sp_b > max(bn_c[-10:]):
                cands = [e for e in self.upstox.get_expiries(BANKNIFTY_KEY) if 8 <= (datetime.strptime(e, "%Y-%m-%d").date() - now_ist().date()).days <= 20]
                if cands:
                    exp = cands[0]
                    cmap = self.upstox.get_chain_map(BANKNIFTY_KEY, exp)
                    best = None
                    for (k, ot), info in cmap.items():
                        if ot == "PE" and (sp_b * 0.94 <= k <= sp_b * 0.992) and info["ltp"] >= 10.0:
                            if best is None or info["oi"] > best[1]:
                                best = (k, info["oi"], info)
                    if best:
                        ks, _, si = best
                        kb = ks - 800
                        bi = cmap.get((kb, "PE"))
                        if bi and bi["ltp"] >= 1.5:
                            self._open_swing_spread("BN_PUTWALL", "BANKNIFTY", exp, ks, kb, si, bi, 30, "BANKNIFTY PutWall (TP60)", f"BN > 10D High & VIX {vix_now:.1f} | Max Put-OI Wall")

    def _open_swing_spread(self, tag, symbol, exp, ks, kb, si, bi, lot_sz, sleeve, reason):
        used_sw = sum(float(sw.get("margin_used", 0.0)) for sw in self.pf_swing.get("open_swings", []))
        free_m = max(0.0, self.pf_swing["cash"] - used_sw)
        chosen_lots, chosen_m = 0, 0.0
        for try_l in [2, 1]:
            q = try_l * lot_sz
            rm, _fm = self.upstox.get_basket_margin([
                {"instrument_key": bi["key"], "quantity": q, "transaction_type": "BUY", "product": PRODUCT_TYPE},
                {"instrument_key": si["key"], "quantity": q, "transaction_type": "SELL", "product": PRODUCT_TYPE},
            ])
            if rm <= 0:
                log(f"ABORT SWING {tag}: Upstox /v2/charges/margin returned 0/error — failing closed!")
                return
            if rm <= free_m * SEBI_MARGIN_CAP_PCT:
                chosen_lots, chosen_m = try_l, rm
                break
        if chosen_lots <= 0:
            log(f"Swing {tag} skipped — insufficient free swing margin (free ₹{free_m:,.0f})")
            return
        qty = chosen_lots * lot_sz
        bf, sf = live_fill(bi, "BUY", symbol), live_fill(si, "SELL", symbol)
        self._record_order_audit(bi["key"], symbol, "BUY", qty, bi, bf)
        self._record_order_audit(si["key"], symbol, "SELL", qty, si, sf)
        cb = self.upstox.get_exact_brokerage(bi["key"], qty, "BUY", bf, product=PRODUCT_TYPE)
        cs = self.upstox.get_exact_brokerage(si["key"], qty, "SELL", sf, product=PRODUCT_TYPE)
        self.pf_swing["cash"] -= (cb + cs)
        self.pf_swing["total_charges"] += (cb + cs)
        legs = [
            {"ticker": f"{symbol} {exp} {kb}PE", "key": bi["key"], "side": "BUY", "qty": qty, "entry_px": bf, "last_px": bf, "entry_charges": cb},
            {"ticker": f"{symbol} {exp} {ks}PE", "key": si["key"], "side": "SELL", "qty": qty, "entry_px": sf, "last_px": sf, "entry_charges": cs},
        ]
        self.pf_swing["open_swings"].append({"tag": tag, "symbol": symbol, "expiry": exp, "sleeve": sleeve, "init_credit": (sf - bf) * qty, "margin_used": chosen_m, "legs": legs})
        self._add_journal("BUY (Swing Wing)", legs[0]["ticker"], sleeve, qty, bf, cb, None, f"Step 1 Swing Hedge — {reason}", target_pf=self.pf_swing, plan_id="plan_swing")
        self._add_journal("SELL (Swing)", legs[1]["ticker"], sleeve, qty, sf, cs, None, f"Step 2 Swing Short — {reason}", target_pf=self.pf_swing, plan_id="plan_swing")
        log(f"OPENED SWING {tag}: {chosen_lots}L {symbol} {exp} -{ks}PE/+{kb}PE | Required Margin ₹{chosen_m:,.0f}")
        self.dirty = True
        self._save_local_state()

    def _update_s4_equity_mtm(self, s4_pf: dict, spot_n: float):
        """Marks `plan_s4` NSE equity holdings to market over native IPv6 Upstox API (zero Yahoo dependency!)."""
        if not s4_pf or not os.path.exists(NSE_EQ_KEYS_FILE):
            return
        try:
            kmap = json.load(open(NSE_EQ_KEYS_FILE))
            holdings = s4_pf.get("holdings") or {}
            sym_to_key = {sym: kmap[sym] for sym in holdings if sym in kmap}
            if not sym_to_key:
                return
            ltps = self.upstox.get_ltp(list(sym_to_key.values()))
            inv, upnl_tot = 0.0, 0.0
            for sym, h in holdings.items():
                key = sym_to_key.get(sym)
                lp = ltps.get(key, 0.0) if key else 0.0
                if lp > 0:
                    h["last_price"] = round(lp, 2)
                    h["market_value"] = round(h["qty"] * lp, 2)
                    h["unrealized_pnl"] = round(h["market_value"] - h["qty"] * h["avg_price"], 2)
                    h["unrealized_pct"] = round(((lp / h["avg_price"]) - 1.0) * 100.0, 2) if h["avg_price"] > 0 else 0.0
                inv += float(h.get("market_value", 0.0))
                upnl_tot += float(h.get("unrealized_pnl", 0.0))
            eq_now = float(s4_pf["cash"]) + inv
            n_start = float(s4_pf.get("nifty_start") or 25320.0)
            snap = {
                "date": self.today, "equity": round(eq_now, 0), "cash": round(float(s4_pf["cash"]), 0),
                "invested": round(inv, 0), "unrealized_pnl": round(upnl_tot, 0),
                "realized_pnl": round(float(s4_pf.get("realized_pnl", 0.0)), 0),
                "total_charges": round(float(s4_pf.get("total_charges", 0.0)), 0),
                "return_pct": round((eq_now / float(s4_pf.get("initial_capital", INITIAL_CAPITAL)) - 1.0) * 100.0, 2),
                "nifty_pct": round((spot_n / n_start - 1.0) * 100.0, 2) if (n_start > 0 and spot_n > 0) else 0.0,
            }
            eh = s4_pf.setdefault("equity_history", [])
            if eh and eh[-1]["date"] == self.today:
                eh[-1] = snap
            else:
                eh.append(snap)
            s4_pf["last_processed_date"] = self.today
            log(f"Updated Plan S4 Equity EOD via Upstox IPv6: ₹{eq_now:,.0f} ({snap['return_pct']:+.2f}%)")
        except Exception as e:
            log(f"S4 EOD MTM skip: {e}")

    def _sync_to_github(self, spot_n: float, spot_s: float, vix: float, force: bool = False, finalize: bool = False):
        now_ts = time.time()
        interval = PUSH_INTERVAL_SECS
        if not force and not self.dirty and (now_ts - self.last_push_ts) < interval:
            return
        # 1. Build Intraday Options holdings (`plan_opt4_1m`)
        holdings = {}
        upnl_tot = 0.0
        for leg in self.dstate["open_legs"]:
            qty = leg["qty"]
            ep, lp = leg["entry_px"], leg["last_px"]
            upnl = (ep - lp) * qty if leg["side"] == "SELL" else (lp - ep) * qty
            mv = lp * qty if leg["side"] == "BUY" else (ep * qty + upnl)
            upct = ((upnl / (ep * qty)) * 100.0) if (ep * qty) > 0 else 0.0
            upnl_tot += upnl
            holdings[leg["ticker"]] = {
                "side": leg["side"], "qty": qty, "avg_price": ep, "last_price": lp,
                "sl_px": leg.get("sl_px"), "tp_px": leg.get("tp_px"), "exit_hhmm": leg.get("exit_hhmm"),
                "market_value": round(mv, 2), "unrealized_pnl": round(upnl, 2),
                "unrealized_pct": round(upct, 2), "sleeve": leg["sleeve"], "rank": None,
            }

        eq_now = self.pf["cash"] + upnl_tot
        margin_used = float(self.dstate.get("margin_used", 0.0)) if self.dstate["open_legs"] else 0.0
        free_margin = max(0.0, eq_now - margin_used)
        self.pf["holdings"] = holdings
        snap = {
            "date": self.today, "equity": round(eq_now, 0), "cash": round(self.pf["cash"], 0),
            "margin_used": round(margin_used, 0), "free_margin": round(free_margin, 0),
            "invested": round(margin_used if margin_used > 0 else sum(h["market_value"] for h in holdings.values()), 0),
            "unrealized_pnl": round(upnl_tot, 0), "realized_pnl": round(self.pf["realized_pnl"], 0),
            "total_charges": round(self.pf["total_charges"], 0),
            "return_pct": round((eq_now / self.pf["initial_capital"] - 1.0) * 100.0, 2),
            "nifty_pct": round((spot_n / self.pf["nifty_start"] - 1.0) * 100.0, 2) if (self.pf.get("nifty_start", 0) > 0 and spot_n > 0) else 0.0,
        }
        if self.pf["equity_history"] and self.pf["equity_history"][-1]["date"] == self.today:
            self.pf["equity_history"][-1] = snap
        else:
            self.pf["equity_history"].append(snap)

        # 2. Build Swing Options holdings (`plan_swing`)
        sw_holdings = {}
        sw_upnl, sw_margin = 0.0, 0.0
        for sw in self.pf_swing.get("open_swings", []):
            sw_margin += float(sw.get("margin_used", 0.0))
            for leg in sw["legs"]:
                qty = leg["qty"]
                ep, lp = leg["entry_px"], leg.get("last_px", leg["entry_px"])
                u = (ep - lp) * qty if leg["side"] == "SELL" else (lp - ep) * qty
                mv = lp * qty if leg["side"] == "BUY" else (ep * qty + u)
                upct = ((u / (ep * qty)) * 100.0) if (ep * qty) > 0 else 0.0
                sw_upnl += u
                sw_holdings[leg["ticker"]] = {
                    "side": leg["side"], "qty": qty, "avg_price": ep, "last_price": lp,
                    "sl_px": None, "tp_px": round(ep * 0.40, 2) if leg["side"] == "SELL" else None,
                    "exit_hhmm": sw["expiry"], "market_value": round(mv, 2), "unrealized_pnl": round(u, 2),
                    "unrealized_pct": round(upct, 2), "sleeve": sw["sleeve"], "rank": None,
                }
        sw_eq = self.pf_swing["cash"] + sw_upnl
        self.pf_swing["holdings"] = sw_holdings
        sw_snap = {
            "date": self.today, "equity": round(sw_eq, 0), "cash": round(self.pf_swing["cash"], 0),
            "margin_used": round(sw_margin, 0), "free_margin": round(max(0.0, sw_eq - sw_margin), 0),
            "invested": round(sw_margin, 0), "unrealized_pnl": round(sw_upnl, 0),
            "realized_pnl": round(self.pf_swing["realized_pnl"], 0),
            "total_charges": round(self.pf_swing["total_charges"], 0),
            "return_pct": round((sw_eq / self.pf_swing["initial_capital"] - 1.0) * 100.0, 2),
            "nifty_pct": round((spot_n / self.pf_swing.get("nifty_start", 25320.0) - 1.0) * 100.0, 2) if spot_n > 0 else 0.0,
        }
        if self.pf_swing["equity_history"] and self.pf_swing["equity_history"][-1]["date"] == self.today:
            self.pf_swing["equity_history"][-1] = sw_snap
        else:
            self.pf_swing["equity_history"].append(sw_snap)
        n_sw = len(self.pf_swing.get("open_swings", []))
        self.pf_swing["status_note"] = (
            f"ACTIVE ({n_sw} hedged spread open, MTM ₹{sw_upnl:+,.0f}) — 60% early profit-take active."
            if n_sw else
            f"WAITING (VIX {vix:.2f}) — Scans daily at 15:05 IST for NIFTY VIX-Crush (+8% 3d surge) or BN PutWall (VIX >= 14.5 & >10D High). Idle cash earns 5.5% LiquidBees."
        )

        t_str = now_ist().strftime("%H:%M IST")
        if finalize:
            self.pf["last_processed_date"] = self.today
            self.pf_swing["last_processed_date"] = self.today
            self.pf["status_note"] = (
                f"GCP LIVE COMPLETE ({self.today} @ {t_str}) — 100% Hedged, Flat Overnight in LiquidBees. "
                f"Equity: ₹{eq_now:,.0f} ({snap['return_pct']:+.2f}%) | Trades: {self.pf['total_trades']} ({self.pf['win_trades']} wins) | Exact Upstox Charges: ₹{self.pf['total_charges']:,.2f}."
            )
            msg = f"GCP FORTRESS EOD ({self.today}): ₹{eq_now:,.0f} ({snap['return_pct']:+.2f}%)"
        else:
            n_open = len(self.dstate["open_legs"])
            self.pf["status_note"] = (
                f"GCP LIVE ({t_str} · NIFTY {spot_n:,.1f} · SENSEX {spot_s:,.1f} · VIX {vix:.2f}) — "
                f"{n_open} hedged leg(s) open (MTM ₹{upnl_tot:+,.0f}) | 15m sync + instant trade publish."
            )
            msg = f"GCP FORTRESS Live ({t_str}): {n_open} legs, MTM ₹{upnl_tot:+,.0f}"

        # Attach latest local daily audit scorecard if present (zero race conditions!)
        aud_p = os.path.join(ROOT_DIR, "audits", f"audit_{self.today}.json")
        if os.path.exists(aud_p):
            try:
                self.pf["daily_audit"] = json.load(open(aud_p))
            except Exception:
                pass

        # Fetch latest GitHub paper_state.json, keep ONLY our 3 clean sleeves (`plan_opt4_1m`, `plan_swing`, `plan_s4`)
        try:
            full_state = self.gh.fetch_paper_state()
            s4_pf = full_state.get("portfolios", {}).get("plan_s4")
            if finalize and s4_pf:
                self._update_s4_equity_mtm(s4_pf, spot_n)
            clean_ports = {
                "plan_opt4_1m": self.pf,
                "plan_swing": self.pf_swing,
            }
            if s4_pf:
                clean_ports["plan_s4"] = s4_pf
            full_state["portfolios"] = clean_ports
            full_state["last_updated_ist"] = now_ist().strftime("%Y-%m-%d %H:%M IST")
            if self.gh.push_paper_state(full_state, msg):
                self.last_push_ts = now_ts
                self.dirty = False
                return True
        except Exception as e:
            log(f"Sync failed: {e}")
        return False

    def _verify_eod_flat_and_reconcile(self):
        """Safeguard 4: Verifies zero open intraday/ITM legs + reconciles against Upstox live /positions."""
        recon = self.upstox.get_broker_positions()
        self.dstate["broker_reconcile"] = recon
        n_local = len(self.dstate.get("open_legs", []))
        if n_local == 0 and (not recon["available"] or recon["open_count"] == 0):
            self.dstate["itm_exercise_guard"] = {
                "verified": True,
                "checked_at": now_ist().strftime("%H:%M:%S"),
                "detail": f"0 intraday legs open (no ITM exercise STT risk) · {recon['note']}",
            }
        else:
            self.dstate["itm_exercise_guard"] = {
                "verified": False,
                "checked_at": now_ist().strftime("%H:%M:%S"),
                "detail": f"ALERT: local_open={n_local}, broker_open={recon['open_count']} ({recon['note']})",
            }
        self.dstate["otr_stats"] = dict(self.upstox.stats)
        self._save_local_state()
        log(f"EOD FLAT & RECONCILE: {self.dstate['itm_exercise_guard']['detail']}")

    def run_loop(self):
        if self.is_holiday:
            log("Exchange holiday confirmed — exiting cleanly without trading.")
            return

        # Immediate heartbeat push on startup so dashboard reflects LIVE GCP connection!
        ltps = self.upstox.get_ltp([NIFTY_KEY, SENSEX_KEY, VIX_KEY])
        self._sync_to_github(ltps.get(NIFTY_KEY, 0), ltps.get(SENSEX_KEY, 0), ltps.get(VIX_KEY, 0), force=True)

        while self.running:
            now = now_ist()
            hhmm = now.strftime("%H:%M")

            # Stop cleanly after 15:23 IST ONLY once all open intraday legs are confirmed closed (retry until 15:29!)
            if hhmm >= "15:23":
                if not self.dstate.get("finalized"):
                    self._manage_open_legs("15:25")
                    self._manage_swing_overlays("15:25", allow_new_entries=False)
                    if self.dstate.get("open_legs") and hhmm < "15:29":
                        log(f"WARNING: {len(self.dstate['open_legs'])} leg(s) still open at {hhmm} — retrying square-off before finalizing!")
                        time.sleep(POLL_SECS)
                        continue
                    self._verify_eod_flat_and_reconcile()
                    # Accrue daily LiquidBees interest ONCE per day (idempotent across mid-finalize retries!)
                    if self.dstate.get("yield_accrued_date") != self.today:
                        y_intra = round(max(0.0, self.pf["cash"] * 0.90) * (LIQUIDBEES_YIELD / 252.0), 2)
                        self.pf["cash"] += y_intra
                        self.pf["liquid_yield_total"] = round(float(self.pf.get("liquid_yield_total", 0.0)) + y_intra, 2)
                        sw_used = sum(float(sw.get("margin_used", 0.0)) for sw in self.pf_swing.get("open_swings", []))
                        y_sw = round(max(0.0, (self.pf_swing["cash"] - sw_used) * 0.90) * (LIQUIDBEES_YIELD / 252.0), 2)
                        self.pf_swing["cash"] += y_sw
                        self.pf_swing["liquid_yield_total"] = round(float(self.pf_swing.get("liquid_yield_total", 0.0)) + y_sw, 2)
                        self.dstate["yield_accrued_date"] = self.today
                        self._save_local_state()
                    ltps = self.upstox.get_ltp([NIFTY_KEY, SENSEX_KEY, VIX_KEY])
                    pushed = self._sync_to_github(ltps.get(NIFTY_KEY, 0), ltps.get(SENSEX_KEY, 0), ltps.get(VIX_KEY, 0), force=True, finalize=True)
                    if not pushed and hhmm < "15:29":
                        log("Finalize GitHub push failed — retrying before exit...")
                        time.sleep(10)
                        continue
                    self.dstate["finalized"] = True
                    self._save_local_state()
                log("Market closed & finalized. Daemon exiting cleanly for today.")
                break

            if hhmm < "09:15":
                time.sleep(20)
                continue

            # NOTE: `halted` blocks ONLY new entries — position management, SL/TP, swing exits, and sync ALWAYS run!
            try:
                self._refresh_reference_data()
                ltps = self.upstox.get_ltp([NIFTY_KEY, SENSEX_KEY, VIX_KEY])
                sp_n, sp_s, vix = ltps.get(NIFTY_KEY, 0.0), ltps.get(SENSEX_KEY, 0.0), ltps.get(VIX_KEY, 0.0)

                # Fail-closed shock check (LATCHES for the entire day once triggered!)
                ref_ok = (self.prev_close["NIFTY"] > 0 and self.prev_close["SENSEX"] > 0 and sp_n > 0 and sp_s > 0 and vix > 0)
                nf_mv = abs(sp_n / self.prev_close["NIFTY"] - 1.0) if (self.prev_close["NIFTY"] > 0 and sp_n > 0) else 0.0
                sx_mv = abs(sp_s / self.prev_close["SENSEX"] - 1.0) if (self.prev_close["SENSEX"] > 0 and sp_s > 0) else 0.0
                already_shocked = bool(self.dstate.get("event_guard", {}).get("shock_triggered"))
                vol_shock = already_shocked or (vix >= SHOCK_VIX_LIMIT) or (max(nf_mv, sx_mv) >= SHOCK_MOVE_PCT)
                if vol_shock and not already_shocked:
                    self.dstate["event_guard"] = {
                        "mode": f"SHOCK_PAUSE (VIX={vix:.1f}, Move={max(nf_mv,sx_mv)*100:.2f}%)",
                        "shock_triggered": True,
                    }
                    self._save_local_state()
                    log(f"VOLATILITY SHOCK GUARD LATCHED: VIX={vix:.2f}, Move={max(nf_mv,sx_mv)*100:.2f}% — pausing all new short-option entries for the rest of today!")

                allow_new_entries = (not self.dstate.get("halted")) and (int(self.upstox.stats.get("order_rejections", 0)) < MAX_ORDER_REJECTIONS_PER_DAY)
                allow_short_sell = allow_new_entries and ref_ok and (not self.is_macro_blackout) and (not vol_shock)
                straddle_win = ("10:30" <= hhmm <= "10:40") if self.is_rbi_mpc else ("09:20" <= hhmm <= "09:30")

                # 1. Entry Window: 09:20-09:30 Straddles on 0-DTE (delayed to 10:30 on RBI MPC; skipped on Budget/Shock/Halt!)
                if allow_short_sell and straddle_win:
                    if self.nse_open and self.n_is_0dte and not self.dstate["entered"].get("NIFTY_0920"):
                        self._enter_hedged_straddle_or_herozero("NIFTY_0920", "NIFTY", self.n_near, 0, 0.35, 95_000.0, 65, "15:15", "FORTRESS NIFTY 09:20")
                    if self.bse_open and self.s_is_0dte and not self.dstate["entered"].get("SENSEX_0920"):
                        self._enter_hedged_straddle_or_herozero("SENSEX_0920", "SENSEX", self.s_near, 0, 0.35, 155_000.0, 20, "15:15", "FORTRESS SENSEX 09:20")

                # 2. Entry Window: 13:00-13:10 SENSEX 0-DTE +/-400pt Hero-Zero (exits 15:15 IST — skipped on Budget/Shock/Halt!)
                if allow_short_sell and "13:00" <= hhmm <= "13:10" and self.bse_open and self.s_is_0dte and not self.dstate["entered"].get("SENSEX_1300"):
                    self._enter_hedged_straddle_or_herozero("SENSEX_1300", "SENSEX", self.s_near, 400, 3.00, 155_000.0, 20, "15:15", "FORTRESS SENSEX 13:00 (±400)")

                # 3. Entry Window: 12:45-14:30 Positive-Skew PM Breakout Option Buyer (defined-risk LONG option)
                if allow_new_entries and "12:45" <= hhmm <= "14:30":
                    if self.nse_open and self.n_is_0dte:
                        self._check_pm_breakout_buyer("NIFTY", self.n_near, sp_n)
                    if self.bse_open and self.s_is_0dte:
                        self._check_pm_breakout_buyer("SENSEX", self.s_near, sp_s)

                # 4. ALWAYS run Live SL / TP / EOD square-off check (even if halted or blackout!)
                self._manage_open_legs(hhmm)

                # 5. ALWAYS run Swing exits; new swing entries gated by ref_ok + blackout + shock + halt!
                self._manage_swing_overlays(hhmm, allow_new_entries=allow_short_sell)

                # 6. Push immediately on any trade or every 15 min
                self._sync_to_github(sp_n, sp_s, vix, force=False)

            except Exception as e:
                log(f"Loop error (recovering): {e}")

            time.sleep(POLL_SECS)


def main():
    # Single-instance process lock (prevents accidental double launch via cron + SSH!)
    lock_fd = open(LOCK_FILE, "w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_fd.write(str(os.getpid()))
        lock_fd.flush()
    except BlockingIOError:
        log("Another FORTRESS daemon instance is already running — exiting cleanly.")
        sys.exit(0)

    env = load_env()
    u_tok = env.get("UPSTOX_ACCESS_TOKEN") or env.get("UPSTOX_ANALYTICS_TOKEN", "")
    gh_tok = env.get("GH_TOKEN", "")
    if not u_tok or not gh_tok:
        log("Missing UPSTOX_ACCESS_TOKEN or GH_TOKEN in .env — exiting.")
        sys.exit(1)

    upstox = UpstoxLiveClient(u_tok)
    gh = GitHubNAT64Publisher(gh_tok)
    daemon = FortressLivePaperDaemon(upstox, gh)

    def handle_sig(sig, frame):
        log("Received shutdown signal — exiting cleanly.")
        daemon.running = False

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)
    daemon.run_loop()


if __name__ == "__main__":
    main()
