"""
kite_live_executor.py
---------------------
Stage B Production-Grade Zerodha Kite Connect v3 Live Execution Engine for FORTRESS-SEBI.

Safety Architecture (Zero Naked Options, Zero Duplicate Orders, Exchange-Held Stop-Losses):
  1. Double-Guarded Live Opt-In:
       Live order placement requires BOTH `--live` CLI flag AND `LIVE_TRADING_ENABLED=true`
       in `.env`, plus verified same-day Kite token with `NFO`, `BFO`, and `NRML` enabled.
  2. Official Daily Kite Instruments Master:
       Caches `GET /instruments/NFO` and `GET /instruments/BFO` daily so every contract uses
       live exchange `tradingsymbol`, `lot_size`, and `tick_size` (fails closed if unmapped).
  3. Idempotent Order Placement (Zero Blind Retries & Pre-POST Tag Deduplication):
       Attaches a deterministic alphanumeric `tag` (<=20 chars) to every order. Checks `GET /orders`
       BEFORE posting (prevents restart duplicates!) and after any 5xx/timeout (matching exchange,
       tradingsymbol, transaction_type & quantity). Distinct exit retries use unique monotonic tags.
  4. Wing-Fill-Confirmed Hedged Entry State Machine + Incremental Persistence:
       Phase 1: BUY CE + PE wings first -> require BOTH broker-confirmed `COMPLETE` (`filled == qty`)
                and `all_terminal=True`. Any partial/failed wing aborts shorts, unwinds filled wings,
                tracks any residual unwound qty, and books unwind costs cleanly.
       Phase 2: SELL CE + PE shorts only for exact wing-confirmed `qty` (persisting each fill via
                `on_leg_fill` callback immediately so a mid-entry crash never orphans a live position!).
       Phase 3: Immediately place broker-side protective `SL` limit orders on Zerodha for every filled short.
                If SL placement fails: safely cancels & reconciles all SL slices FIRST before squaring off
                ONLY the remaining uncovered short qty (never over-buys!).
  5. Race-Safe Exit with Cumulative Per-Order-ID Fill Accounting:
       Tracks `sl_accounted_qty: {order_id: qty}` per broker SL order ID so repeated partial exits NEVER
       double-count the same SL fill. Detects broker-side SL fills AND unexpected SL rejections/cancellations,
       and immediately re-places a protective SL if an exit fails/partials while short qty remains open.
  6. Unified Account-Wide Margin, 50:50 Collateral & Open-Order Reconciliation:
       Enforces SEBI's 50:50 rule (`effective_fo_margin = min(net, available_cash * 2.0)`) and reconciles
       BOTH net F&O positions AND live open orders at Zerodha so stale SLs can never go undetected.
"""

import os
import re
import csv
import io
import json
import time
import hashlib
from datetime import datetime, timezone, timedelta
import requests

IST = timezone(timedelta(hours=5, minutes=30))
KITE_BASE = "https://api.kite.trade"

MAX_API_RETRIES = 2
MAX_ORDER_REJECTIONS_PER_DAY = 3
MARKET_PROTECTION_PCT = 0.02
SL_LIMIT_COLLAR_PCT = 0.03
SEBI_MARGIN_CAP_PCT = 0.85
FREEZE_QTY = {"NIFTY": 1755, "BANKNIFTY": 600, "SENSEX": 1000}

TERMINAL_ORDER_STATUSES = {"COMPLETE", "REJECTED", "CANCELLED"}
OPEN_ORDER_STATUSES = {
    "OPEN", "TRIGGER PENDING", "PUT ORDER REQ RECEIVED", "VALIDATION PENDING",
    "OPEN PENDING", "MODIFY PENDING", "MODIFY VALIDATION PENDING", "CANCEL PENDING",
}


def now_ist() -> datetime:
    return datetime.now(IST)


def round_tick(price: float, tick: float = 0.05) -> float:
    t = float(tick) if (tick and float(tick) > 0) else 0.05
    return round(max(t, round(float(price) / t) * t), 2)


def is_within_sebi_otr_band(limit_px: float, ref_px: float) -> bool:
    """SEBI Apr 6, 2026 OTR exemption band for options: within +/-40% of LTP or Rs 20 (whichever is higher)."""
    if ref_px <= 0:
        return True
    band = max(20.0, float(ref_px) * 0.40)
    return abs(float(limit_px) - float(ref_px)) <= band + 1e-6


def compute_limit_price(quote: dict, side: str, symbol: str, tick: float = 0.05, escalation_step: int = 0) -> tuple:
    """
    Computes a freak-trade-safe marketable limit price rounded to exact contract `tick`.
    `escalation_step` (0, 1, 2) widens the collar for exit/unwind retries while STAYING strictly
    inside SEBI's +/-40% or Rs 20 OTR-exempt band!
    Returns (limit_px: float, otr_exempt: bool).
    """
    ltp = float(quote.get("ltp", 0.0) or 0.0)
    bid = float(quote.get("bid", 0.0) or 0.0)
    ask = float(quote.get("ask", 0.0) or 0.0)
    ref = ltp if ltp > 0 else (ask if side == "BUY" else bid)
    if ref <= 0:
        return round_tick(tick, tick), True

    pct = MARKET_PROTECTION_PCT * (1.0 + escalation_step * 1.5)  # 2% -> 5% -> 8%
    base_min = (1.00 if symbol == "NIFTY" else 2.00) * (1.0 + escalation_step)
    collar = max(base_min, ref * pct)
    max_band = max(20.0, ref * 0.40) * 0.95  # Keep safely inside SEBI OTR band

    if side == "BUY":
        base = ask if (ask > 0 and ask <= ref * 1.15) else ref
        raw = min(base + collar, ref + max_band)
        lim = round_tick(raw, tick)
    else:
        base = bid if (bid > 0 and bid >= ref * 0.85) else ref
        raw = max(tick, max(base - collar, ref - max_band))
        lim = round_tick(raw, tick)
    return lim, is_within_sebi_otr_band(lim, ref)


def compute_sl_trigger_and_limit(sl_px: float, ref_ltp: float, symbol: str, tick: float = 0.05) -> tuple:
    """
    Computes (trigger_price, limit_price, otr_exempt) for a BUY-to-cover protective SL limit order
    on a short option leg. Guarantees limit_price > trigger_price and verifies SEBI OTR band.
    """
    trig = round_tick(max(tick * 2, float(sl_px)), tick)
    collar = max(2.0 if symbol == "NIFTY" else 3.0, trig * SL_LIMIT_COLLAR_PCT)
    lim = round_tick(trig + collar, tick)
    if lim <= trig:
        lim = round_tick(trig + tick, tick)
    ref = max(float(ref_ltp or 0.0), trig)
    return trig, lim, is_within_sebi_otr_band(lim, ref)


def make_order_tag(date_str: str, leg_id: str, suffix: str = "E0") -> str:
    """
    Generates a deterministic, strictly alphanumeric Kite v3 order `tag` (<= 20 chars).
    Same (date_str, leg_id, suffix) ALWAYS produces the exact same tag for idempotent recovery.
    """
    clean_date = re.sub(r"[^0-9]", "", str(date_str))[-6:]  # YYMMDD
    raw_key = f"{date_str}|{leg_id}|{suffix}"
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:8].upper()
    clean_suf = re.sub(r"[^A-Za-z0-9]", "", str(suffix)).upper()[:4]
    tag = f"FS{clean_date}{clean_suf}{digest}"
    return tag[:20]


def slice_quantity(qty: int, symbol: str, lot_size: int) -> list:
    """Slices quantity into freeze-compliant, exact lot-size-aligned chunks."""
    q = int(qty)
    ls = max(1, int(lot_size))
    if q <= 0:
        return []
    raw_freeze = FREEZE_QTY.get(symbol, 900)
    max_slice = max(ls, (raw_freeze // ls) * ls)
    out = []
    while q > 0:
        sq = min(q, max_slice)
        out.append(sq)
        q -= sq
    return out


def parse_fortress_ticker(ticker: str):
    """
    Parses FORTRESS ticker format: '<SYMBOL> <YYYY-MM-DD> <STRIKE><CE|PE>'
    e.g. 'NIFTY 2026-12-29 25500CE' -> ('NIFTY', '2026-12-29', 25500, 'CE')
    """
    m = re.match(r"^(NIFTY|BANKNIFTY|SENSEX)\s+(\d{4}-\d{2}-\d{2})\s+(\d+)(CE|PE)$", str(ticker).strip())
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3)), m.group(4)


# ==============================================================================
# OFFICIAL DAILY KITE INSTRUMENTS MASTER MAPPER
# ==============================================================================
class KiteInstrumentMapper:
    """
    Maps (symbol, expiry_yyyy_mm_dd, strike_int, opt_type) -> official Zerodha Kite contract metadata:
      {"exchange": "NFO"|"BFO", "tradingsymbol": str, "lot_size": int, "tick_size": float, "instrument_token": int}
    """
    SUPPORTED_NAMES = {"NIFTY", "BANKNIFTY", "SENSEX"}

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self._by_spec = {}
        self._by_tsym = {}
        self.loaded_date = None

    def _cache_path(self, date_str: str) -> str:
        return os.path.join(self.cache_dir, f"kite_instruments_{date_str}.json")

    def load_from_csv_text(self, csv_text: str, exchange_filter: str = None) -> int:
        reader = csv.DictReader(io.StringIO(csv_text))
        added = 0
        for row in reader:
            seg = (row.get("segment") or "").strip().upper()
            exch = (row.get("exchange") or "").strip().upper()
            name = (row.get("name") or "").strip().upper()
            itype = (row.get("instrument_type") or "").strip().upper()
            if exchange_filter and exch != exchange_filter:
                continue
            if seg not in ("NFO-OPT", "BFO-OPT") or itype not in ("CE", "PE") or name not in self.SUPPORTED_NAMES:
                continue
            exp = (row.get("expiry") or "").strip()[:10]
            tsym = (row.get("tradingsymbol") or "").strip()
            if not exp or not tsym:
                continue
            try:
                strike = int(round(float(row.get("strike") or 0)))
                lot_size = int(round(float(row.get("lot_size") or 0)))
                tick_size = float(row.get("tick_size") or 0.05)
                inst_tok = int(row.get("instrument_token") or 0)
            except (TypeError, ValueError):
                continue
            if strike <= 0 or lot_size <= 0:
                continue
            rec = {
                "exchange": exch,
                "tradingsymbol": tsym,
                "name": name,
                "expiry": exp,
                "strike": strike,
                "instrument_type": itype,
                "lot_size": lot_size,
                "tick_size": tick_size if tick_size > 0 else 0.05,
                "instrument_token": inst_tok,
            }
            self._by_spec[(name, exp, strike, itype)] = rec
            self._by_tsym[(exch, tsym)] = rec
            added += 1
        return added

    def load_daily(self, kite_client, date_str: str, force_refresh: bool = False) -> bool:
        if not force_refresh and self.loaded_date == date_str and self._by_spec:
            return True
        cpath = self._cache_path(date_str)
        if not force_refresh and os.path.exists(cpath):
            try:
                with open(cpath, encoding="utf-8") as f:
                    rows = json.load(f)
                self._by_spec.clear()
                self._by_tsym.clear()
                for rec in rows:
                    self._by_spec[(rec["name"], rec["expiry"], int(rec["strike"]), rec["instrument_type"])] = rec
                    self._by_tsym[(rec["exchange"], rec["tradingsymbol"])] = rec
                if self._by_spec:
                    self.loaded_date = date_str
                    return True
            except Exception:
                pass

        self._by_spec.clear()
        self._by_tsym.clear()
        total = 0
        for exch in ("NFO", "BFO"):
            csv_txt = kite_client.fetch_instruments_csv(exch)
            if csv_txt:
                total += self.load_from_csv_text(csv_txt, exchange_filter=exch)
        if total <= 0:
            return False

        self.loaded_date = date_str
        try:
            tmp = f"{cpath}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(list(self._by_spec.values()), f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, cpath)
            for fn in os.listdir(self.cache_dir):
                if fn.startswith("kite_instruments_") and fn.endswith(".json") and fn != os.path.basename(cpath):
                    try:
                        os.remove(os.path.join(self.cache_dir, fn))
                    except OSError:
                        pass
        except Exception:
            pass
        return True

    def resolve(self, symbol: str, expiry: str, strike: int, opt_type: str):
        return self._by_spec.get((str(symbol).upper(), str(expiry)[:10], int(round(float(strike))), str(opt_type).upper()))

    def resolve_ticker(self, ticker: str):
        parsed = parse_fortress_ticker(ticker)
        if not parsed:
            return None
        return self.resolve(*parsed)

    def lookup_tradingsymbol(self, exchange: str, tradingsymbol: str):
        return self._by_tsym.get((str(exchange).upper(), str(tradingsymbol)))


# ==============================================================================
# ZERODHA KITE CONNECT v3 HTTP CLIENT (IDEMPOTENT & OTR-SAFE)
# ==============================================================================
class KiteLiveClient:
    def __init__(self, api_key: str, access_token: str, *, log_fn=None):
        self.api_key = api_key
        self.access_token = access_token
        self._log = log_fn or (lambda msg: print(f"[KITE] {msg}", flush=True))
        self.s = requests.Session()
        self.s.headers.update({
            "X-Kite-Version": "3",
            "Authorization": f"token {api_key}:{access_token}",
        })
        self.stats = {
            "api_retries": 0,
            "rate_limits_429": 0,
            "timeouts_5xx": 0,
            "orders_sent": 0,
            "orders_filled": 0,
            "order_rejections": 0,
            "auth_errors": 0,
            "idempotent_recoveries": 0,
        }

    def _get(self, path: str, *, timeout: int = 10, params: dict = None):
        """Idempotent GET with strict MAX_API_RETRIES=2 on 429/5xx/network errors; NEVER retries 400/401/403."""
        url = f"{KITE_BASE}{path}"
        attempts = 1 + MAX_API_RETRIES
        last_resp = None
        for attempt in range(attempts):
            try:
                r = self.s.request("GET", url, params=params, timeout=timeout)
                last_resp = r
                if r.status_code == 200:
                    return r
                if r.status_code == 429:
                    self.stats["rate_limits_429"] += 1
                elif r.status_code in (502, 503, 504):
                    self.stats["timeouts_5xx"] += 1
                else:
                    if r.status_code in (401, 403):
                        self.stats["auth_errors"] += 1
                        self._log(f"CRITICAL KITE AUTH ERROR HTTP {r.status_code} on GET {path}")
                    return r
            except requests.RequestException:
                self.stats["timeouts_5xx"] += 1
            if attempt < attempts - 1:
                self.stats["api_retries"] += 1
                time.sleep(0.6 * (2 ** attempt))
        return last_resp

    def verify_live_ready(self, require_exchanges=("NFO", "BFO"), require_products=("NRML",), token_date: str = "", today_str: str = "") -> dict:
        if not self.api_key or not self.access_token:
            return {"ok": False, "reason": "Missing KITE_API_KEY or KITE_ACCESS_TOKEN"}
        if token_date and today_str and token_date != today_str:
            return {"ok": False, "reason": f"Stale KITE_TOKEN_DATE ({token_date} != {today_str}) — complete morning OAuth login first!"}
        r = self._get("/user/profile", timeout=10)
        if r is None or r.status_code != 200:
            code = r.status_code if r is not None else "TIMEOUT"
            return {"ok": False, "reason": f"Kite /user/profile failed (HTTP {code}) — daily token expired or invalid"}
        prof = (r.json() or {}).get("data") or {}
        exchanges = {str(x).upper() for x in (prof.get("exchanges") or [])}
        products = {str(x).upper() for x in (prof.get("products") or [])}
        missing_ex = [x for x in require_exchanges if x not in exchanges]
        missing_pr = [x for x in require_products if x not in products]
        if missing_ex:
            return {"ok": False, "reason": f"Kite account missing required exchange segment(s): {', '.join(missing_ex)}", "profile": prof}
        if missing_pr:
            return {"ok": False, "reason": f"Kite account missing required product(s): {', '.join(missing_pr)}", "profile": prof}
        return {
            "ok": True,
            "user_id": prof.get("user_id", ""),
            "user_name": prof.get("user_name", ""),
            "exchanges": sorted(exchanges),
            "products": sorted(products),
            "reason": f"LIVE KITE VERIFIED ({prof.get('user_id')} · {', '.join(sorted(exchanges))})",
        }

    def fetch_instruments_csv(self, exchange: str) -> str:
        r = self._get(f"/instruments/{exchange}", timeout=25)
        if r is not None and r.status_code == 200 and r.text:
            return r.text
        return ""

    def get_equity_margins(self) -> dict:
        """Reads live Zerodha GET /user/margins/equity and enforces SEBI's 50:50 rule: min(net, available_cash * 2)."""
        r = self._get("/user/margins/equity", timeout=10)
        if r is None or r.status_code != 200:
            return {"ok": False, "available_cash": 0.0, "collateral": 0.0, "net": 0.0, "utilised": 0.0, "effective_fo_margin": 0.0}
        eq = (r.json() or {}).get("data") or {}
        av = eq.get("available") or {}
        ut = eq.get("utilised") or {}
        cash = float(av.get("cash", 0.0) or 0.0)
        live_bal = float(av.get("live_balance", cash) or cash)
        eff_cash = max(0.0, min(cash, live_bal) if cash > 0 and live_bal > 0 else max(cash, live_bal))
        col = max(0.0, float(av.get("collateral", 0.0) or 0.0))
        net = max(0.0, float(eq.get("net", 0.0) or 0.0))
        utilised = float(ut.get("debits", 0.0) or 0.0)
        effective_fo = min(net, eff_cash * 2.0)
        return {
            "ok": True,
            "available_cash": round(eff_cash, 2),
            "raw_cash": round(cash, 2),
            "collateral": round(col, 2),
            "net": round(net, 2),
            "utilised": round(utilised, 2),
            "effective_fo_margin": round(effective_fo, 2),
        }

    def get_positions(self) -> dict:
        r = self._get("/portfolio/positions", timeout=10)
        if r is None or r.status_code != 200:
            code = r.status_code if r is not None else "TIMEOUT"
            return {"available": False, "open_count": 0, "positions": [], "all_fo_positions": [], "day_mtm": 0.0, "note": f"Kite /portfolio/positions failed ({code})"}
        data = (r.json() or {}).get("data") or {}
        net_rows = data.get("net") or []
        fo_rows = [p for p in net_rows if str(p.get("exchange", "")).upper() in ("NFO", "BFO")]
        open_fo = [p for p in fo_rows if int(p.get("quantity", 0) or 0) != 0]
        day_mtm = sum(float(p.get("pnl", 0.0) or 0.0) for p in fo_rows)
        return {
            "available": True,
            "open_count": len(open_fo),
            "positions": open_fo,
            "all_fo_positions": fo_rows,
            "day_mtm": round(day_mtm, 2),
            "note": f"Kite live positions verified ({len(open_fo)} open F&O)",
        }

    def get_orders(self) -> tuple:
        r = self._get("/orders", timeout=10)
        if r is None or r.status_code != 200:
            return False, []
        return True, (r.json() or {}).get("data") or []

    def get_order_latest(self, order_id: str) -> dict:
        r = self._get(f"/orders/{order_id}", timeout=10)
        if r is None or r.status_code != 200:
            return {}
        hist = (r.json() or {}).get("data") or []
        return hist[-1] if hist else {}

    def find_order_by_tag(self, tag: str, *, payload: dict = None) -> tuple:
        """
        Searches GET /orders for exact `tag`. If `payload` is provided, verifies matching
        exchange, tradingsymbol, transaction_type, and quantity so an unrelated order is NEVER adopted!
        Returns (query_ok: bool, order_dict_or_None).
        """
        ok, orders = self.get_orders()
        if not ok:
            return False, None
        matches = []
        for o in orders:
            if str(o.get("tag") or "") != tag:
                continue
            if payload:
                if (
                    str(o.get("exchange") or "").upper() != str(payload.get("exchange") or "").upper()
                    or str(o.get("tradingsymbol") or "") != str(payload.get("tradingsymbol") or "")
                    or str(o.get("transaction_type") or "").upper() != str(payload.get("transaction_type") or "").upper()
                    or int(o.get("quantity", 0) or 0) != int(payload.get("quantity", 0) or 0)
                ):
                    continue
            matches.append(o)
        if not matches:
            return True, None
        return True, matches[-1]

    def place_order_idempotent(self, payload: dict, *, pre_check_tag: bool = True) -> dict:
        """
        Places a regular order via POST /orders/regular with ZERO blind retries:
          1. Optional pre-POST `GET /orders` check for `tag` (blocks restart duplicates!).
          2. HTTP 400/401/403/422: NEVER retried (increments order_rejections; protects SEBI OTR!).
          3. HTTP 5xx / timeout: queries `GET /orders` TWICE (0.7s, 1.5s) by exact `tag` + contract + qty.
             - If found -> adopts existing `order_id` (ZERO duplicate order!).
             - If NOT found after ambiguous POST -> FAILS CLOSED (never blindly re-POSTs into a delayed OMS!).
        """
        tag = str(payload.get("tag") or "")
        if not tag or len(tag) > 20 or not tag.isalnum():
            raise ValueError(f"Invalid Kite order tag '{tag}' (must be 1..20 alphanumeric chars)")

        if pre_check_tag:
            q_ok, existing = self.find_order_by_tag(tag, payload=payload)
            if q_ok and existing and existing.get("order_id"):
                self.stats["idempotent_recoveries"] += 1
                self._log(f"PRE-POST DEDUP: tag={tag} already in order book as order_id={existing['order_id']} (0 duplicate!)")
                return {"ok": True, "order_id": str(existing["order_id"]), "recovered": True, "ambiguous": False, "error": ""}

        self.stats["orders_sent"] += 1
        try:
            r = self.s.request("POST", f"{KITE_BASE}/orders/regular", data=payload, timeout=10)
        except requests.RequestException as exc:
            self.stats["timeouts_5xx"] += 1
            self._log(f"POST /orders/regular network error for tag={tag} ({exc}) — reconciling GET /orders!")
            r = None

        if r is not None and r.status_code == 200:
            oid = str(((r.json() or {}).get("data") or {}).get("order_id") or "")
            if oid:
                return {"ok": True, "order_id": oid, "recovered": False, "ambiguous": False, "error": ""}
            return {"ok": False, "order_id": "", "recovered": False, "ambiguous": True, "error": "HTTP 200 missing order_id"}

        if r is not None and r.status_code not in (429, 500, 502, 503, 504):
            self.stats["order_rejections"] += 1
            if r.status_code in (401, 403):
                self.stats["auth_errors"] += 1
            err_txt = r.text[:200] if r.text else f"HTTP {r.status_code}"
            self._log(f"ORDER REJECTED (no retry) tag={tag} HTTP {r.status_code}: {err_txt}")
            return {"ok": False, "order_id": "", "recovered": False, "ambiguous": False, "error": err_txt}

        if r is not None and r.status_code == 429:
            self.stats["rate_limits_429"] += 1
        elif r is not None:
            self.stats["timeouts_5xx"] += 1

        # Ambiguous POST outcome -> check GET /orders TWICE; adopt if found, else FAIL CLOSED (ambiguous=True)!
        for wait_s in (0.7, 1.5):
            time.sleep(wait_s)
            q_ok, existing = self.find_order_by_tag(tag, payload=payload)
            if q_ok and existing and existing.get("order_id"):
                self.stats["idempotent_recoveries"] += 1
                self._log(f"IDEMPOTENT RECOVERY: tag={tag} accepted as order_id={existing['order_id']} (0 duplicates!)")
                return {"ok": True, "order_id": str(existing["order_id"]), "recovered": True, "ambiguous": False, "error": ""}

        self.stats["order_rejections"] += 1
        return {"ok": False, "order_id": "", "recovered": False, "ambiguous": True, "error": f"Ambiguous POST for tag={tag} not confirmed in GET /orders (fail-closed, no blind re-POST)"}

    def modify_order(self, order_id: str, *, price: float = None, trigger_price: float = None, order_type: str = None, quantity: int = None) -> bool:
        data = {}
        if price is not None:
            data["price"] = round(float(price), 2)
        if trigger_price is not None:
            data["trigger_price"] = round(float(trigger_price), 2)
        if order_type is not None:
            data["order_type"] = order_type
        if quantity is not None:
            data["quantity"] = int(quantity)
        try:
            r = self.s.request("PUT", f"{KITE_BASE}/orders/regular/{order_id}", data=data, timeout=10)
            return r is not None and r.status_code == 200
        except requests.RequestException:
            self.stats["timeouts_5xx"] += 1
            return False

    def cancel_order(self, order_id: str) -> bool:
        try:
            r = self.s.request("DELETE", f"{KITE_BASE}/orders/regular/{order_id}", timeout=10)
            return r is not None and r.status_code == 200
        except requests.RequestException:
            self.stats["timeouts_5xx"] += 1
            return False


def apply_sl_placement_result(leg: dict, sl_res: dict, date_str: str) -> dict:
    """
    Single unified handler for EVERY broker SL placement/re-placement result!
      - ALWAYS preserves any live `sl_order_ids` and stamps `sl_order_date = date_str` (never drops a live SL!).
      - ALWAYS merges `sl_accounted_qty` so cumulative fills are never double-counted.
      - IMMEDIATELY deducts any `immediately_filled_qty` from `leg["qty"]` so a fill-on-place SL is NEVER re-bought!
    Returns {"imm_filled_qty": int, "imm_avg_price": float, "fully_closed": bool}.
    """
    acc = dict(leg.get("sl_accounted_qty") or {})
    acc.update(sl_res.get("sl_accounted_qty") or {})
    leg["sl_accounted_qty"] = acc

    new_ids = list(sl_res.get("sl_order_ids") or [])
    if new_ids:
        # Preserve any existing live IDs alongside newly placed ones if partial failure kept them
        merged_ids = list(dict.fromkeys(list(leg.get("sl_order_ids") or []) + new_ids))
        leg["sl_order_ids"] = merged_ids
        leg["sl_order_date"] = date_str
    elif sl_res.get("sl_all_terminal"):
        leg["sl_order_ids"] = []

    imm_f = min(int(leg.get("qty", 0)), int(sl_res.get("immediately_filled_qty", 0) or 0))
    imm_px = float(sl_res.get("avg_price", 0.0) or 0.0)
    if imm_f > 0:
        leg["qty"] = max(0, int(leg["qty"]) - imm_f)
    fully_closed = (int(leg.get("qty", 0)) == 0)
    if fully_closed:
        leg["sl_order_ids"] = []
    return {"imm_filled_qty": imm_f, "imm_avg_price": imm_px, "fully_closed": fully_closed}


# ==============================================================================
# STAGE B HIGH-LEVEL SAFE EXECUTION ENGINE (WING-FIRST + BROKER SL + RECON)
# ==============================================================================
class KiteLiveExecutor:
    def __init__(
        self,
        kite: KiteLiveClient,
        mapper: KiteInstrumentMapper,
        *,
        poll_interval_secs: float = 0.5,
        fill_timeout_secs: float = 8.0,
        log_fn=None,
    ):
        self.kite = kite
        self.mapper = mapper
        self.poll_interval_secs = float(poll_interval_secs)
        self.fill_timeout_secs = float(fill_timeout_secs)
        self._log = log_fn or kite._log

    def _poll_until_terminal(self, order_id: str, timeout_secs: float) -> dict:
        deadline = time.monotonic() + max(0.0, float(timeout_secs))
        latest = {}
        while True:
            got = self.kite.get_order_latest(order_id)
            if got:
                latest = got
            st = str(latest.get("status") or "").upper()
            if st in TERMINAL_ORDER_STATUSES:
                return latest
            if time.monotonic() >= deadline:
                return latest
            time.sleep(self.poll_interval_secs)

    def execute_limit_order(
        self,
        contract: dict,
        side: str,
        qty: int,
        quote: dict,
        *,
        date_str: str,
        leg_id: str,
        suffix: str = "E0",
        escalate_on_timeout: bool = False,
        max_escalations: int = 2,
        quote_fn=None,
    ) -> dict:
        """
        Executes a freeze-sliced NRML Marketable-Limit order on Kite Connect v3.
        Tracks `all_terminal: bool` and `ambiguous: bool` explicitly so a failed cancel or status read
        is NEVER mistaken for `filled_qty == 0`!
        """
        symbol = contract["name"]
        lot_size = int(contract["lot_size"])
        tick = float(contract.get("tick_size") or 0.05)
        slices = slice_quantity(int(qty), symbol, lot_size)
        if not slices:
            return {
                "ok": False, "complete": False, "all_terminal": True, "ambiguous": False,
                "requested_qty": int(qty), "filled_qty": 0, "avg_price": 0.0,
                "order_ids": [], "limit_px": 0.0, "otr_exempt": True, "error": "Zero qty",
            }

        tot_filled = 0
        weighted_px_sum = 0.0
        order_ids = []
        last_err = ""
        first_lim, all_otr_exempt = 0.0, True
        all_terminal = True
        ambiguous = False

        for idx, sq in enumerate(slices):
            cur_q = (quote_fn() if callable(quote_fn) else None) or quote
            lim_px, otr_ok = compute_limit_price(cur_q, side, symbol, tick=tick, escalation_step=0)
            if idx == 0:
                first_lim = lim_px
            all_otr_exempt = all_otr_exempt and otr_ok
            if not otr_ok:
                last_err = f"Limit ₹{lim_px} outside SEBI OTR band"
                break

            tag = make_order_tag(date_str, leg_id, f"{suffix}S{idx}")
            payload = {
                "exchange": contract["exchange"],
                "tradingsymbol": contract["tradingsymbol"],
                "transaction_type": side,
                "order_type": "LIMIT",
                "quantity": int(sq),
                "price": lim_px,
                "product": "NRML",
                "validity": "DAY",
                "tag": tag,
            }
            placed = self.kite.place_order_idempotent(payload)
            if not placed["ok"]:
                last_err = placed["error"]
                if placed.get("ambiguous"):
                    ambiguous = True
                    all_terminal = False
                break

            oid = placed["order_id"]
            order_ids.append(oid)
            latest = self._poll_until_terminal(oid, self.fill_timeout_secs)
            st = str(latest.get("status") or "").upper()

            esc = 0
            while st not in TERMINAL_ORDER_STATUSES and escalate_on_timeout and esc < max_escalations:
                esc += 1
                fresh_q = (quote_fn() if callable(quote_fn) else None) or cur_q
                new_lim, new_otr = compute_limit_price(fresh_q, side, symbol, tick=tick, escalation_step=esc)
                if not new_otr:
                    break
                self._log(f"ESCALATE EXIT {contract['tradingsymbol']} oid={oid} step={esc} -> LIMIT ₹{new_lim:.2f}")
                self.kite.modify_order(oid, price=new_lim)
                latest = self._poll_until_terminal(oid, self.fill_timeout_secs)
                st = str(latest.get("status") or "").upper()

            if st not in TERMINAL_ORDER_STATUSES:
                self.kite.cancel_order(oid)
                latest = self._poll_until_terminal(oid, max(2.0, self.poll_interval_secs * 4))
                st = str(latest.get("status") or "").upper()

            if st not in TERMINAL_ORDER_STATUSES:
                # CRITICAL: Order could STILL be live on the exchange! Mark non-terminal & ambiguous!
                all_terminal = False
                ambiguous = True
                last_err = f"Order {oid} still non-terminal ({st or 'UNKNOWN'}) after cancel"

            fq = int(latest.get("filled_quantity", 0) or 0)
            ap = float(latest.get("average_price", 0.0) or 0.0)
            if fq > 0:
                tot_filled += fq
                weighted_px_sum += fq * ap
                self.kite.stats["orders_filled"] += 1
            if st == "REJECTED":
                self.kite.stats["order_rejections"] += 1
                last_err = str(latest.get("status_message") or "Broker rejected slice")
            elif fq < sq:
                if not last_err:
                    last_err = f"Partial/unfilled slice ({fq}/{sq}, status={st or 'UNKNOWN'})"
                break

        avg_px = round(weighted_px_sum / tot_filled, 2) if tot_filled > 0 else 0.0
        complete = (tot_filled == int(qty) and all_terminal)
        return {
            "ok": complete,
            "complete": complete,
            "all_terminal": all_terminal,
            "ambiguous": ambiguous,
            "requested_qty": int(qty),
            "filled_qty": tot_filled,
            "avg_price": avg_px,
            "order_ids": order_ids,
            "limit_px": first_lim,
            "otr_exempt": all_otr_exempt,
            "error": "" if complete else last_err,
        }

    def place_protective_sl(
        self,
        contract: dict,
        qty: int,
        sl_trigger_px: float,
        ref_ltp: float,
        *,
        date_str: str,
        leg_id: str,
        suffix_prefix: str = "SL",
    ) -> dict:
        """
        Places broker-side protective BUY `SL` limit order(s) at Zerodha for a short option leg.
        If any slice fails, safely reconciles & cancels earlier SL slices via `cancel_or_reconcile_sl`
        and returns `sl_all_terminal` + `immediately_filled_qty` + `sl_accounted_qty`!
        """
        symbol = contract["name"]
        lot_size = int(contract["lot_size"])
        tick = float(contract.get("tick_size") or 0.05)
        trig, lim, otr_ok = compute_sl_trigger_and_limit(sl_trigger_px, ref_ltp, symbol, tick=tick)
        if not otr_ok:
            return {
                "ok": False, "sl_all_terminal": True, "sl_order_ids": [], "sl_accounted_qty": {},
                "immediately_filled_qty": 0, "avg_price": 0.0, "error": f"SL limit ₹{lim} outside SEBI OTR band",
            }

        slices = slice_quantity(int(qty), symbol, lot_size)
        sl_oids = []
        accounted = {}
        imm_filled = 0
        w_sum = 0.0

        for idx, sq in enumerate(slices):
            tag = make_order_tag(date_str, leg_id, f"{suffix_prefix}{idx}")
            payload = {
                "exchange": contract["exchange"],
                "tradingsymbol": contract["tradingsymbol"],
                "transaction_type": "BUY",
                "order_type": "SL",
                "quantity": int(sq),
                "trigger_price": trig,
                "price": lim,
                "product": "NRML",
                "validity": "DAY",
                "tag": tag,
            }
            placed = self.kite.place_order_idempotent(payload)
            if not placed["ok"]:
                rec = self.cancel_or_reconcile_sl(sl_oids, accounted)
                amb = bool(placed.get("ambiguous"))
                tot_imm = imm_filled + rec["sl_filled_qty"]
                return {
                    "ok": False,
                    "sl_all_terminal": (rec["all_terminal"] and not amb),
                    "sl_order_ids": [] if (rec["all_terminal"] and not amb) else sl_oids,
                    "sl_accounted_qty": rec["sl_accounted_qty"],
                    "immediately_filled_qty": tot_imm,
                    "avg_price": rec["sl_avg_price"] if rec["sl_filled_qty"] > 0 else (round(w_sum / imm_filled, 2) if imm_filled > 0 else 0.0),
                    "error": placed["error"],
                }

            oid = placed["order_id"]
            latest = self.kite.get_order_latest(oid)
            st = str(latest.get("status") or "").upper()
            if st in ("REJECTED", "CANCELLED"):
                self.kite.stats["order_rejections"] += 1
                rec = self.cancel_or_reconcile_sl(sl_oids, accounted)
                fq_this = int(latest.get("filled_quantity", 0) or 0)
                tot_imm = imm_filled + rec["sl_filled_qty"] + fq_this
                return {
                    "ok": False,
                    "sl_all_terminal": rec["all_terminal"],
                    "sl_order_ids": [] if rec["all_terminal"] else sl_oids,
                    "sl_accounted_qty": rec["sl_accounted_qty"],
                    "immediately_filled_qty": tot_imm,
                    "avg_price": rec["sl_avg_price"],
                    "error": str(latest.get("status_message") or f"SL {st}"),
                }

            sl_oids.append(oid)
            fq = int(latest.get("filled_quantity", 0) or 0)
            ap = float(latest.get("average_price", 0.0) or 0.0)
            if fq > 0:
                accounted[oid] = fq
                imm_filled += fq
                w_sum += fq * ap

        return {
            "ok": True,
            "sl_all_terminal": False,
            "sl_order_ids": sl_oids,
            "sl_accounted_qty": accounted,
            "trigger_price": trig,
            "limit_price": lim,
            "immediately_filled_qty": imm_filled,
            "avg_price": round(w_sum / imm_filled, 2) if imm_filled > 0 else 0.0,
            "error": "",
        }

    def cancel_or_reconcile_sl(self, sl_order_ids: list, already_accounted: dict = None) -> dict:
        """
        RACE-SAFE BROKER SL CANCELLATION WITH DELTA FILL ACCOUNTING:
        Computes strictly NEW (`delta`) fills per order ID beyond `already_accounted`, so a retried
        partial exit can NEVER subtract the same SL fill twice!
        """
        acc = {str(k): int(v) for k, v in (already_accounted or {}).items()}
        if not sl_order_ids:
            return {"all_terminal": True, "sl_filled_qty": 0, "sl_avg_price": 0.0, "sl_accounted_qty": acc, "error": ""}

        delta_filled = 0
        w_sum = 0.0
        all_term = True
        errs = []

        for oid in [str(x) for x in sl_order_ids]:
            latest = self.kite.get_order_latest(oid)
            if not latest:
                all_term = False
                errs.append(f"Could not read SL order {oid}")
                continue
            st = str(latest.get("status") or "").upper()
            if st not in TERMINAL_ORDER_STATUSES:
                self.kite.cancel_order(oid)
                latest = self._poll_until_terminal(oid, max(2.5, self.poll_interval_secs * 5))
                st = str(latest.get("status") or "").upper()
            if st not in TERMINAL_ORDER_STATUSES:
                all_term = False
                errs.append(f"SL order {oid} still non-terminal ({st or 'UNKNOWN'})")
            cum_fq = int(latest.get("filled_quantity", 0) or 0)
            prev_fq = acc.get(oid, 0)
            new_fq = max(0, cum_fq - prev_fq)
            ap = float(latest.get("average_price", 0.0) or 0.0)
            if new_fq > 0:
                delta_filled += new_fq
                w_sum += new_fq * ap
                acc[oid] = cum_fq

        return {
            "all_terminal": all_term,
            "sl_filled_qty": delta_filled,
            "sl_avg_price": round(w_sum / delta_filled, 2) if delta_filled > 0 else 0.0,
            "sl_accounted_qty": acc,
            "error": "; ".join(errs),
        }

    def check_broker_sl_status(self, sl_order_ids: list, remaining_leg_qty: int, already_accounted: dict = None) -> dict:
        """
        Polls existing broker SL order(s) without cancelling them:
          - Computes strictly NEW (`delta_filled_qty`) beyond `already_accounted`.
          - Detects unexpected broker SL `REJECTED`/`CANCELLED` states (`sl_dead=True`) so daemon
            immediately re-places protection or exits instead of running naked!
        """
        acc = {str(k): int(v) for k, v in (already_accounted or {}).items()}
        if not sl_order_ids:
            return {"delta_filled_qty": 0, "avg_price": 0.0, "fully_filled": False, "sl_dead": False, "sl_accounted_qty": acc, "dead_reason": ""}

        delta_filled = 0
        w_sum = 0.0
        any_live = False
        dead_reasons = []

        for oid in [str(x) for x in sl_order_ids]:
            latest = self.kite.get_order_latest(oid)
            if not latest:
                any_live = True  # Unknown -> don't assume dead on transient read hiccup
                continue
            st = str(latest.get("status") or "").upper()
            cum_fq = int(latest.get("filled_quantity", 0) or 0)
            prev_fq = acc.get(oid, 0)
            new_fq = max(0, cum_fq - prev_fq)
            ap = float(latest.get("average_price", 0.0) or 0.0)
            if new_fq > 0:
                delta_filled += new_fq
                w_sum += new_fq * ap
                acc[oid] = cum_fq
            if st not in TERMINAL_ORDER_STATUSES:
                any_live = True
            elif st in ("REJECTED", "CANCELLED"):
                dead_reasons.append(f"{oid}:{st} ({latest.get('status_message') or ''})")

        fully_filled = (delta_filled >= int(remaining_leg_qty) and int(remaining_leg_qty) > 0)
        sl_dead = (not fully_filled and not any_live and len(dead_reasons) > 0)
        return {
            "delta_filled_qty": delta_filled,
            "avg_price": round(w_sum / delta_filled, 2) if delta_filled > 0 else 0.0,
            "fully_filled": fully_filled,
            "sl_dead": sl_dead,
            "sl_accounted_qty": acc,
            "dead_reason": "; ".join(dead_reasons),
        }

    def enter_hedged_straddle_live(
        self,
        *,
        tag: str,
        symbol: str,
        expiry: str,
        qty: int,
        cw_k: int, cw_info: dict,
        pw_k: int, pw_info: dict,
        ce_k: int, ce_info: dict,
        pe_k: int, pe_info: dict,
        sl_pct: float,
        date_str: str,
        on_leg_fill=None,
        on_leg_update=None,
        on_unwind_fill=None,
    ) -> dict:
        """
        WING-FILL-CONFIRMED LIVE ENTRY STATE MACHINE WITH INCREMENTAL PERSISTENCE:
          1. Resolve all 4 Kite contracts upfront (fail closed if ANY missing).
          2. BUY CE Wing + BUY PE Wing -> require BOTH `complete=True` (`filled == qty` AND `all_terminal`).
             If either fails/partials: unwind filled wings (only if terminal), book unwinds via `on_unwind_fill`,
             and KEEP any residual unwound wing tracked with `force_exit_now=True`!
          3. SELL CE Short + SELL PE Short -> immediately invoke `on_leg_fill` on every confirmed fill so
             a crash mid-entry NEVER orphans a live position!
          4. Immediately place broker-side `SL` limit orders on every filled short.
             If SL fails: only emergency square-off if prior SL slices are confirmed terminal (`sl_all_terminal`)
             and only for `remaining = fq - immediately_filled_qty`!
          5. Only unwind an orphan wing if its paired short is confirmed `all_terminal` AND `filled_qty == 0`!
        """
        cw_c = self.mapper.resolve(symbol, expiry, cw_k, "CE")
        pw_c = self.mapper.resolve(symbol, expiry, pw_k, "PE")
        ce_c = self.mapper.resolve(symbol, expiry, ce_k, "CE")
        pe_c = self.mapper.resolve(symbol, expiry, pe_k, "PE")
        if not (cw_c and pw_c and ce_c and pe_c):
            return {"ok": False, "aborted": True, "opened_legs": [], "halt_required": False, "error": f"Kite contract mapping incomplete for {tag}"}

        # Phase 1: BUY BOTH PROTECTIVE WINGS FIRST
        w_ce = self.execute_limit_order(cw_c, "BUY", qty, cw_info, date_str=date_str, leg_id=f"{tag}_WCE", suffix="W1")
        w_pe = self.execute_limit_order(pw_c, "BUY", qty, pw_info, date_str=date_str, leg_id=f"{tag}_WPE", suffix="W2") if w_ce["complete"] else {
            "ok": False, "complete": False, "all_terminal": True, "ambiguous": False, "filled_qty": 0, "avg_price": 0.0, "order_ids": [], "error": "Skipped (CE wing failed)"
        }

        if not (w_ce["complete"] and w_pe["complete"]):
            self._log(f"WING FILL FAILED {tag} (CE={w_ce['filled_qty']}/{qty}, PE={w_pe['filled_qty']}/{qty}) — aborting shorts & unwinding filled wing(s)!")
            residual_legs = []
            halt_req = bool(w_ce.get("ambiguous") or w_pe.get("ambiguous"))
            for role, wc, wres, winfo, wid in [("WCE", cw_c, w_ce, cw_info, f"{tag}_WCE"), ("WPE", pw_c, w_pe, pw_info, f"{tag}_WPE")]:
                if wres["filled_qty"] > 0:
                    uw = self.execute_limit_order(wc, "SELL", wres["filled_qty"], winfo, date_str=date_str, leg_id=wid, suffix="UW1", escalate_on_timeout=True)
                    if uw["filled_qty"] > 0 and callable(on_unwind_fill):
                        on_unwind_fill(role=role, contract=wc, qty=uw["filled_qty"], buy_px=wres["avg_price"], sell_px=uw["avg_price"], quote=winfo, reason=f"Wing Abort Unwind ({tag})")
                    rem_w = wres["filled_qty"] - uw["filled_qty"]
                    if rem_w > 0 or not uw["all_terminal"]:
                        halt_req = True
                        if rem_w > 0:
                            rec = {
                                "role": role, "contract": wc, "side": "BUY", "qty": rem_w,
                                "avg_price": wres["avg_price"], "order_ids": wres["order_ids"],
                                "sl_order_ids": [], "sl_accounted_qty": {}, "sl_px": None,
                                "quote": winfo, "force_exit_now": True,
                            }
                            residual_legs.append(rec)
                            if callable(on_leg_fill):
                                on_leg_fill(rec)
            return {
                "ok": len(residual_legs) > 0, "aborted": (len(residual_legs) == 0),
                "opened_legs": residual_legs, "halt_required": halt_req,
                "error": f"Wing fill failed (CE={w_ce['error'] or 'ok'}, PE={w_pe['error'] or 'ok'})",
            }

        opened = [
            {"role": "WCE", "contract": cw_c, "side": "BUY", "qty": qty, "avg_price": w_ce["avg_price"], "order_ids": w_ce["order_ids"], "sl_order_ids": [], "sl_accounted_qty": {}, "sl_px": None, "quote": cw_info},
            {"role": "WPE", "contract": pw_c, "side": "BUY", "qty": qty, "avg_price": w_pe["avg_price"], "order_ids": w_pe["order_ids"], "sl_order_ids": [], "sl_accounted_qty": {}, "sl_px": None, "quote": pw_info},
        ]
        # Persist BOTH confirmed wings immediately BEFORE submitting shorts!
        if callable(on_leg_fill):
            for wrec in opened:
                on_leg_fill(wrec)

        # Phase 2 & 3: SELL SHORTS + IMMEDIATE BROKER-SIDE PROTECTIVE SL
        halt_required = False
        warnings = []
        keep_wing_roles = set()       # Roles whose paired short has open OR ambiguous exposure (MUST NOT unwind wing!)
        ambiguous_short_roles = set() # Roles with unresolved non-terminal short -> LOCK paired wing against scheduled exit!

        for role, sc, sinfo, suf in [("CE", ce_c, ce_info, "S1"), ("PE", pe_c, pe_info, "S2")]:
            sres = self.execute_limit_order(sc, "SELL", qty, sinfo, date_str=date_str, leg_id=f"{tag}_{role}", suffix=suf)
            fq = sres["filled_qty"]
            if not sres["all_terminal"]:
                # CRITICAL: Ambiguous/non-terminal short could STILL fill -> LOCK its protective wing & halt!
                halt_required = True
                keep_wing_roles.add(role)
                ambiguous_short_roles.add(role)
                warnings.append(f"Short {role} AMBIGUOUS/non-terminal ({sres['error']}) — locking wing & halting!")
            if fq <= 0:
                halt_required = True
                if sres["all_terminal"]:
                    warnings.append(f"Short {role} did not fill ({sres['error']})")
                continue
            if fq < qty:
                halt_required = True
                warnings.append(f"Short {role} partial fill {fq}/{qty} ({sres['error']})")

            sl_px = round_tick(sres["avg_price"] * (1.0 + sl_pct), sc.get("tick_size", 0.05))
            # Persist filled short IMMEDIATELY BEFORE placing SL so a crash mid-SL-placement never orphans it!
            srec = {
                "role": role, "contract": sc, "side": "SELL", "qty": fq,
                "avg_price": sres["avg_price"], "order_ids": sres["order_ids"],
                "sl_order_ids": [], "sl_accounted_qty": {}, "sl_px": sl_px, "quote": sinfo,
            }
            if callable(on_leg_fill):
                on_leg_fill(srec)

            sl_res = self.place_protective_sl(sc, fq, sl_px, sinfo.get("ltp", sres["avg_price"]), date_str=date_str, leg_id=f"{tag}_{role}")
            if not sl_res["ok"]:
                halt_required = True
                imm_f = int(sl_res.get("immediately_filled_qty", 0) or 0)
                if imm_f > 0 and callable(on_unwind_fill):
                    on_unwind_fill(role=role, contract=sc, qty=imm_f, buy_px=sl_res["avg_price"], sell_px=sres["avg_price"], quote=sinfo, reason=f"Short {role} Immediate SL Fill")
                rem_uncovered = max(0, fq - imm_f)
                if not sl_res["sl_all_terminal"]:
                    # CRITICAL: An SL slice may STILL be live -> DO NOT blindly send emergency BUY! Track & force exit!
                    keep_wing_roles.add(role)
                    warnings.append(f"Short {role} SL failed with non-terminal SL slice — tracking residual {rem_uncovered} (no blind over-buy!)")
                    if rem_uncovered > 0:
                        srec["qty"] = rem_uncovered
                        srec["sl_order_ids"] = list(sl_res["sl_order_ids"])
                        srec["sl_accounted_qty"] = dict(sl_res["sl_accounted_qty"])
                        srec["force_exit_now"] = True
                        opened.append(srec)
                        if callable(on_leg_update):
                            on_leg_update(srec)
                    continue

                # All SL slices confirmed terminal -> safe to emergency square-off strictly `rem_uncovered`!
                if rem_uncovered > 0:
                    self._log(f"CRITICAL: Broker SL failed for {sc['tradingsymbol']} ({sl_res['error']}) — squaring off {rem_uncovered}!")
                    sq = self.execute_limit_order(sc, "BUY", rem_uncovered, sinfo, date_str=date_str, leg_id=f"{tag}_{role}", suffix="ESQ1", escalate_on_timeout=True)
                    if sq["filled_qty"] > 0 and callable(on_unwind_fill):
                        on_unwind_fill(role=role, contract=sc, qty=sq["filled_qty"], buy_px=sq["avg_price"], sell_px=sres["avg_price"], quote=sinfo, reason=f"Short {role} SL-Fail Emergency Close")
                    warnings.append(f"Short {role} SL failed -> emergency close filled {sq['filled_qty']}/{rem_uncovered}")
                    rem_after_sq = rem_uncovered - sq["filled_qty"]
                    if rem_after_sq > 0 or not sq["all_terminal"]:
                        keep_wing_roles.add(role)
                        if not sq["all_terminal"]:
                            ambiguous_short_roles.add(role)
                        if rem_after_sq > 0:
                            srec["qty"] = rem_after_sq
                            srec["sl_order_ids"] = []
                            srec["sl_accounted_qty"] = dict(sl_res["sl_accounted_qty"])
                            srec["force_exit_now"] = True
                            if not sq["all_terminal"]:
                                srec["pending_exit_order_ids"] = list(sq["order_ids"])
                                srec["pending_exit_date"] = date_str
                            opened.append(srec)
                            if callable(on_leg_update):
                                on_leg_update(srec)
                continue

            imm_f = int(sl_res.get("immediately_filled_qty", 0) or 0)
            if imm_f > 0 and callable(on_unwind_fill):
                on_unwind_fill(role=role, contract=sc, qty=imm_f, buy_px=sl_res["avg_price"], sell_px=sres["avg_price"], quote=sinfo, reason=f"Short {role} Immediate SL Fill")
            rem_short = fq - imm_f
            if rem_short <= 0:
                warnings.append(f"Short {role} SL triggered immediately @ ₹{sl_res['avg_price']:.2f}")
                continue

            keep_wing_roles.add(role)
            srec["qty"] = rem_short
            srec["sl_order_ids"] = list(sl_res["sl_order_ids"])
            srec["sl_accounted_qty"] = dict(sl_res["sl_accounted_qty"])
            srec["sl_px"] = sl_res["trigger_price"]
            opened.append(srec)
            if callable(on_leg_update):
                on_leg_update(srec)

        # Unwind orphan wing ONLY if its paired short is confirmed 100% flat & terminal!
        final_opened = []
        for item in opened:
            if item["side"] == "BUY" and item["role"] in ("WCE", "WPE"):
                paired_short = item["role"][1:]
                if paired_short in ambiguous_short_roles:
                    # LOCK wing against scheduled exit while paired short order is unresolved!
                    item["wing_locked_ambiguous_short"] = True
                    final_opened.append(item)
                    if callable(on_leg_update):
                        on_leg_update(item)
                    continue
                if paired_short not in keep_wing_roles:
                    uw = self.execute_limit_order(
                        item["contract"], "SELL", item["qty"], item["quote"],
                        date_str=date_str, leg_id=f"{tag}_{item['role']}", suffix="UW2", escalate_on_timeout=True,
                    )
                    if uw["filled_qty"] > 0 and callable(on_unwind_fill):
                        on_unwind_fill(role=item["role"], contract=item["contract"], qty=uw["filled_qty"], buy_px=item["avg_price"], sell_px=uw["avg_price"], quote=item["quote"], reason=f"Orphan Wing {item['role']} Unwind")
                    rem_w = item["qty"] - uw["filled_qty"]
                    if uw["complete"] and rem_w == 0:
                        warnings.append(f"Unwound orphan wing {item['role']} @ ₹{uw['avg_price']:.2f}")
                        continue
                    item["qty"] = max(0, rem_w)
                    item["force_exit_now"] = True
                    if not uw["all_terminal"]:
                        item["pending_exit_order_ids"] = list(uw["order_ids"])
                        item["pending_exit_date"] = date_str
                    halt_required = True
                    if item["qty"] == 0:
                        continue
            final_opened.append(item)

        return {
            "ok": len(final_opened) > 0,
            "aborted": (len(final_opened) == 0),
            "opened_legs": final_opened,
            "halt_required": halt_required,
            "error": "; ".join(warnings),
        }

    def enter_hedged_swing_live(
        self,
        *,
        tag: str,
        symbol: str,
        expiry: str,
        qty: int,
        ks: int, si: dict,
        kb: int, bi: dict,
        date_str: str,
        on_wing_fill=None,
        on_short_fill=None,
        on_unwind_fill=None,
    ) -> dict:
        """
        WING-FILL-CONFIRMED LIVE SWING SPREAD ENTRY WITH INCREMENTAL PERSISTENCE:
          1. BUY protective PE wing first -> invoke `on_wing_fill` immediately upon fill!
          2. SELL short PE for exact `qty` -> invoke `on_short_fill` immediately upon fill (before SL)!
             If ambiguous/non-terminal -> LOCK wing (`ambiguous_short_locked=True`, NEVER `force_exit_now`!) and halt!
          3. Place daily broker-side protective SL (never over-buy on SL cancel failure!).
        """
        wc = self.mapper.resolve(symbol, expiry, kb, "PE")
        sc = self.mapper.resolve(symbol, expiry, ks, "PE")
        if not (wc and sc):
            return {"ok": False, "aborted": True, "wing": None, "short": None, "halt_required": False, "error": f"Kite swing contract mapping incomplete for {tag}"}

        wres = self.execute_limit_order(wc, "BUY", qty, bi, date_str=date_str, leg_id=f"{tag}_SWW", suffix="W1")
        if not wres["complete"]:
            halt_req = bool(wres.get("ambiguous"))
            rem_w = wres["filled_qty"]
            if wres["filled_qty"] > 0:
                uw = self.execute_limit_order(wc, "SELL", wres["filled_qty"], bi, date_str=date_str, leg_id=f"{tag}_SWW", suffix="UW1", escalate_on_timeout=True)
                if uw["filled_qty"] > 0 and callable(on_unwind_fill):
                    on_unwind_fill(role="SWW", contract=wc, qty=uw["filled_qty"], buy_px=wres["avg_price"], sell_px=uw["avg_price"], quote=bi, reason=f"Swing Wing Abort Unwind ({tag})")
                rem_w = wres["filled_qty"] - uw["filled_qty"]
                if rem_w > 0 or not uw["all_terminal"]:
                    halt_req = True
            if rem_w > 0:
                w_rec = {"contract": wc, "qty": rem_w, "avg_price": wres["avg_price"], "order_ids": wres["order_ids"]}
                if callable(on_wing_fill):
                    on_wing_fill(w_rec, force_exit_now=True)
                return {
                    "ok": True, "aborted": False, "halt_required": True, "force_exit_now": True,
                    "wing": w_rec, "short": None,
                    "error": f"Swing wing partial unwind — keeping residual {rem_w} tracked for forced exit!",
                }
            return {"ok": False, "aborted": True, "wing": None, "short": None, "halt_required": halt_req, "error": f"Swing wing fill failed: {wres['error']}"}

        w_rec = {"contract": wc, "qty": qty, "avg_price": wres["avg_price"], "order_ids": wres["order_ids"]}
        if callable(on_wing_fill):
            on_wing_fill(w_rec, force_exit_now=False)

        sres = self.execute_limit_order(sc, "SELL", qty, si, date_str=date_str, leg_id=f"{tag}_SWS", suffix="S1")
        if sres["filled_qty"] <= 0:
            if not sres["all_terminal"]:
                # CRITICAL (Claude #1): Short may STILL fill -> LOCK wing (`ambiguous_short_locked=True`, NOT `force_exit_now`)!
                return {
                    "ok": True, "aborted": False, "halt_required": True, "ambiguous_short_locked": True,
                    "wing": w_rec, "short": None,
                    "error": f"Swing short AMBIGUOUS ({sres['error']}) — locking protective wing & halting!",
                }
            uw = self.execute_limit_order(wc, "SELL", qty, bi, date_str=date_str, leg_id=f"{tag}_SWW", suffix="UW2", escalate_on_timeout=True)
            if uw["filled_qty"] > 0 and callable(on_unwind_fill):
                on_unwind_fill(role="SWW", contract=wc, qty=uw["filled_qty"], buy_px=wres["avg_price"], sell_px=uw["avg_price"], quote=bi, reason=f"Swing Orphan Wing Unwind ({tag})")
            rem_w = qty - uw["filled_qty"]
            if rem_w > 0:
                return {
                    "ok": True, "aborted": False, "halt_required": True, "force_exit_now": True,
                    "wing": {"contract": wc, "qty": rem_w, "avg_price": wres["avg_price"], "order_ids": wres["order_ids"]},
                    "short": None, "error": f"Swing short failed & wing unwind partial ({rem_w} left)",
                }
            return {"ok": False, "aborted": True, "wing": None, "short": None, "halt_required": True, "error": f"Swing short failed: {sres['error']}"}

        fq = sres["filled_qty"]
        net_credit_per_unit = max(1.0, sres["avg_price"] - wres["avg_price"])
        sl_trig = round_tick(sres["avg_price"] + 2.0 * net_credit_per_unit, sc.get("tick_size", 0.05))
        s_rec = {
            "contract": sc, "qty": fq, "avg_price": sres["avg_price"], "order_ids": sres["order_ids"],
            "sl_order_ids": [], "sl_accounted_qty": {}, "sl_px": sl_trig,
        }
        if callable(on_short_fill):
            on_short_fill(s_rec)

        sl_res = self.place_protective_sl(sc, fq, sl_trig, si.get("ltp", sres["avg_price"]), date_str=date_str, leg_id=f"{tag}_SWS")
        if not sl_res["ok"]:
            imm_f = int(sl_res.get("immediately_filled_qty", 0) or 0)
            if imm_f > 0 and callable(on_unwind_fill):
                on_unwind_fill(role="SWS", contract=sc, qty=imm_f, buy_px=sl_res["avg_price"], sell_px=sres["avg_price"], quote=si, reason=f"Swing Immediate SL Fill ({tag})")
            rem_s = max(0, fq - imm_f)
            if not sl_res["sl_all_terminal"]:
                s_rec.update({"qty": rem_s, "sl_order_ids": list(sl_res["sl_order_ids"]), "sl_accounted_qty": dict(sl_res["sl_accounted_qty"])})
                return {
                    "ok": True, "aborted": False, "halt_required": True, "force_exit_now": True,
                    "wing": w_rec, "short": s_rec if rem_s > 0 else None,
                    "error": f"CRITICAL: Swing SL failed with non-terminal slice — keeping wing & forcing safe exit!",
                }
            sq = self.execute_limit_order(sc, "BUY", rem_s, si, date_str=date_str, leg_id=f"{tag}_SWS", suffix="ESQ1", escalate_on_timeout=True) if rem_s > 0 else {"complete": True, "filled_qty": 0, "avg_price": 0.0, "all_terminal": True, "order_ids": []}
            if sq["filled_qty"] > 0 and callable(on_unwind_fill):
                on_unwind_fill(role="SWS", contract=sc, qty=sq["filled_qty"], buy_px=sq["avg_price"], sell_px=sres["avg_price"], quote=si, reason=f"Swing SL-Fail Emergency Close ({tag})")
            if sq["complete"]:
                uw = self.execute_limit_order(wc, "SELL", qty, bi, date_str=date_str, leg_id=f"{tag}_SWW", suffix="UW3", escalate_on_timeout=True)
                if uw["filled_qty"] > 0 and callable(on_unwind_fill):
                    on_unwind_fill(role="SWW", contract=wc, qty=uw["filled_qty"], buy_px=wres["avg_price"], sell_px=uw["avg_price"], quote=bi, reason=f"Swing Post-ESQ Wing Unwind ({tag})")
                rem_w = qty - uw["filled_qty"]
                if rem_w > 0:
                    return {
                        "ok": True, "aborted": False, "halt_required": True, "force_exit_now": True,
                        "wing": {"contract": wc, "qty": rem_w, "avg_price": wres["avg_price"], "order_ids": wres["order_ids"]},
                        "short": None, "error": f"Swing short closed; residual wing {rem_w} left",
                    }
                return {"ok": False, "aborted": True, "wing": None, "short": None, "halt_required": True, "error": f"Swing SL failed; short squared off & wing unwound ({sl_res['error']})"}
            rem_after = max(0, rem_s - sq["filled_qty"])
            s_rec.update({"qty": rem_after, "sl_order_ids": [], "sl_accounted_qty": dict(sl_res["sl_accounted_qty"])})
            if not sq["all_terminal"]:
                s_rec["pending_exit_order_ids"] = list(sq["order_ids"])
                s_rec["pending_exit_date"] = date_str
            return {
                "ok": True, "aborted": False, "halt_required": True, "force_exit_now": True,
                "wing": w_rec, "short": s_rec,
                "error": f"CRITICAL: Swing SL failed and emergency close partial ({sq['filled_qty']}/{rem_s}) — keeping wing & forcing exit!",
            }

        imm_f = int(sl_res.get("immediately_filled_qty", 0) or 0)
        if imm_f > 0 and callable(on_unwind_fill):
            on_unwind_fill(role="SWS", contract=sc, qty=imm_f, buy_px=sl_res["avg_price"], sell_px=sres["avg_price"], quote=si, reason=f"Swing Immediate SL Fill ({tag})")
        rem_short = fq - imm_f
        if rem_short <= 0:
            uw = self.execute_limit_order(wc, "SELL", qty, bi, date_str=date_str, leg_id=f"{tag}_SWW", suffix="UW4", escalate_on_timeout=True)
            if uw["filled_qty"] > 0 and callable(on_unwind_fill):
                on_unwind_fill(role="SWW", contract=wc, qty=uw["filled_qty"], buy_px=wres["avg_price"], sell_px=uw["avg_price"], quote=bi, reason=f"Swing Immediate-SL Wing Unwind ({tag})")
            rem_w = qty - uw["filled_qty"]
            if rem_w > 0:
                return {
                    "ok": True, "aborted": False, "halt_required": True, "force_exit_now": True,
                    "wing": {"contract": wc, "qty": rem_w, "avg_price": wres["avg_price"], "order_ids": wres["order_ids"]},
                    "short": None, "error": f"Swing SL filled immediately; residual wing {rem_w}",
                }
            return {"ok": False, "aborted": True, "wing": None, "short": None, "halt_required": True, "error": f"Swing SL triggered immediately @ ₹{sl_res['avg_price']:.2f}"}

        s_rec.update({
            "qty": rem_short, "sl_order_ids": list(sl_res["sl_order_ids"]),
            "sl_accounted_qty": dict(sl_res["sl_accounted_qty"]), "sl_px": sl_res["trigger_price"],
        })
        return {
            "ok": True,
            "aborted": False,
            "halt_required": (rem_short < qty or not sres["all_terminal"]),
            "ambiguous_short_locked": (not sres["all_terminal"]),
            "wing": w_rec,
            "short": s_rec,
            "error": "" if rem_short == qty else f"Swing short partial {rem_short}/{qty}",
        }

    def close_leg_live(self, leg: dict, quote: dict, *, date_str: str, reason: str, attempt: int = 1, quote_fn=None) -> dict:
        """
        RACE-SAFE LIVE EXIT WITH PENDING-EXIT RESOLUTION, DELTA SL ACCOUNTING & UNIFIED RE-SL:
          1. FIRST resolves any prior non-terminal `pending_exit_order_ids` from a previous ambiguous close
             attempt (so we NEVER send `C{n+1}` while `C{n}` could still fill!).
          2. Reconciles/cancels today's `sl_order_ids` using delta fill accounting (`sl_accounted_qty`).
          3. Sends a unique-tag `C{attempt}` exit for strictly `remaining_qty`.
          4. If exit is non-terminal (`not ex['all_terminal']`), returns `pending_exit_order_ids` to persist!
          5. If exit is terminal but incomplete on a short leg, re-places protective SL via `apply_sl_placement_result`
             (capturing ANY immediate SL fill AND preserving ANY live SL IDs!).
        """
        contract = leg.get("kite_contract") or self.mapper.resolve_ticker(leg.get("ticker", ""))
        if not contract:
            return {
                "ok": False, "all_terminal": True, "ambiguous": False, "closed_qty": 0, "avg_price": 0.0,
                "sl_filled_qty": 0, "sl_order_ids": list(leg.get("sl_order_ids") or []),
                "sl_accounted_qty": dict(leg.get("sl_accounted_qty") or {}),
                "pending_exit_order_ids": list(leg.get("pending_exit_order_ids") or []),
                "error": f"Cannot resolve Kite contract for {leg.get('ticker')}",
            }

        leg_qty = int(leg["qty"])
        acc_map = dict(leg.get("sl_accounted_qty") or {})
        prior_closed = 0
        prior_wsum = 0.0

        # Step 1: Resolve any prior non-terminal exit order(s) BEFORE placing a new close order!
        pe_date = leg.get("pending_exit_date")
        pe_ids = list(leg.get("pending_exit_order_ids") or []) if (not pe_date or pe_date == date_str) else []
        if pe_ids:
            pe_rec = self.cancel_or_reconcile_sl(pe_ids, acc_map)
            acc_map = pe_rec["sl_accounted_qty"]
            if pe_rec["sl_filled_qty"] > 0:
                prior_closed += pe_rec["sl_filled_qty"]
                prior_wsum += pe_rec["sl_filled_qty"] * pe_rec["sl_avg_price"]
            if not pe_rec["all_terminal"]:
                return {
                    "ok": False, "all_terminal": False, "ambiguous": True,
                    "closed_qty": prior_closed,
                    "avg_price": round(prior_wsum / prior_closed, 2) if prior_closed > 0 else 0.0,
                    "sl_filled_qty": 0, "sl_order_ids": list(leg.get("sl_order_ids") or []),
                    "sl_accounted_qty": acc_map, "pending_exit_order_ids": pe_ids,
                    "error": f"Prior exit order(s) still non-terminal: {pe_rec['error']}",
                }
            pe_ids = []  # Confirmed terminal!

        # Step 2: Reconcile/cancel today's broker SL order(s)
        sl_date = leg.get("sl_order_date")
        sl_ids = list(leg.get("sl_order_ids") or []) if (not sl_date or sl_date == date_str) else []
        sl_filled = 0
        sl_now_cleared = (len(sl_ids) == 0)

        if sl_ids:
            recon = self.cancel_or_reconcile_sl(sl_ids, acc_map)
            sl_filled = recon["sl_filled_qty"]
            acc_map = recon["sl_accounted_qty"]
            if sl_filled > 0:
                prior_closed += sl_filled
                prior_wsum += sl_filled * recon["sl_avg_price"]
            if not recon["all_terminal"]:
                return {
                    "ok": False, "all_terminal": False, "ambiguous": True,
                    "closed_qty": prior_closed,
                    "avg_price": round(prior_wsum / prior_closed, 2) if prior_closed > 0 else 0.0,
                    "sl_filled_qty": sl_filled, "sl_order_ids": sl_ids,
                    "sl_accounted_qty": acc_map, "pending_exit_order_ids": [],
                    "error": f"Aborted close (SL non-terminal): {recon['error']}",
                }
            sl_now_cleared = True

        rem_qty = max(0, leg_qty - prior_closed)
        if rem_qty == 0:
            return {
                "ok": True, "all_terminal": True, "ambiguous": False,
                "closed_qty": prior_closed,
                "avg_price": round(prior_wsum / prior_closed, 2) if prior_closed > 0 else 0.0,
                "sl_filled_qty": sl_filled, "via_broker_sl": (sl_filled > 0),
                "order_ids": [], "sl_order_ids": [], "sl_accounted_qty": acc_map,
                "pending_exit_order_ids": [], "error": "",
            }

        # Step 3: Place unique-tag close order for strictly `rem_qty`
        close_side = "BUY" if leg["side"] == "SELL" else "SELL"
        ex = self.execute_limit_order(
            contract, close_side, rem_qty, quote,
            date_str=date_str, leg_id=leg["id"], suffix=f"C{int(attempt)}",
            escalate_on_timeout=True, quote_fn=quote_fn,
        )
        tot_closed = prior_closed + ex["filled_qty"]
        tot_wsum = prior_wsum + ex["filled_qty"] * ex["avg_price"]
        new_pending_exits = []
        if not ex["all_terminal"]:
            # Track non-terminal close order IDs + their already-accounted fills so next retry resolves them first!
            new_pending_exits = list(ex["order_ids"])
            if len(ex["order_ids"]) == 1 and ex["filled_qty"] > 0:
                acc_map[str(ex["order_ids"][0])] = int(ex["filled_qty"])

        still_rem = max(0, leg_qty - tot_closed)

        # Step 4: If terminal & short qty remains, re-place protective SL via unified handler (never drop IDs or immediate fills!)
        new_sl_ids = []
        if still_rem > 0 and leg["side"] == "SELL" and sl_now_cleared and ex["all_terminal"] and leg.get("sl_px"):
            re_sl = self.place_protective_sl(
                contract, still_rem, float(leg["sl_px"]), float(quote.get("ltp", leg["sl_px"])),
                date_str=date_str, leg_id=leg["id"], suffix_prefix=f"R{int(attempt)}",
            )
            tmp_leg = {"qty": still_rem, "sl_order_ids": [], "sl_accounted_qty": acc_map}
            ap = apply_sl_placement_result(tmp_leg, re_sl, date_str)
            acc_map = tmp_leg["sl_accounted_qty"]
            new_sl_ids = tmp_leg["sl_order_ids"]
            if ap["imm_filled_qty"] > 0:
                tot_closed += ap["imm_filled_qty"]
                tot_wsum += ap["imm_filled_qty"] * ap["imm_avg_price"]
                sl_filled += ap["imm_filled_qty"]

        w_avg = round(tot_wsum / tot_closed, 2) if tot_closed > 0 else 0.0
        return {
            "ok": (tot_closed >= leg_qty and ex["all_terminal"]),
            "all_terminal": ex["all_terminal"],
            "ambiguous": ex["ambiguous"],
            "closed_qty": min(leg_qty, tot_closed),
            "avg_price": w_avg,
            "sl_filled_qty": sl_filled,
            "via_broker_sl": False,
            "order_ids": ex["order_ids"],
            "sl_order_ids": new_sl_ids,
            "sl_accounted_qty": acc_map,
            "pending_exit_order_ids": new_pending_exits,
            "limit_px": ex["limit_px"],
            "otr_exempt": ex["otr_exempt"],
            "error": ex["error"],
        }

    def reconcile_positions(self, local_open_legs: list, open_swings: list, *, today_str: str = "") -> dict:
        """
        Reconciles BOTH live Zerodha F&O net positions AND live open orders against tracked local state!
        Flags any position mismatch OR untracked live open order (e.g. stale SL on a closed short) -> `ok=False`.
        """
        pos_info = self.kite.get_positions()
        if not pos_info["available"]:
            return {"ok": False, "available": False, "mismatches": [pos_info["note"]], "day_mtm": 0.0, "broker_open_count": 0, "open_order_mismatches": [], "note": pos_info["note"]}

        expected = {}
        tracked_open_oids = set()
        for leg in list(local_open_legs or []):
            c = leg.get("kite_contract") or self.mapper.resolve_ticker(leg.get("ticker", ""))
            if not c:
                return {"ok": False, "available": True, "mismatches": [f"Unmapped local leg {leg.get('ticker')}"], "day_mtm": pos_info["day_mtm"], "broker_open_count": pos_info["open_count"], "open_order_mismatches": [], "note": "Unmapped local leg"}
            k = (c["exchange"], c["tradingsymbol"])
            signed = int(leg["qty"]) if leg["side"] == "BUY" else -int(leg["qty"])
            expected[k] = expected.get(k, 0) + signed
            if not today_str or not leg.get("sl_order_date") or leg.get("sl_order_date") == today_str:
                tracked_open_oids.update(str(x) for x in (leg.get("sl_order_ids") or []))

        for sw in list(open_swings or []):
            for leg in sw.get("legs", []):
                c = leg.get("kite_contract") or self.mapper.resolve_ticker(leg.get("ticker", ""))
                if not c:
                    return {"ok": False, "available": True, "mismatches": [f"Unmapped swing leg {leg.get('ticker')}"], "day_mtm": pos_info["day_mtm"], "broker_open_count": pos_info["open_count"], "open_order_mismatches": [], "note": "Unmapped swing leg"}
                k = (c["exchange"], c["tradingsymbol"])
                signed = int(leg["qty"]) if leg["side"] == "BUY" else -int(leg["qty"])
                expected[k] = expected.get(k, 0) + signed
                if not today_str or not leg.get("sl_order_date") or leg.get("sl_order_date") == today_str:
                    tracked_open_oids.update(str(x) for x in (leg.get("sl_order_ids") or []))
        expected = {k: v for k, v in expected.items() if v != 0}

        actual = {}
        for p in pos_info["positions"]:
            k = (str(p.get("exchange", "")).upper(), str(p.get("tradingsymbol", "")))
            actual[k] = actual.get(k, 0) + int(p.get("quantity", 0) or 0)
        actual = {k: v for k, v in actual.items() if v != 0}

        mismatches = []
        for k in sorted(set(expected.keys()) | set(actual.keys())):
            eq_v, ac_v = expected.get(k, 0), actual.get(k, 0)
            if eq_v != ac_v:
                mismatches.append(f"{k[0]}:{k[1]} expected={eq_v} vs broker={ac_v}")

        # Also inspect live open NFO/BFO orders at Zerodha (catches stale SLs covering closed shorts!)
        ord_ok, all_orders = self.kite.get_orders()
        open_order_mismatches = []
        if not ord_ok:
            open_order_mismatches.append("Failed to query GET /orders for open-order reconciliation")
        else:
            for o in all_orders:
                exch = str(o.get("exchange", "")).upper()
                st = str(o.get("status", "")).upper()
                oid = str(o.get("order_id") or "")
                if exch in ("NFO", "BFO") and st in OPEN_ORDER_STATUSES and oid not in tracked_open_oids:
                    open_order_mismatches.append(f"Untracked live order {oid} ({exch}:{o.get('tradingsymbol')} {o.get('transaction_type')} {o.get('order_type')} {st})")

        ok = (len(mismatches) == 0 and len(open_order_mismatches) == 0)
        parts = []
        if mismatches:
            parts.append("POSITION MISMATCH: " + "; ".join(mismatches))
        if open_order_mismatches:
            parts.append("OPEN ORDER MISMATCH: " + "; ".join(open_order_mismatches))
        note = f"Kite live positions & open orders matched ({len(actual)} open F&O)" if ok else " | ".join(parts)

        return {
            "ok": ok,
            "available": True,
            "broker_open_count": len(actual),
            "mismatches": mismatches,
            "open_order_mismatches": open_order_mismatches,
            "day_mtm": pos_info["day_mtm"],
            "note": note,
        }
