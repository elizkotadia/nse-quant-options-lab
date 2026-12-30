#!/usr/bin/env python3
"""
Standalone read-only NSE/BSE microstructure recorder (no orders, no shared state with the trading daemon).

Universe: NIFTY 50, SENSEX, BANKNIFTY, India VIX and nearest-expiry NIFTY/BANKNIFTY/SENSEX ATM +/- 3 CE/PE.

WebSocket (Upstox Market Data Feed V3): samples 5-level depth, greeks and OI once a second into
tick_data/YYYY-MM-DD_1s.csv.gz (only instruments that changed since their previous row).
REST (fallback): one batched /v2/market-quote/quotes call every 15s into tick_data/YYYY-MM-DD.csv.gz.
Both append every 2 minutes.

Usage:
  python live_microstructure_recorder.py             # weekdays 09:14-15:31 IST, exits on holidays
  python live_microstructure_recorder.py --mode M    # auto (default: WebSocket, REST while it is down) | ws | rest
  python live_microstructure_recorder.py --once      # short sample now -> tick_data/smoke_1s.csv.gz (or smoke.csv.gz)

Deliberately does not import gcp_fortress_live_daemon (which pulls in pandas/numpy/Kite) to stay small.
"""

import argparse
import csv
import fcntl
import gzip
import io
import json
import math
import os
import re
import signal
import socket
import sys
import threading
import time
import zlib
from datetime import date, datetime, timedelta, timezone

import requests
import urllib3

import upstox_feed_v3

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "tick_data")

UPSTOX_V2 = "https://api.upstox.com/v2"
NIFTY_KEY = "NSE_INDEX|Nifty 50"
BANKNIFTY_KEY = "NSE_INDEX|Nifty Bank"
SENSEX_KEY = "BSE_INDEX|SENSEX"
VIX_KEY = "NSE_INDEX|India VIX"
INDEX_KEYS = {NIFTY_KEY: "NIFTY", SENSEX_KEY: "SENSEX", BANKNIFTY_KEY: "BANKNIFTY", VIX_KEY: "INDIAVIX"}
OPTION_UNDERLYINGS = {
    "NIFTY": (NIFTY_KEY, 50),
    "BANKNIFTY": (BANKNIFTY_KEY, 100),
    "SENSEX": (SENSEX_KEY, 100),
}  # (key, strike step)
STRIKES_EACH_SIDE = 3
RECENTER_STEPS = 2

IST = timezone(timedelta(hours=5, minutes=30))
SESSION_START = (9, 14)
SESSION_END = (15, 31)
POLL_SECS = 15
FLUSH_SECS = 120
RETENTION_DAYS = 60
MAX_DISK_BYTES = 90 * 1024 * 1024
MAX_BUFFER_ROWS = 20_000  # bounds memory if the disk stays unwritable
RISK_FREE_RATE = 0.065
EXIT_CONFIG = 78  # matches RestartPreventExitStatus=78 in the unit file

FIELDS = [
    "ts_ist", "symbol", "expiry", "dte", "strike", "opt_type", "spot", "vix", "ltp",
    "bid_px", "bid_qty", "ask_px", "ask_qty", "spread_pts", "spread_pct",
    "oi", "volume", "avg_price", "iv_bs",
]

# 1-second WebSocket file: the REST columns first, then depth and greeks
WS_FIELDS = FIELDS + [
    "feed_ts", "ltt", "prev_close",
    "total_bid_qty_5", "total_ask_qty_5", "depth_imbalance_5", "bid_2_5", "ask_2_5",
    "total_buy_qty", "total_sell_qty", "iv_exch", "delta", "theta", "gamma", "vega", "rho",
]
WS_MAX_DISK_BYTES = 1536 * 1024 * 1024
WS_MAX_BUFFER_ROWS = 6_000
CHAIN_RETRY_SECS = 15
ONCE_SAMPLE_SECS = 5

# Mirrors gcp_fortress_live_daemon.NSE_HOLIDAYS_FALLBACK (a test fails if they drift apart)
NSE_HOLIDAYS_FALLBACK = {
    "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31", "2026-04-03", "2026-04-14", "2026-05-01",
    "2026-05-28", "2026-06-26", "2026-09-14", "2026-10-02", "2026-10-20", "2026-11-10", "2026-11-24",
    "2026-12-25",
    "2027-01-26", "2027-03-10", "2027-03-22", "2027-03-26", "2027-04-14", "2027-04-15", "2027-04-19",
    "2027-05-17", "2027-06-16", "2027-10-29",
}
FALLBACK_HOLIDAY_YEARS = ("2026-", "2027-")


class AuthError(Exception):
    pass


def now_ist() -> datetime:
    return datetime.now(IST)


def log(msg: str):
    print(f"[{now_ist().strftime('%Y-%m-%d %H:%M:%S IST')}] {msg}", flush=True)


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


# ------------------------------------------------------------------------------
# Black-Scholes implied volatility
# ------------------------------------------------------------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(spot, strike, t_years, sigma, opt_type, r=RISK_FREE_RATE) -> float:
    sq = sigma * math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) / sq
    d2 = d1 - sq
    disc = strike * math.exp(-r * t_years)
    if opt_type == "CE":
        return spot * _norm_cdf(d1) - disc * _norm_cdf(d2)
    return disc * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def implied_vol(price, spot, strike, t_years, opt_type, r=RISK_FREE_RATE):
    """Annualised IV as a decimal (0.15 = 15%) by bisection; None if no valid solution exists."""
    if not (price and spot and strike and price > 0 and spot > 0 and strike > 0 and t_years > 0):
        return None
    lo, hi = 1e-4, 10.0
    if not (bs_price(spot, strike, t_years, lo, opt_type, r) < price < bs_price(spot, strike, t_years, hi, opt_type, r)):
        return None  # below intrinsic value or absurdly rich
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if bs_price(spot, strike, t_years, mid, opt_type, r) < price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def years_to_expiry(expiry: str, now: datetime) -> float:
    end = datetime.strptime(expiry, "%Y-%m-%d").replace(hour=15, minute=30, tzinfo=IST)
    return max((end - now).total_seconds(), 0.0) / (365.0 * 86400.0)


# ------------------------------------------------------------------------------
# Quote parsing & strike selection
# ------------------------------------------------------------------------------
def parse_quote(q: dict) -> dict:
    """Top-of-book and volume fields from one Upstox full quote. Missing values are None, never 0-priced."""
    depth = q.get("depth") or {}
    bid = (depth.get("buy") or [{}])[0] or {}
    ask = (depth.get("sell") or [{}])[0] or {}
    bid_px = float(bid.get("price") or 0.0) or None
    ask_px = float(ask.get("price") or 0.0) or None
    spread_pts = spread_pct = None
    if bid_px and ask_px:
        spread_pts = round(ask_px - bid_px, 4)  # negative = crossed book, kept as observed
        spread_pct = round(100.0 * spread_pts / ((ask_px + bid_px) / 2.0), 4)
    return {
        "ltp": float(q.get("last_price") or 0.0) or None,
        "bid_px": bid_px,
        "bid_qty": int(bid.get("quantity") or 0) if bid_px else None,
        "ask_px": ask_px,
        "ask_qty": int(ask.get("quantity") or 0) if ask_px else None,
        "spread_pts": spread_pts,
        "spread_pct": spread_pct,
        "oi": q.get("oi"),
        "volume": q.get("volume"),
        "avg_price": q.get("average_price"),
    }


def atm_strike(spot: float, step: int) -> int:
    return int(math.floor(spot / step + 0.5)) * step


def next_center(center, spot, step):
    """Keep the current center until spot has moved >= RECENTER_STEPS strike steps away from it."""
    if not spot:
        return center
    if center is None or abs(spot - center) >= RECENTER_STEPS * step:
        return atm_strike(spot, step)
    return center


def depth_stats(levels: list) -> dict:
    """levels: [(bid_px, bid_qty, ask_px, ask_qty)] best first. A side with no price counts as zero size."""
    bids = [(px, qty) for px, qty, _, _ in levels[:5] if px > 0]
    asks = [(px, qty) for _, _, px, qty in levels[:5] if px > 0]
    b5, a5 = sum(q for _, q in bids), sum(q for _, q in asks)
    top_bid = bids[0] if bids else (None, None)
    top_ask = asks[0] if asks else (None, None)
    spread_pts = spread_pct = None
    if bids and asks:
        spread_pts = round(top_ask[0] - top_bid[0], 4)
        spread_pct = round(100.0 * spread_pts / ((top_ask[0] + top_bid[0]) / 2.0), 4)
    return {
        "bid_px": top_bid[0], "bid_qty": top_bid[1], "ask_px": top_ask[0], "ask_qty": top_ask[1],
        "spread_pts": spread_pts, "spread_pct": spread_pct,
        "total_bid_qty_5": b5 if levels else None,
        "total_ask_qty_5": a5 if levels else None,
        "depth_imbalance_5": round((b5 - a5) / (b5 + a5), 4) if b5 + a5 else None,
        "bid_2_5": "|".join(f"{px:g}:{q}" for px, q in bids[1:]) or None,
        "ask_2_5": "|".join(f"{px:g}:{q}" for px, q in asks[1:]) or None,
    }


def _round(x, n=6):
    return None if x is None else round(x, n)


def ws_row(feed: dict) -> dict:
    """Instrument-independent columns of one 1s row."""
    row = depth_stats(feed.get("levels") or [])
    row.update(
        ltp=feed.get("ltp") or None, ltt=feed.get("ltt"), prev_close=feed.get("cp"), feed_ts=feed.get("feed_ts"),
        oi=feed.get("oi"), volume=feed.get("vtt"), avg_price=feed.get("atp"),
        total_buy_qty=feed.get("tbq"), total_sell_qty=feed.get("tsq"), iv_exch=_round(feed.get("iv") or None),
        **{g: _round(feed.get(g)) for g in ("delta", "theta", "gamma", "vega", "rho")},
    )
    return row


# ------------------------------------------------------------------------------
# Upstox client (read-only)
# ------------------------------------------------------------------------------
class UpstoxReader:
    def __init__(self, token: str):
        self.s = requests.Session()
        self.s.headers.update({"Accept": "application/json", "Authorization": f"Bearer {token}"})

    def _get(self, path: str, params=None):
        """No retries: the next 15s cycle is the retry, so we never add load to the shared token."""
        try:
            r = self.s.get(f"{UPSTOX_V2}{path}", params=params, timeout=8)
        except requests.RequestException as e:
            log(f"Upstox request failed: {type(e).__name__}")
            return None
        if r.status_code in (401, 403):
            raise AuthError(f"HTTP {r.status_code} on {path}")
        if r.status_code != 200:
            log(f"Upstox HTTP {r.status_code} on {path}")
            return None
        try:
            return r.json().get("data")
        except ValueError:
            log(f"Upstox returned non-JSON on {path}")
            return None

    def quotes(self, keys: list) -> dict:
        data = self._get("/market-quote/quotes", {"instrument_key": ",".join(keys)}) or {}
        return {v.get("instrument_token", k): v for k, v in data.items()}

    def contracts(self, underlying_key: str, today: str):
        """(nearest_expiry, {(strike, 'CE'|'PE'): instrument_key}) or None."""
        data = self._get("/option/contract", {"instrument_key": underlying_key}) or []
        expiries = [c["expiry"] for c in data if c.get("expiry", "") >= today]
        if not expiries:
            return None
        expiry = min(expiries)
        chain = {
            (int(round(float(c["strike_price"]))), c["instrument_type"]): c["instrument_key"]
            for c in data if c.get("expiry") == expiry
        }
        return expiry, chain

    def mcx_goldm_future(self, today: str):
        """Returns (expiry_str, instrument_key) for nearest active MCX GOLDM future, or None."""
        local_p = os.path.join(ROOT_DIR, "mcx_goldm_keys.json")
        if os.path.exists(local_p):
            try:
                cands = [(x["expiry"], x["instrument_key"]) for x in json.load(open(local_p)) if x.get("expiry", "") >= today]
                if cands:
                    cands.sort()
                    return cands[0]
            except Exception:
                pass
        try:
            r = self.s.get("https://assets.upstox.com/market-quote/instruments/exchange/MCX.json.gz", timeout=15)
            if r.status_code != 200:
                return None
            arr = json.loads(gzip.decompress(r.content))
            cands = []
            for x in arr:
                if x.get("instrument_type") == "FUT" and x.get("asset_symbol") == "GOLDM" and x.get("expiry"):
                    exp_s = datetime.fromtimestamp(x["expiry"] / 1000.0, timezone.utc).strftime("%Y-%m-%d")
                    if exp_s >= today:
                        cands.append((exp_s, x["instrument_key"]))
            if cands:
                cands.sort()
                return cands[0]
        except Exception as e:
            log(f"MCX GOLDM lookup skipped: {type(e).__name__}")
        return None

    def open_exchanges(self, date_str: str) -> tuple:
        """(nse_open, bse_open). Same rules as the daemon: holiday API first, then fail-closed calendar."""
        data = self._get(f"/market/holidays/{date_str}")
        if data is not None:
            closed = set()
            for item in data:
                if str(item.get("holiday_type", "")).upper() == "TRADING_HOLIDAY":
                    closed |= {str(x).upper() for x in (item.get("closed_exchanges") or [])}
            return not closed & {"NSE", "NFO"}, not closed & {"BSE", "BFO"}
        is_open = date_str.startswith(FALLBACK_HOLIDAY_YEARS) and date_str not in NSE_HOLIDAYS_FALLBACK
        return is_open, is_open


# ------------------------------------------------------------------------------
# Storage
# ------------------------------------------------------------------------------
def repair_gzip(path: str):
    """Trim a half-written trailing gzip member (hard crash) so later appends stay readable."""
    with open(path, "rb") as f:
        raw = f.read()
    good = 0
    while good < len(raw):
        d = zlib.decompressobj(wbits=31)
        try:
            d.decompress(raw[good:])
        except zlib.error:
            break
        if not d.eof:
            break
        good = len(raw) - len(d.unused_data)
    if good < len(raw):
        log(f"Repairing {os.path.basename(path)}: dropping {len(raw) - good} corrupt trailing bytes")
        os.truncate(path, good)


def append_rows(path: str, rows: list, fields: list = FIELDS):
    """Append rows as one complete gzip member; rolls the file back if the write fails."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    size = os.path.getsize(path) if os.path.exists(path) else 0
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    if size == 0:
        w.writeheader()
    w.writerows(rows)
    blob = gzip.compress(buf.getvalue().encode("utf-8"))
    try:
        with open(path, "ab") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
    except OSError:
        if os.path.exists(path):
            os.truncate(path, size)
        raise


def enforce_retention(data_dir: str, today: date, max_bytes: int = MAX_DISK_BYTES, suffix: str = ".csv.gz"):
    """Delete daily files older than RETENTION_DAYS, then oldest-first until under max_bytes. Keeps today's."""
    if not os.path.isdir(data_dir):
        return
    days = sorted(n for n in os.listdir(data_dir) if re.fullmatch(r"\d{4}-\d{2}-\d{2}" + re.escape(suffix), n))
    cutoff = (today - timedelta(days=RETENTION_DAYS)).isoformat()
    total = sum(os.path.getsize(os.path.join(data_dir, n)) for n in days)
    for name in days:
        day = name[:10]
        if day >= today.isoformat() or (day > cutoff and total <= max_bytes):
            continue
        path = os.path.join(data_dir, name)
        total -= os.path.getsize(path)
        os.remove(path)
        log(f"Retention: removed {name}")


# ------------------------------------------------------------------------------
# Recorder
# ------------------------------------------------------------------------------
class Recorder:
    def __init__(self, client, data_dir: str = DATA_DIR, underlyings=tuple(OPTION_UNDERLYINGS)):
        self.client = client
        self.data_dir = data_dir
        self.underlyings = underlyings
        self.chains = {}   # name -> (expiry, {(strike, opt_type): key})
        self.centers = {}  # name -> ATM strike the window is built around
        self.extra_futures = {}  # key -> (name, expiry, None, 'FUT')
        self._mcx_checked = False
        self.buffer = []
        self.ws_buffer = []
        self._checked_files = set()
        self._last_emitted = {}  # instrument key -> feed dict already written
        self._last_second = None
        self._next_chain_try = 0.0

    def _load_chains(self, today: str):
        for name in self.underlyings:
            if name not in self.chains:
                found = self.client.contracts(OPTION_UNDERLYINGS[name][0], today)
                if found:
                    self.chains[name] = found
                    log(f"{name}: nearest expiry {found[0]}")
        if not self._mcx_checked and hasattr(self.client, "mcx_goldm_future"):
            self._mcx_checked = True
            gm = self.client.mcx_goldm_future(today)
            if gm:
                exp_s, key = gm
                self.extra_futures[key] = ("GOLDM", exp_s, None, "FUT")
                log(f"GOLDM: nearest MCX future {exp_s} ({key})")

    def _option_keys(self) -> dict:
        out = {}
        for name, center in self.centers.items():
            if name not in self.chains:
                continue
            expiry, chain = self.chains[name]
            step = OPTION_UNDERLYINGS[name][1]
            for i in range(-STRIKES_EACH_SIDE, STRIKES_EACH_SIDE + 1):
                for opt_type in ("CE", "PE"):
                    strike = center + i * step
                    key = chain.get((strike, opt_type))
                    if key:
                        out[key] = (name, expiry, strike, opt_type)
        return out

    def _recenter(self, quotes: dict):
        for name in self.underlyings:
            key, step = OPTION_UNDERLYINGS[name]
            spot = (quotes.get(key) or {}).get("last_price")
            center = next_center(self.centers.get(name), spot, step)
            if center is not None:
                self.centers[name] = center

    def poll(self, now: datetime) -> list:
        """One snapshot: a single batched quote call (plus a one-time index call to find the first ATM)."""
        self._load_chains(now.date().isoformat())
        if any(n not in self.centers for n in self.underlyings):
            self._recenter(self.client.quotes(list(INDEX_KEYS)))
        options = self._option_keys()
        quotes = self.client.quotes(list(INDEX_KEYS) + list(options) + list(self.extra_futures))

        spots = {name: (quotes.get(k) or {}).get("last_price") for k, name in INDEX_KEYS.items()}
        ts = now.isoformat(timespec="seconds")
        rows = []
        for key, name in INDEX_KEYS.items():
            if key in quotes:
                rows.append({"ts_ist": ts, "symbol": name, "spot": spots[name], "vix": spots["INDIAVIX"],
                             **parse_quote(quotes[key])})
        for key, (name, expiry, _, opt_type) in self.extra_futures.items():
            if key in quotes:
                row = parse_quote(quotes[key])
                row.update(ts_ist=ts, symbol=name, expiry=expiry, opt_type=opt_type,
                           dte=(date.fromisoformat(expiry) - now.date()).days,
                           spot=row["ltp"], vix=spots["INDIAVIX"])
                rows.append(row)
        for key, (name, expiry, strike, opt_type) in options.items():
            if key not in quotes:
                continue
            row = parse_quote(quotes[key])
            bid, ask = row["bid_px"], row["ask_px"]
            price = (bid + ask) / 2.0 if bid and ask and ask >= bid else row["ltp"]
            iv = implied_vol(price, spots[name], strike, years_to_expiry(expiry, now), opt_type)
            row.update(ts_ist=ts, symbol=name, expiry=expiry, strike=strike, opt_type=opt_type,
                       dte=(date.fromisoformat(expiry) - now.date()).days,
                       spot=spots[name], vix=spots["INDIAVIX"],
                       iv_bs=None if iv is None else round(iv, 6))
            rows.append(row)

        self._recenter(quotes)  # takes effect next cycle
        self.buffer.extend(rows)
        return rows

    def instruments(self, state: dict) -> dict:
        """Keys to subscribe: the indices plus the option window around the latest streamed spot."""
        if any(n not in self.chains for n in self.underlyings) and time.monotonic() >= self._next_chain_try:
            self._next_chain_try = time.monotonic() + CHAIN_RETRY_SECS
            self._load_chains(now_ist().date().isoformat())
        self._recenter({k: {"last_price": v.get("ltp")} for k, v in state.items()})
        return {**INDEX_KEYS, **self._option_keys(), **self.extra_futures}

    def sample(self, state: dict, now: datetime) -> list:
        """At most one row per instrument per wall-clock second, and only if it changed."""
        second = int(now.timestamp())
        if second == self._last_second:
            return []
        self._last_second = second

        spots = {name: (state.get(k) or {}).get("ltp") for k, name in INDEX_KEYS.items()}
        meta = {k: (name, None, None, None) for k, name in INDEX_KEYS.items()}
        meta.update(self._option_keys())
        meta.update(self.extra_futures)
        ts = now.isoformat(timespec="seconds")
        rows = []
        for key, (name, expiry, strike, opt_type) in meta.items():
            feed = state.get(key)
            if feed is None:
                continue
            # feed_ts is the message time, so it alone does not make a row new
            content = {k: v for k, v in feed.items() if k != "feed_ts"}
            if self._last_emitted.get(key) == content:
                continue
            self._last_emitted[key] = content
            row = ws_row(feed)
            row.update(ts_ist=ts, symbol=name, spot=spots.get(name, row["ltp"]), vix=spots["INDIAVIX"])
            if opt_type in ("CE", "PE"):
                bid, ask = row["bid_px"], row["ask_px"]
                price = (bid + ask) / 2.0 if bid and ask and ask >= bid else row["ltp"]
                iv = implied_vol(price, spots[name], strike, years_to_expiry(expiry, now), opt_type)
                row.update(expiry=expiry, strike=strike, opt_type=opt_type,
                           dte=(date.fromisoformat(expiry) - now.date()).days, iv_bs=_round(iv))
            elif opt_type == "FUT":
                row.update(expiry=expiry, opt_type=opt_type,
                           dte=(date.fromisoformat(expiry) - now.date()).days)
            rows.append(row)
        self.ws_buffer.extend(rows)
        return rows

    def _write(self, path: str, rows: list, fields: list) -> bool:
        try:
            if path not in self._checked_files:
                if os.path.exists(path):
                    repair_gzip(path)
                self._checked_files.add(path)
            append_rows(path, rows, fields)
        except OSError as e:
            log(f"Flush failed, will retry: {e}")
            return False
        return True

    def flush(self, today: date, filename: str = None) -> bool:
        if not self.buffer:
            return True
        path = os.path.join(self.data_dir, filename or f"{today.isoformat()}.csv.gz")
        if not self._write(path, self.buffer, FIELDS):
            del self.buffer[:-MAX_BUFFER_ROWS]
            return False
        self.buffer = []
        return True

    def flush_ws(self, today: date, filename: str = None) -> bool:
        if not self.ws_buffer:
            return True
        path = os.path.join(self.data_dir, filename or f"{today.isoformat()}_1s.csv.gz")
        if not self._write(path, self.ws_buffer, WS_FIELDS):
            del self.ws_buffer[:-WS_MAX_BUFFER_ROWS]
            return False
        self.ws_buffer = []
        return True


def run_session(rec: Recorder, stop: threading.Event, clock=now_ist):
    start = clock().replace(hour=SESSION_START[0], minute=SESSION_START[1], second=0, microsecond=0)
    end = start.replace(hour=SESSION_END[0], minute=SESSION_END[1])
    today = start.date()
    if clock() < start:
        stop.wait((start - clock()).total_seconds())
    last_flush = time.monotonic()
    try:
        while not stop.is_set() and clock() < end:
            began = time.monotonic()
            try:
                rec.poll(clock())
            except AuthError:
                raise
            except Exception as e:  # one malformed response must not end the day's recording
                log(f"Poll error: {type(e).__name__}: {e}")
            if time.monotonic() - last_flush >= FLUSH_SECS:
                rec.flush(today)
                last_flush = time.monotonic()
            stop.wait(max(0.0, POLL_SECS - (time.monotonic() - began)))
    finally:
        rec.flush(today)


def run_ws_session(rec: Recorder, feed, stop: threading.Event, rest_fallback: bool, clock=now_ist):
    """Sample the feed every second. In auto mode, poll REST every 15s while the feed is not delivering."""
    start = clock().replace(hour=SESSION_START[0], minute=SESSION_START[1], second=0, microsecond=0)
    end = start.replace(hour=SESSION_END[0], minute=SESSION_END[1])
    today = start.date()
    if clock() < start:
        stop.wait((start - clock()).total_seconds())
    if stop.is_set():
        return
    feed.set_instruments(INDEX_KEYS)
    feed.start()
    last_flush = time.monotonic()
    next_rest = time.monotonic() + upstox_feed_v3.STALE_SECS  # give the socket time to connect
    degraded = False
    try:
        while not stop.is_set() and clock() < end:
            try:
                if feed.auth_error and not rest_fallback:
                    raise AuthError(str(feed.auth_error))
                state = feed.snapshot()
                feed.set_instruments(rec.instruments(state))
                if feed.healthy():
                    if degraded:
                        log("WebSocket feed recovered.")
                        degraded = False
                    rec.sample(state, clock())
                    next_rest = time.monotonic()
                elif rest_fallback and time.monotonic() >= next_rest:
                    if not degraded:
                        log(f"WebSocket feed unavailable — REST polling every {POLL_SECS}s.")
                        degraded = True
                    next_rest = time.monotonic() + POLL_SECS
                    rec.poll(clock())
            except AuthError:
                raise
            except Exception as e:  # one malformed response must not end the day's recording
                log(f"Sample error: {type(e).__name__}: {e}")
            if time.monotonic() - last_flush >= FLUSH_SECS:
                rec.flush(today)
                rec.flush_ws(today)
                last_flush = time.monotonic()
            stop.wait(1.0 - time.time() % 1.0)
    finally:
        feed.stop()
        rec.flush(today)
        rec.flush_ws(today)


def smoke_ws(rec: Recorder, feed, today: date) -> int:
    """Sample for ONCE_SAMPLE_SECS once option depth arrives (15s cap). Returns the number of rows written."""
    feed.set_instruments(INDEX_KEYS)
    feed.start()
    deadline = time.monotonic() + 15
    until = None
    rows = []
    try:
        while time.monotonic() < (until or deadline) and not feed.auth_error:
            state = feed.snapshot()
            feed.set_instruments(rec.instruments(state))
            if feed.healthy():
                new = rec.sample(state, now_ist())
                rows += new
                if until is None and any(r.get("opt_type") for r in new):
                    until = time.monotonic() + ONCE_SAMPLE_SECS
            time.sleep(1.0 - time.time() % 1.0)
    finally:
        feed.stop()
    path = os.path.join(rec.data_dir, "smoke_1s.csv.gz")
    if os.path.exists(path):
        os.remove(path)
    if not rows or not rec.flush_ws(today, "smoke_1s.csv.gz"):
        return 0
    options = [r for r in rows if r.get("opt_type")]
    log(f"Smoke test: {len(rows)} 1s rows ({len(options)} option rows), "
        f"{os.path.getsize(path)} bytes -> {path}")
    for r in rows[:2] + options[:3]:
        print({k: v for k, v in r.items() if v is not None})
    return len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Read-only NSE/BSE microstructure recorder")
    ap.add_argument("--once", action="store_true", help="take one snapshot now (ignores market hours) and exit")
    ap.add_argument("--mode", choices=("auto", "ws", "rest"), default="auto",
                    help="auto: WebSocket with REST fallback (default)")
    args = ap.parse_args(argv)

    today = now_ist()
    if not args.once:
        if today.weekday() >= 5:
            log("Weekend — exiting.")
            return 0
        if (today.hour, today.minute) >= SESSION_END:
            log("Past 15:31 IST — exiting.")
            return 0

    env = load_env()
    token = env.get("UPSTOX_ACCESS_TOKEN") or env.get("UPSTOX_ANALYTICS_TOKEN", "")
    if not token:
        log("Missing UPSTOX_ACCESS_TOKEN in .env — exiting.")
        return EXIT_CONFIG

    # IPv6-only GCP VM: same socket-family pin as the trading daemon
    urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET6
    client = UpstoxReader(token)

    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        if args.once:
            if args.mode != "rest":
                if smoke_ws(Recorder(client), upstox_feed_v3.MarketFeed(token, log), today.date()):
                    return 0
                log("WebSocket smoke test FAILED: no rows.")
                if args.mode == "ws":
                    return 1
            rec = Recorder(client)
            rows = rec.poll(now_ist())
            if not rows:
                log("Smoke test FAILED: no quotes returned.")
                return 1
            path = os.path.join(DATA_DIR, "smoke.csv.gz")
            if os.path.exists(path):
                os.remove(path)
            if not rec.flush(today.date(), "smoke.csv.gz"):
                return 1
            options = sum(1 for r in rows if r.get("opt_type"))
            log(f"Smoke test: {len(rows)} rows ({options} option rows) -> {path}")
            for r in rows[:4] + [r for r in rows if r.get("opt_type")][:4]:
                print({k: v for k, v in r.items() if v is not None})
            return 0

        lock_fd = open(os.path.join(DATA_DIR, ".recorder.lock"), "w")
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("Recorder already running — exiting.")
            return 0

        stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())

        nse_open, bse_open = client.open_exchanges(today.date().isoformat())
        if not (nse_open or bse_open):
            log("Exchange holiday — exiting.")
            return 0
        underlyings = [n for n, is_open in (("NIFTY", nse_open), ("BANKNIFTY", nse_open), ("SENSEX", bse_open)) if is_open]

        def retain():
            enforce_retention(DATA_DIR, today.date())
            enforce_retention(DATA_DIR, today.date(), WS_MAX_DISK_BYTES, "_1s.csv.gz")

        retain()
        log(f"Recorder started (mode={args.mode}).")
        rec = Recorder(client, underlyings=underlyings)
        if args.mode == "rest":
            run_session(rec, stop)
        else:
            run_ws_session(rec, upstox_feed_v3.MarketFeed(token, log), stop, rest_fallback=args.mode == "auto")
        retain()
        log("Recorder stopped.")
        return 0
    except AuthError as e:
        log(f"Upstox auth rejected ({e}) — check the token in .env.")
        return EXIT_CONFIG


if __name__ == "__main__":
    sys.exit(main())
