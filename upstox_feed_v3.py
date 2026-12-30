"""
Upstox Market Data Feed V3: a zero-dependency protobuf wire decoder and a read-only WebSocket client thread.

Field numbers follow https://assets.upstox.com/feed/market-data-feed/v3/MarketDataFeed.proto
`websockets` is imported lazily so the recorder still runs (REST only) on a host without it.
"""

import json
import struct
import threading
import time
import uuid

import requests

AUTHORIZE_URL = "https://api.upstox.com/v3/feed/market-data-feed/authorize"
MODE = "full"               # 5-level depth, greeks, OI
STALE_SECS = 10             # no data for this long: feed is unhealthy, fall back
RECONNECT_SILENT_SECS = 30  # no data for this long: drop the socket and reconnect
MAX_BACKOFF_SECS = 60


class FeedAuthError(Exception):
    pass


# ------------------------------------------------------------------------------
# Protobuf wire format
# ------------------------------------------------------------------------------
def _varint(buf: bytes, i: int):
    out = shift = 0
    while True:
        if i >= len(buf) or shift > 63:
            raise ValueError("bad varint")
        b = buf[i]
        i += 1
        out |= (b & 0x7F) << shift
        if not b & 0x80:
            return out, i
        shift += 7


def iter_fields(buf: bytes):
    """Yield (field_number, value): int for varint, float for fixed64/32, bytes for length-delimited."""
    i, n = 0, len(buf)
    while i < n:
        tag, i = _varint(buf, i)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            val, i = _varint(buf, i)
            if val >= 1 << 63:
                val -= 1 << 64  # negative int64
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            if i + size > n:
                raise ValueError("truncated fixed field")
            val = struct.unpack_from("<d" if wire == 1 else "<f", buf, i)[0]
            i += size
        elif wire == 2:
            size, i = _varint(buf, i)
            if i + size > n:
                raise ValueError("truncated length-delimited field")
            val = buf[i:i + size]
            i += size
        else:
            raise ValueError(f"unsupported wire type {wire}")
        yield field, val


def _msg(buf: bytes) -> dict:
    """Last-value-wins view of a message without repeated fields."""
    return dict(iter_fields(buf))


def _ltpc(buf: bytes) -> dict:
    m = _msg(buf)
    return {"ltp": m.get(1), "ltt": m.get(2), "cp": m.get(4)}


def _level(buf: bytes) -> tuple:
    """Quote -> (bid_px, bid_qty, ask_px, ask_qty)."""
    m = _msg(buf)
    return m.get(2, 0.0), m.get(1, 0), m.get(4, 0.0), m.get(3, 0)


def _greeks(buf: bytes) -> dict:
    m = _msg(buf)  # proto3 omits zero values, so an absent greek is 0.0
    return {name: m.get(i, 0.0) for i, name in enumerate(("delta", "theta", "gamma", "vega", "rho"), 1)}


def _market_ff(buf: bytes) -> dict:
    m = _msg(buf)
    out = _ltpc(m.get(1, b""))
    out["levels"] = [_level(v) for f, v in iter_fields(m.get(2, b"")) if f == 1][:5]
    if 3 in m:
        out.update(_greeks(m[3]))
    out.update(atp=m.get(5), vtt=m.get(6), oi=m.get(7), iv=m.get(8), tbq=m.get(9), tsq=m.get(10))
    return out


def _feed(buf: bytes) -> dict:
    """One Feed message (oneof ltpc / fullFeed / firstLevelWithGreeks)."""
    for field, val in iter_fields(buf):
        if field == 1:
            return _ltpc(val)
        if field == 2:
            for kind, inner in iter_fields(val):
                if kind == 1:
                    return _market_ff(inner)
                if kind == 2:  # indexFF
                    return _ltpc(_msg(inner).get(1, b""))
        if field == 3:
            m = _msg(val)
            out = _ltpc(m.get(1, b""))
            out["levels"] = [_level(m[2])] if 2 in m else []
            if 3 in m:
                out.update(_greeks(m[3]))
            out.update(vtt=m.get(4), oi=m.get(5), iv=m.get(6))
            return out
    return {}


def decode_feed_response(buf: bytes) -> dict:
    """FeedResponse -> {"type": int, "current_ts": ms, "feeds": {instrument_key: dict}}."""
    out = {"type": 0, "current_ts": None, "feeds": {}}
    for field, val in iter_fields(buf):
        if field == 1:
            out["type"] = val
        elif field == 2:  # map entry: key = 1, value = 2
            entry = _msg(val)
            feed = _feed(entry.get(2, b""))
            if feed:
                out["feeds"][entry.get(1, b"").decode("utf-8")] = feed
        elif field == 3:
            out["current_ts"] = val
    return out


# ------------------------------------------------------------------------------
# WebSocket client
# ------------------------------------------------------------------------------
def authorize(token: str) -> str:
    """One-time wss URL. Never log it: it carries a single-use code."""
    r = requests.get(AUTHORIZE_URL, timeout=8,
                     headers={"Accept": "application/json", "Authorization": f"Bearer {token}"})
    if r.status_code in (401, 403):
        raise FeedAuthError(f"HTTP {r.status_code} on feed authorize")
    r.raise_for_status()
    data = r.json()["data"]
    return data.get("authorized_redirect_uri") or data["authorizedRedirectUri"]


class MarketFeed:
    """Background thread holding the latest state per instrument. It never raises into the caller."""

    def __init__(self, token: str, log=print):
        self.token = token
        self.log = log
        self.auth_error = None
        self._wanted = frozenset()
        self._state = {}
        self._last_data = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    def set_instruments(self, keys):
        self._wanted = frozenset(keys)

    def start(self):
        self._thread = threading.Thread(target=self._run, name="upstox-feed", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def healthy(self) -> bool:
        last = self._last_data
        return last is not None and time.monotonic() - last < STALE_SECS

    def snapshot(self) -> dict:
        """{instrument_key: feed dict}. Entries are replaced, never mutated, so a shallow copy is safe."""
        with self._lock:
            return dict(self._state)

    def apply(self, message: bytes) -> bool:
        decoded = decode_feed_response(message)
        if not decoded["feeds"]:
            return False  # market_info and the like
        with self._lock:
            for key, feed in decoded["feeds"].items():
                feed["feed_ts"] = decoded["current_ts"]
                self._state[key] = feed
        self._last_data = time.monotonic()
        return True

    def _reset(self):
        """Never sample quotes from before a disconnect."""
        self._last_data = None
        with self._lock:
            self._state = {}

    def _send(self, ws, method: str, keys):
        data = {"instrumentKeys": sorted(keys)}
        if method == "sub":
            data["mode"] = MODE
        ws.send(json.dumps({"guid": uuid.uuid4().hex, "method": method, "data": data}).encode("utf-8"))

    def _stream(self, connect):
        with connect(authorize(self.token), open_timeout=10, close_timeout=2, max_size=4 * 1024 * 1024) as ws:
            self.log("WebSocket feed connected.")
            subscribed = frozenset()
            last = time.monotonic()
            while not self._stop.is_set():
                wanted = self._wanted
                if wanted != subscribed:
                    if wanted - subscribed:
                        self._send(ws, "sub", wanted - subscribed)
                    if subscribed - wanted:
                        self._send(ws, "unsub", subscribed - wanted)
                        with self._lock:
                            for key in subscribed - wanted:
                                self._state.pop(key, None)
                    subscribed = wanted
                try:
                    if self.apply(ws.recv(timeout=1)):
                        last = time.monotonic()
                except TimeoutError:
                    pass
                if time.monotonic() - last > RECONNECT_SILENT_SECS:
                    raise TimeoutError("feed silent")

    def _run(self):
        try:
            from websockets.sync.client import connect
        except ImportError:
            self.log("websockets is not installed — WebSocket feed disabled.")
            return
        backoff = 1
        while not self._stop.is_set():
            try:
                self._stream(connect)
            except FeedAuthError as e:
                self.auth_error = e
                self.log(f"WebSocket feed rejected: {e}")
                return
            except Exception as e:  # message text may contain the one-time URL: log the type only
                self.log(f"WebSocket feed error: {type(e).__name__}")
            if self._last_data is not None:
                backoff = 1  # the last connection delivered data
            self._reset()
            self._stop.wait(backoff)
            backoff = min(backoff * 2, MAX_BACKOFF_SECS)
