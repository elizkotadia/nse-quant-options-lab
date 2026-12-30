"""Offline tests for live_microstructure_recorder.py (no network calls)."""

import ast
import csv
import gzip
import os
import struct
import sys
import tempfile
import threading
import unittest
from datetime import date, datetime, timedelta
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import live_microstructure_recorder as mr  # noqa: E402
import upstox_feed_v3 as f3  # noqa: E402

NOW = datetime(2026, 12, 30, 10, 0, tzinfo=mr.IST)


def quote(ltp, bid=None, ask=None):
    return {
        "last_price": ltp, "oi": 1000, "volume": 500, "average_price": ltp,
        "depth": {"buy": [{"price": bid or 0, "quantity": 75}], "sell": [{"price": ask or 0, "quantity": 150}]},
    }


class FakeClient:
    def __init__(self, nifty=24012.0, sensex=78960.0):
        self.spots = {mr.NIFTY_KEY: nifty, mr.SENSEX_KEY: sensex, mr.BANKNIFTY_KEY: 52000.0, mr.VIX_KEY: 13.5}
        self.calls = []

    def contracts(self, underlying_key, today):
        step, mid = (50, 24000) if underlying_key == mr.NIFTY_KEY else (100, 79000)
        chain = {(mid + i * step, t): f"{underlying_key}:{mid + i * step}{t}"
                 for i in range(-20, 21) for t in ("CE", "PE")}
        return "2026-12-31", chain

    def quotes(self, keys):
        self.calls.append(list(keys))
        return {k: quote(self.spots[k]) if k in self.spots else quote(100.0, 99.5, 100.5) for k in keys}


class TestQuoteParsing(unittest.TestCase):
    def test_depth_and_spread(self):
        p = mr.parse_quote(quote(100.2, 99.0, 101.0))
        self.assertEqual((p["bid_px"], p["bid_qty"], p["ask_px"], p["ask_qty"]), (99.0, 75, 101.0, 150))
        self.assertEqual(p["spread_pts"], 2.0)
        self.assertEqual(p["spread_pct"], 2.0)
        self.assertEqual((p["oi"], p["volume"], p["avg_price"]), (1000, 500, 100.2))

    def test_one_sided_or_missing_depth_gives_blanks(self):
        one = mr.parse_quote(quote(5.0, bid=4.9))
        self.assertIsNone(one["ask_px"])
        self.assertIsNone(one["ask_qty"])
        self.assertIsNone(one["spread_pts"])
        empty = mr.parse_quote({"last_price": 24000.0, "depth": {"buy": [], "sell": []}})
        self.assertIsNone(empty["bid_px"])
        self.assertIsNone(empty["spread_pct"])


class TestImpliedVol(unittest.TestCase):
    def test_round_trip(self):
        for opt_type in ("CE", "PE"):
            for strike in (23850, 24000, 24150):
                for t in (2 / (365 * 24), 1 / 365, 7 / 365):
                    for sigma in (0.08, 0.15, 0.60):
                        price = mr.bs_price(24000, strike, t, sigma, opt_type)
                        if price < 0.05:  # below one tick: IV is not identifiable
                            continue
                        iv = mr.implied_vol(price, 24000, strike, t, opt_type)
                        self.assertIsNotNone(iv)
                        repriced = mr.bs_price(24000, strike, t, iv, opt_type)
                        self.assertAlmostEqual(repriced, price, places=4)
                        if strike == 24000:
                            self.assertAlmostEqual(iv, sigma, places=5)

    def test_known_textbook_value(self):
        # Hull: S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.759, put 0.808
        self.assertAlmostEqual(mr.implied_vol(4.759, 42, 40, 0.5, "CE", r=0.10), 0.20, places=3)
        self.assertAlmostEqual(mr.implied_vol(0.808, 42, 40, 0.5, "PE", r=0.10), 0.20, places=3)

    def test_unsolvable_inputs(self):
        self.assertIsNone(mr.implied_vol(50, 24000, 23800, 1 / 365, "CE"))  # below intrinsic
        self.assertIsNone(mr.implied_vol(100, 24000, 24000, 0.0, "CE"))     # expired
        self.assertIsNone(mr.implied_vol(None, 24000, 24000, 0.01, "CE"))
        self.assertIsNone(mr.implied_vol(100, None, 24000, 0.01, "CE"))


class TestRecentering(unittest.TestCase):
    def test_center_rules(self):
        self.assertEqual(mr.next_center(None, 24026, 50), 24050)
        self.assertEqual(mr.next_center(24000, 24099, 50), 24000)
        self.assertEqual(mr.next_center(24000, 24100, 50), 24100)
        self.assertEqual(mr.next_center(24000, 23900, 50), 23900)
        self.assertEqual(mr.next_center(79000, 79199, 100), 79000)
        self.assertEqual(mr.next_center(79000, 78800, 100), 78800)
        self.assertEqual(mr.next_center(24000, None, 50), 24000)

    def test_poll_batches_and_recenters(self):
        client = FakeClient()
        rec = mr.Recorder(client)
        rows = rec.poll(NOW)
        self.assertEqual(len(rows), 4 + 14 + 14)
        self.assertEqual(len(client.calls), 2)  # bootstrap + batch
        self.assertEqual(rec.centers, {"NIFTY": 24000, "BANKNIFTY": 52000, "SENSEX": 79000})

        client.spots[mr.NIFTY_KEY] = 24120.0
        rec.poll(NOW)
        self.assertEqual(len(client.calls), 3)  # steady state: exactly one call
        self.assertEqual(rec.centers["NIFTY"], 24100)
        rows = rec.poll(NOW)
        strikes = sorted({r["strike"] for r in rows if r["symbol"] == "NIFTY" and r.get("opt_type")})
        self.assertEqual(strikes, list(range(23950, 24251, 50)))

    def test_option_row_fields(self):
        rows = mr.Recorder(FakeClient()).poll(NOW)
        opt = next(r for r in rows if r.get("opt_type") == "CE" and r["symbol"] == "NIFTY" and r["strike"] == 24000)
        self.assertEqual(set(opt), set(mr.FIELDS))
        self.assertEqual((opt["dte"], opt["spot"], opt["vix"], opt["expiry"]), (1, 24012.0, 13.5, "2026-12-31"))
        self.assertGreater(opt["iv_bs"], 0)


class TestStorage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.dir, "2026-12-30.csv.gz")

    def read(self):
        with gzip.open(self.path, "rt") as f:
            return list(csv.DictReader(f))

    def test_flush_appends_with_single_header(self):
        rec = mr.Recorder(FakeClient(), data_dir=self.dir)
        for _ in range(2):
            rec.poll(NOW)
            self.assertTrue(rec.flush(NOW.date()))
            self.assertEqual(rec.buffer, [])
        rows = self.read()
        self.assertEqual(len(rows), 64)
        self.assertNotIn("ts_ist", [r["ts_ist"] for r in rows])

    def test_truncated_member_is_repaired_before_append(self):
        mr.append_rows(self.path, [{"ts_ist": "a"}])
        with open(self.path, "ab") as f:
            f.write(gzip.compress(b"x" * 500)[:20])
        rec = mr.Recorder(FakeClient(), data_dir=self.dir)
        rec.buffer = [{"ts_ist": "b"}]
        self.assertTrue(rec.flush(NOW.date()))
        self.assertEqual([r["ts_ist"] for r in self.read()], ["a", "b"])

    def test_failed_flush_keeps_buffer(self):
        rec = mr.Recorder(FakeClient(), data_dir=self.dir)
        rec.buffer = [{"ts_ist": "a"}]
        with mock.patch.object(mr, "append_rows", side_effect=OSError("disk full")):
            self.assertFalse(rec.flush(NOW.date()))
        self.assertEqual(len(rec.buffer), 1)

    def make(self, day: date, size: int = 10):
        path = os.path.join(self.dir, f"{day.isoformat()}.csv.gz")
        with open(path, "wb") as f:
            f.write(b"0" * size)
        return os.path.basename(path)

    def test_retention_by_age_and_size(self):
        today = date(2026, 12, 30)
        self.make(today - timedelta(days=61))
        self.make(today - timedelta(days=60))
        kept = self.make(today - timedelta(days=59))
        mr.enforce_retention(self.dir, today)
        self.assertEqual(os.listdir(self.dir), [kept])

        newer = self.make(today - timedelta(days=1), 60)
        cur = self.make(today, 60)
        mr.enforce_retention(self.dir, today, max_bytes=125)
        self.assertEqual(sorted(os.listdir(self.dir)), [newer, cur])
        mr.enforce_retention(self.dir, today, max_bytes=1)
        self.assertEqual(os.listdir(self.dir), [cur])  # today is never deleted


# ------------------------------------------------------------------------------
# Protobuf encoding helpers (mirror of MarketDataFeed.proto, for tests only)
# ------------------------------------------------------------------------------
def varint(n):
    n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def pint(field, n):
    return varint(field << 3) + varint(n)


def pdbl(field, x):
    return varint(field << 3 | 1) + struct.pack("<d", x)


def pmsg(field, *parts):
    body = b"".join(parts)
    return varint(field << 3 | 2) + varint(len(body)) + body


def ltpc(ltp, ltt=1798605081000, cp=90.0):
    return pmsg(1, pdbl(1, ltp), pint(2, ltt), pint(3, 75), pdbl(4, cp))


LEVELS = [(100.0 - i * 0.05, 10 * (i + 1), 100.1 + i * 0.05, 5 * (i + 1)) for i in range(5)]


def option_feed(ltp=100.05, levels=LEVELS):
    quotes = [pmsg(1, pint(1, bq), pdbl(2, bp), pint(3, aq), pdbl(4, ap)) for bp, bq, ap, aq in levels]
    market_ff = pmsg(1, ltpc(ltp), pmsg(2, *quotes), pmsg(3, pdbl(1, 0.5), pdbl(2, -12.0), pdbl(3, 0.001), pdbl(4, 11.0)),
                     pmsg(4, pmsg(1, pmsg(1, b"1d"))), pdbl(5, 99.0), pint(6, 12345), pdbl(7, 5000.0),
                     pdbl(8, 0.12), pdbl(9, 800.0), pdbl(10, 700.0), pint(16, 1))
    return pmsg(2, market_ff) + pint(4, 1)


def index_feed(ltp):
    return pmsg(2, pmsg(2, ltpc(ltp)))


def response(feeds, ts=1798605082000):
    entries = [pmsg(2, pmsg(1, k.encode()), pmsg(2, v)) for k, v in feeds.items()]
    return pint(1, 1) + b"".join(entries) + pint(3, ts)


class TestProtobufDecoder(unittest.TestCase):
    def test_full_market_and_index_feed(self):
        d = f3.decode_feed_response(response({"NSE_FO|1": option_feed(), mr.NIFTY_KEY: index_feed(24012.0)}))
        self.assertEqual((d["type"], d["current_ts"]), (1, 1798605082000))
        opt = d["feeds"]["NSE_FO|1"]
        self.assertEqual((opt["ltp"], opt["ltt"], opt["cp"]), (100.05, 1798605081000, 90.0))
        self.assertEqual(opt["levels"], LEVELS)
        self.assertEqual((opt["delta"], opt["theta"], opt["gamma"], opt["vega"], opt["rho"]),
                         (0.5, -12.0, 0.001, 11.0, 0.0))  # absent rho is proto3 zero
        self.assertEqual((opt["atp"], opt["vtt"], opt["oi"], opt["iv"], opt["tbq"], opt["tsq"]),
                         (99.0, 12345, 5000.0, 0.12, 800.0, 700.0))
        self.assertEqual(d["feeds"][mr.NIFTY_KEY], {"ltp": 24012.0, "ltt": 1798605081000, "cp": 90.0})

    def test_market_info_negative_int_and_truncation(self):
        info = pint(1, 2) + pmsg(4, pmsg(1, pmsg(1, b"NSE_FO"), pint(2, 2)))
        self.assertEqual(f3.decode_feed_response(info)["feeds"], {})
        self.assertEqual(list(f3.iter_fields(pint(1, -5))), [(1, -5)])
        whole = response({"NSE_FO|1": option_feed()})
        with self.assertRaises(ValueError):
            f3.decode_feed_response(whole[:40])


class TestDepth(unittest.TestCase):
    def test_imbalance_and_compact_levels(self):
        d = mr.depth_stats(LEVELS)
        self.assertEqual((d["total_bid_qty_5"], d["total_ask_qty_5"]), (150, 75))
        self.assertEqual(d["depth_imbalance_5"], round(75 / 225, 4))
        self.assertEqual((d["bid_px"], d["bid_qty"], d["ask_px"], d["ask_qty"]), (100.0, 10, 100.1, 5))
        self.assertEqual(d["bid_2_5"], "99.95:20|99.9:30|99.85:40|99.8:50")
        self.assertEqual(len(d["ask_2_5"].split("|")), 4)

    def test_one_sided_and_empty_book(self):
        d = mr.depth_stats([(5.0, 75, 0.0, 0)])
        self.assertEqual(d["depth_imbalance_5"], 1.0)
        self.assertIsNone(d["ask_px"])
        self.assertIsNone(d["spread_pts"])
        empty = mr.depth_stats([])
        self.assertIsNone(empty["depth_imbalance_5"])
        self.assertIsNone(empty["total_bid_qty_5"])


class TestOneSecondSampling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.rec = mr.Recorder(FakeClient(), data_dir=self.dir)
        self.feed = f3.MarketFeed("x", log=lambda *_: None)
        self.feed.apply(response({mr.NIFTY_KEY: index_feed(24012.0)}))
        keys = self.rec.instruments(self.feed.snapshot())
        self.key = next(k for k, v in self.rec._option_keys().items() if v[2:] == (24000, "CE"))
        self.assertIn(self.key, keys)
        self.feed.apply(response({self.key: option_feed()}))

    def test_one_row_per_instrument_per_second_and_only_on_change(self):
        rows = self.rec.sample(self.feed.snapshot(), NOW)
        self.assertEqual([r["symbol"] for r in rows], ["NIFTY", "NIFTY"])
        self.feed.apply(response({self.key: option_feed(101.0)}))
        self.assertEqual(self.rec.sample(self.feed.snapshot(), NOW + timedelta(milliseconds=900)), [])
        later = self.rec.sample(self.feed.snapshot(), NOW + timedelta(seconds=1))
        self.assertEqual([r["ltp"] for r in later], [101.0])  # latest state; unchanged index skipped
        self.feed.apply(response({self.key: option_feed(101.0)}, ts=1798605099000))  # same content, new message
        self.assertEqual(self.rec.sample(self.feed.snapshot(), NOW + timedelta(seconds=2)), [])

    def test_1s_file_is_separate_with_compatible_header(self):
        self.rec.sample(self.feed.snapshot(), NOW)
        self.assertTrue(self.rec.flush_ws(NOW.date()))
        self.assertEqual(os.listdir(self.dir), ["2026-12-30_1s.csv.gz"])
        with gzip.open(os.path.join(self.dir, "2026-12-30_1s.csv.gz"), "rt") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        self.assertEqual(reader.fieldnames[:len(mr.FIELDS)], mr.FIELDS)
        opt = rows[1]
        self.assertEqual((opt["strike"], opt["opt_type"], opt["iv_exch"], opt["delta"]), ("24000", "CE", "0.12", "0.5"))

    def test_retention_treats_1s_files_separately(self):
        for name in ("2026-10-01.csv.gz", "2026-10-01_1s.csv.gz"):
            open(os.path.join(self.dir, name), "wb").close()
        mr.enforce_retention(self.dir, NOW.date())
        self.assertEqual(os.listdir(self.dir), ["2026-10-01_1s.csv.gz"])
        mr.enforce_retention(self.dir, NOW.date(), suffix="_1s.csv.gz")
        self.assertEqual(os.listdir(self.dir), [])


class FakeFeed:
    def __init__(self, healthy, stop):
        self.auth_error = None
        self._healthy, self._stop = healthy, stop
        self.stopped = False

    def set_instruments(self, keys):
        pass

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def snapshot(self):
        return {}

    def healthy(self):
        self._stop.set()  # one loop iteration
        return self._healthy


class TestFallback(unittest.TestCase):
    def run_once(self, rest_fallback):
        stop = threading.Event()
        feed = FakeFeed(False, stop)
        rec = mr.Recorder(FakeClient(), data_dir=tempfile.mkdtemp(dir=self.dir))
        with mock.patch.object(f3, "STALE_SECS", 0):
            mr.run_ws_session(rec, feed, stop, rest_fallback, clock=lambda: NOW)
        self.assertTrue(feed.stopped)
        return os.listdir(rec.data_dir)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def test_auto_polls_rest_when_feed_is_down_but_ws_does_not(self):
        self.assertEqual(self.run_once(True), ["2026-12-30.csv.gz"])
        self.assertEqual(self.run_once(False), [])


class TestSession(unittest.TestCase):
    def test_stop_flushes_buffer(self):
        with tempfile.TemporaryDirectory() as d:
            stop = threading.Event()
            rec = mr.Recorder(FakeClient(), data_dir=d)
            real_poll = rec.poll

            def poll_then_stop(now):
                real_poll(now)
                stop.set()

            rec.poll = poll_then_stop
            mr.run_session(rec, stop, clock=lambda: NOW)
            self.assertTrue(os.path.exists(os.path.join(d, "2026-12-30.csv.gz")))

    def test_weekend_and_after_close_exit_without_network(self):
        for when in (datetime(2027, 1, 2, 10, 0, tzinfo=mr.IST), NOW.replace(hour=15, minute=31)):
            with mock.patch.object(mr, "now_ist", return_value=when), \
                 mock.patch.object(mr, "UpstoxReader") as reader:
                self.assertEqual(mr.main([]), 0)
                reader.assert_not_called()

    def test_holiday_fallback_is_fail_closed(self):
        client = mr.UpstoxReader("x")
        with mock.patch.object(client, "_get", return_value=None):
            self.assertEqual(client.open_exchanges("2026-12-25"), (False, False))
            self.assertEqual(client.open_exchanges("2026-12-30"), (True, True))
            self.assertEqual(client.open_exchanges("2029-01-03"), (False, False))

    def test_fallback_calendar_matches_daemon(self):
        with open(os.path.join(ROOT, "gcp_fortress_live_daemon.py")) as f:
            tree = ast.parse(f.read())
        daemon = next(ast.literal_eval(n.value) for n in tree.body
                      if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "NSE_HOLIDAYS_FALLBACK")
        self.assertEqual(set(daemon), mr.NSE_HOLIDAYS_FALLBACK)


if __name__ == "__main__":
    unittest.main()
