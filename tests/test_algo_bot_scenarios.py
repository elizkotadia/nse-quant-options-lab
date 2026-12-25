"""
Automated End-to-End Scenario & Edge-Case Regression Suite for FORTRESS-SEBI.
Runs 100% offline in <2 seconds with zero network calls.
Run locally anytime:
    .venv/bin/python -m unittest discover -s tests -v
"""

import os
import sys
import stat
import json
import time
import tempfile
import unittest
import subprocess
from unittest.mock import patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import gcp_fortress_live_daemon as d
import daily_live_readiness_audit as audit


class StubUpstox(d.UpstoxLiveClient):
    def __init__(self):
        super().__init__("dummy_token")
        self.ltp_map = {d.NIFTY_KEY: 25500.0, d.SENSEX_KEY: 82500.0, d.VIX_KEY: 13.5}
        self.quotes_map = {}
        self.chain_map = {}
        self.margin_resp = (150_000.0, 140_000.0)
        self.brokerage_val = 24.0
        self.margin_calls = []
        self.brokerage_calls = []
        self.holiday_resp = {"is_holiday": False, "nse_open": True, "bse_open": True, "reason": "Trading Day", "source": "upstox_api"}

    def get_ltp(self, keys):
        return {k: self.ltp_map[k] for k in keys if k in self.ltp_map}

    def get_quotes(self, keys):
        return {k: self.quotes_map[k] for k in keys if k in self.quotes_map}

    def get_chain_map(self, underlying, expiry):
        return dict(self.chain_map)

    def get_basket_margin(self, legs_payload):
        self.margin_calls.append(legs_payload)
        return self.margin_resp

    def get_exact_brokerage(self, instrument_key, qty, side, price, product=d.PRODUCT_TYPE):
        self.brokerage_calls.append((instrument_key, qty, side, price, product))
        return self.brokerage_val

    def check_exchange_holiday(self, date_str):
        return dict(self.holiday_resp)

    def get_broker_positions(self):
        return {"available": False, "open_count": 0, "positions": [], "note": "Paper mode stub"}


def make_daemon(upstox: StubUpstox, cash: float = 200_000.0, today: str = "2026-12-28"):
    inst = object.__new__(d.FortressLivePaperDaemon)
    inst.upstox = upstox
    inst.gh = None
    inst.today = today
    inst.running = True
    inst.dirty = False
    inst.last_push_ts = 0.0
    inst.last_margin_poll_ts = 0.0
    inst.is_holiday = False
    inst.nse_open = True
    inst.bse_open = True
    inst.is_macro_blackout = False
    inst.is_rbi_mpc = False
    inst.morning_hl = {"NIFTY": (25600.0, 25400.0), "SENSEX": (82800.0, 82200.0)}
    inst.prev_close = {"NIFTY": 25500.0, "SENSEX": 82500.0}
    inst.pf = {
        "id": "plan_opt4_1m", "name": "FORTRESS", "start_date": today, "nifty_start": 25500.0,
        "initial_capital": cash, "cash": cash, "realized_pnl": 0.0, "total_charges": 0.0,
        "liquid_yield_total": 0.0, "total_trades": 0, "win_trades": 0, "holdings": {},
        "journal": [], "equity_history": [],
    }
    inst.pf_swing = {
        "id": "plan_swing", "name": "SWING", "start_date": today, "nifty_start": 25500.0,
        "initial_capital": cash, "cash": cash, "realized_pnl": 0.0, "total_charges": 0.0,
        "liquid_yield_total": 0.0, "total_trades": 0, "win_trades": 0, "holdings": {},
        "open_swings": [], "journal": [], "equity_history": [],
    }
    inst.dstate = {
        "date": today, "entered": {}, "open_legs": [], "entered_legs_history": [],
        "order_audit_log": [], "margin_used": 0.0, "peak_margin_used": 0.0,
        "day_start_eq": cash, "day_start_eq_initialized": True,
        "halted": False, "finalized": False, "otr_stats": dict(upstox.stats),
        "event_guard": {"mode": "NORMAL", "shock_triggered": False},
    }
    inst._save_local_state = lambda: None
    return inst


def sample_sensex_chain(include_ce_wing=True, include_pe_wing=True):
    ch = {
        (82900, "CE"): {"key": "BSE_FO|82900CE", "ltp": 45.0, "bid": 44.5, "ask": 45.5, "oi": 50000},
        (82100, "PE"): {"key": "BSE_FO|82100PE", "ltp": 42.0, "bid": 41.5, "ask": 42.5, "oi": 50000},
    }
    if include_ce_wing:
        ch[(83900, "CE")] = {"key": "BSE_FO|83900CE", "ltp": 3.5, "bid": 3.2, "ask": 3.8, "oi": 20000}
    if include_pe_wing:
        ch[(81100, "PE")] = {"key": "BSE_FO|81100PE", "ltp": 3.0, "bid": 2.8, "ask": 3.2, "oi": 20000}
    return ch


class TestHedgeAndMarginSafety(unittest.TestCase):
    def test_01_missing_ce_wing_aborts_no_naked_short(self):
        u = StubUpstox()
        u.chain_map = sample_sensex_chain(include_ce_wing=False, include_pe_wing=True)
        bot = make_daemon(u)
        bot._enter_hedged_straddle_or_herozero("SENSEX_1300", "SENSEX", "2026-12-31", 400, 3.0, 155000, 20, "15:15", "HZ")
        self.assertEqual(len(bot.dstate["open_legs"]), 0)
        self.assertTrue(bot.dstate["entered"]["SENSEX_1300"])

    def test_02_missing_pe_wing_aborts_no_naked_short(self):
        u = StubUpstox()
        u.chain_map = sample_sensex_chain(include_ce_wing=True, include_pe_wing=False)
        bot = make_daemon(u)
        bot._enter_hedged_straddle_or_herozero("SENSEX_1300", "SENSEX", "2026-12-31", 400, 3.0, 155000, 20, "15:15", "HZ")
        self.assertEqual(len(bot.dstate["open_legs"]), 0)

    def test_03_margin_api_zero_fails_closed(self):
        u = StubUpstox()
        u.chain_map = sample_sensex_chain()
        u.margin_resp = (0.0, 0.0)
        bot = make_daemon(u)
        bot._enter_hedged_straddle_or_herozero("SENSEX_1300", "SENSEX", "2026-12-31", 400, 3.0, 155000, 20, "15:15", "HZ")
        self.assertEqual(len(bot.dstate["open_legs"]), 0)

    def test_04_margin_above_85pct_cap_rejected(self):
        u = StubUpstox()
        u.chain_map = sample_sensex_chain()
        u.margin_resp = (180_000.0, 175_000.0)  # > 85% of 2,00,000 (1,70,000)
        bot = make_daemon(u)
        bot._enter_hedged_straddle_or_herozero("SENSEX_1300", "SENSEX", "2026-12-31", 400, 3.0, 155000, 20, "15:15", "HZ")
        self.assertEqual(len(bot.dstate["open_legs"]), 0)

    def test_05_happy_path_wings_first_nrml_product_parity(self):
        u = StubUpstox()
        u.chain_map = sample_sensex_chain()
        u.margin_resp = (150_000.0, 140_000.0)
        bot = make_daemon(u)
        bot._enter_hedged_straddle_or_herozero("SENSEX_1300", "SENSEX", "2026-12-31", 400, 3.0, 155000, 20, "15:15", "HZ")
        self.assertEqual(len(bot.dstate["open_legs"]), 4)
        # First 2 legs MUST be BUY wings, last 2 SELL shorts
        self.assertEqual([l["side"] for l in bot.dstate["open_legs"]], ["BUY", "BUY", "SELL", "SELL"])
        # Product "D" (NRML) verified across margin & brokerage API calls
        self.assertTrue(all(item["product"] == "D" for item in u.margin_calls[0]))
        self.assertTrue(all(call[4] == "D" for call in u.brokerage_calls))
        self.assertEqual(bot.dstate["peak_margin_used"], 150_000.0)

    def test_06_periodic_15m_margin_poll_captures_span_spike(self):
        u = StubUpstox()
        u.quotes_map = {"BSE_FO|82900CE": {"ltp": 50.0, "bid": 49.5, "ask": 50.5}}
        u.margin_resp = (176_000.0, 168_000.0)
        bot = make_daemon(u)
        bot.last_margin_poll_ts = 0.0
        bot.dstate["margin_used"] = 150_000.0
        bot.dstate["peak_margin_used"] = 150_000.0
        bot.dstate["open_legs"] = [{
            "id": "S1", "symbol": "SENSEX", "ticker": "S1", "key": "BSE_FO|82900CE",
            "side": "SELL", "qty": 20, "entry_px": 45.0, "last_px": 45.0, "entry_charges": 24.0,
            "sl_px": 150.0, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "HZ", "group": "G1", "opened_at": "13:00:00",
        }]
        bot._manage_open_legs("14:00")
        self.assertEqual(bot.dstate["peak_margin_used"], 176_000.0)

    def test_07_pm_buyer_blocked_if_premium_exceeds_free_cash(self):
        u = StubUpstox()
        u.chain_map = {(25700, "CE"): {"key": "NSE_FO|25700CE", "ltp": 150.0, "bid": 149.0, "ask": 151.0, "oi": 10000}}
        bot = make_daemon(u, cash=200_000.0)
        bot.dstate["margin_used"] = 195_000.0  # Only ₹5,000 free, option costs 65*151 = ₹9,815
        bot._check_pm_breakout_buyer("NIFTY", "2026-12-29", 25700.0)
        self.assertEqual(len(bot.dstate["open_legs"]), 0)


class TestExitsKillSwitchAndCrashSafety(unittest.TestCase):
    def test_08_wing_never_closes_before_short_at_1515(self):
        u = StubUpstox()
        # Short quote missing, wing quote present!
        u.quotes_map = {"BSE_FO|WCE": {"ltp": 2.0, "bid": 1.9, "ask": 2.1}}
        bot = make_daemon(u)
        bot.dstate["open_legs"] = [
            {"id": "G1_WCE", "symbol": "SENSEX", "ticker": "WCE", "key": "BSE_FO|WCE", "side": "BUY", "qty": 20, "entry_px": 5.0, "last_px": 5.0, "entry_charges": 24.0, "sl_px": None, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "S", "group": "G1", "opened_at": "13:00:00"},
            {"id": "G1_CE", "symbol": "SENSEX", "ticker": "SCE", "key": "BSE_FO|SCE", "side": "SELL", "qty": 20, "entry_px": 50.0, "last_px": 50.0, "entry_charges": 24.0, "sl_px": 150.0, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "S", "group": "G1", "opened_at": "13:00:00"},
        ]
        bot._manage_open_legs("15:15")
        self.assertEqual(len(bot.dstate["open_legs"]), 2)

    def test_09_short_actively_bought_back_otm_buy_wing_expires_zero_brokerage(self):
        u = StubUpstox()
        u.quotes_map = {
            "BSE_FO|SCE": {"ltp": 0.10, "bid": 0.05, "ask": 0.15},
            "BSE_FO|WCE": {"ltp": 0.05, "bid": 0.05, "ask": 0.10},
        }
        bot = make_daemon(u)
        bot.dstate["open_legs"] = [
            {"id": "G1_WCE", "symbol": "SENSEX", "ticker": "WCE", "key": "BSE_FO|WCE", "side": "BUY", "qty": 20, "entry_px": 5.0, "last_px": 5.0, "entry_charges": 24.0, "sl_px": None, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "S", "group": "G1", "opened_at": "13:00:00"},
            {"id": "G1_CE", "symbol": "SENSEX", "ticker": "SCE", "key": "BSE_FO|SCE", "side": "SELL", "qty": 20, "entry_px": 50.0, "last_px": 50.0, "entry_charges": 24.0, "sl_px": 150.0, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "S", "group": "G1", "opened_at": "13:00:00"},
        ]
        bot._manage_open_legs("15:15")
        self.assertEqual(len(bot.dstate["open_legs"]), 0)
        # Short was actively bought back (brokerage charged once), OTM dust wing expired @ ₹0 (0 brokerage!)
        self.assertEqual(len(u.brokerage_calls), 1)
        self.assertEqual(u.brokerage_calls[0][0], "BSE_FO|SCE")

    def test_10_itm_long_option_force_sold_at_1518(self):
        u = StubUpstox()
        u.quotes_map = {"NSE_FO|ITM": {"ltp": 85.0, "bid": 84.5, "ask": 85.5}}
        bot = make_daemon(u)
        bot.dstate["open_legs"] = [
            {"id": "PM1", "symbol": "NIFTY", "ticker": "ITM", "key": "NSE_FO|ITM", "side": "BUY", "qty": 65, "entry_px": 40.0, "last_px": 40.0, "entry_charges": 24.0, "sl_px": 26.0, "tp_px": 112.0, "exit_hhmm": "15:22", "sleeve": "PM", "group": "PM1", "opened_at": "13:10:00"},
        ]
        bot._manage_open_legs("15:18")
        self.assertEqual(len(bot.dstate["open_legs"]), 0)
        self.assertIn("ITM Exercise STT Guard", bot.pf["journal"][0]["reason"])

    def test_11_kill_switch_latches_even_when_flat_and_no_crash_double_book(self):
        u = StubUpstox()
        u.quotes_map = {"NSE_FO|SCE": {"ltp": 200.0, "bid": 199.0, "ask": 201.0}}
        bot = make_daemon(u, cash=200_000.0)
        saved_open_counts = []
        bot._save_local_state = lambda: saved_open_counts.append(len(bot.dstate["open_legs"]))
        bot.dstate["open_legs"] = [
            {"id": "S1", "symbol": "NIFTY", "ticker": "SCE", "key": "NSE_FO|SCE", "side": "SELL", "qty": 100, "entry_px": 50.0, "last_px": 50.0, "entry_charges": 24.0, "sl_px": 70.0, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "S", "group": "G1", "opened_at": "09:20:00"},
        ]
        bot._manage_open_legs("10:00")
        # C2: First save (inside _close_leg) MUST already see 0 open legs!
        self.assertEqual(saved_open_counts[0], 0)
        # C1: Even though still_open is empty, -7.5% realized loss MUST latch halted=True!
        self.assertTrue(bot.dstate["halted"])

    def test_12_carryover_prior_day_leg_exits_immediately(self):
        u = StubUpstox()
        u.quotes_map = {"NSE_FO|OLD": {"ltp": 12.0, "bid": 11.5, "ask": 12.5}}
        bot = make_daemon(u)
        bot.dstate["open_legs"] = [
            {"id": "OLD1", "symbol": "NIFTY", "ticker": "OLD", "key": "NSE_FO|OLD", "side": "SELL", "qty": 65, "entry_px": 20.0, "last_px": 20.0, "entry_charges": 24.0, "sl_px": 40.0, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "S", "group": "OLD", "opened_at": "09:20:00", "force_exit_now": True},
        ]
        bot._manage_open_legs("09:16")
        self.assertEqual(len(bot.dstate["open_legs"]), 0)
        self.assertIn("Prior-Day Carryover", bot.pf["journal"][0]["reason"])

    def test_13_cold_start_fails_closed_if_both_github_and_backup_missing(self):
        class BrokenGH:
            def fetch_paper_state(self): raise RuntimeError("NAT64 down")
        bot = make_daemon(StubUpstox())
        bot.gh = BrokenGH()
        with tempfile.TemporaryDirectory() as td:
            with patch.object(d, "LOCAL_PF_BACKUP_FILE", os.path.join(td, "missing.json")):
                with self.assertRaises(RuntimeError):
                    bot._load_pfs_from_github()


class TestSEBIOtrLimitsHolidayAndSecurity(unittest.TestCase):
    def test_14_live_fill_never_exceeds_marketable_limit_and_otr_exempt(self):
        for q in [
            {"ltp": 0.50, "bid": 0.45, "ask": 0.55},
            {"ltp": 100.0, "bid": 99.5, "ask": 100.5},
            {"ltp": 12.0, "bid": 0.0, "ask": 0.0},
        ]:
            for sym in ("NIFTY", "SENSEX"):
                lb, ex_b = d.compute_marketable_limit(q, "BUY", sym)
                ls, ex_s = d.compute_marketable_limit(q, "SELL", sym)
                self.assertTrue(ex_b and ex_s)
                self.assertLessEqual(d.live_fill(q, "BUY", sym), lb)
                self.assertGreaterEqual(d.live_fill(q, "SELL", sym), ls)

    def test_15_freeze_qty_exact_2026_lot_multiples(self):
        self.assertEqual(d.FREEZE_QTY["NIFTY"] % 65, 0)
        self.assertEqual(d.FREEZE_QTY["BANKNIFTY"] % 30, 0)
        self.assertEqual(d.FREEZE_QTY["SENSEX"] % 20, 0)
        u = StubUpstox()
        slices = u.build_marketable_limit_orders("NSE_FO|1", "NIFTY", "BUY", 2000, {"ltp": 50.0, "bid": 49.5, "ask": 50.5})
        self.assertEqual([s["quantity"] for s in slices], [1755, 245])
        self.assertTrue(all(s["product"] == "D" and s["order_type"] == "LIMIT" and s["tag"] == d.ALGO_NAME for s in slices))

    def test_16_holiday_gate_christmas_and_unknown_year_fail_closed(self):
        class OfflineUpstox(d.UpstoxLiveClient):
            def __init__(self): super().__init__("dummy")
            def _req(self, *a, **kw): return None
        u = OfflineUpstox()
        h_xmas = u.check_exchange_holiday("2026-12-25")
        self.assertTrue(h_xmas["is_holiday"])
        h_2028 = u.check_exchange_holiday("2028-05-10")
        self.assertTrue(h_2028["is_holiday"])
        self.assertEqual(h_2028["source"], "fail_closed")

    def test_17_gh_curl_hdr_atomic_0600_and_rotates_token(self):
        with tempfile.TemporaryDirectory() as td:
            hf = os.path.join(td, ".gh_curl_hdr")
            gh = d.GitHubNAT64Publisher("token_v1")
            gh._write_hdr_file(hf)
            self.assertEqual(stat.S_IMODE(os.stat(hf).st_mode), 0o600)
            self.assertIn("token_v1", open(hf).read())
            gh.token = "token_v2"
            gh._write_hdr_file(hf)
            self.assertIn("token_v2", open(hf).read())
            self.assertNotIn("token_v1", open(hf).read())

    def test_18_legacy_live_scripts_hard_blocked(self):
        for script in ("live_1m_options_bot.py", "execute_upstox.py"):
            res = subprocess.run([sys.executable, os.path.join(ROOT_DIR, script), "--live"], capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0, f"{script} --live should be blocked!")
            self.assertIn("BLOCKED", res.stdout + res.stderr)

    def test_19_daily_audit_warns_when_daemon_state_missing(self):
        with tempfile.TemporaryDirectory() as td:
            missing_state = os.path.join(td, "missing_state.json")
            with patch.object(audit, "LOCAL_STATE_FILE", missing_state), \
                 patch.object(audit, "AUDIT_DIR", td), \
                 patch.object(audit, "load_env", return_value={}):
                rep = audit.run_daily_audit(push_to_gh=False)
                by_id = {c["id"]: c for c in rep["checks"]}
                self.assertEqual(by_id["overnight"]["status"], "WARN")
                self.assertIn("No local daemon state", by_id["overnight"]["detail"])


if __name__ == "__main__":
    unittest.main()
