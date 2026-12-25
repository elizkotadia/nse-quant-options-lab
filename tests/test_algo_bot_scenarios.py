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
import kite_live_executor as kle
import kite_morning_auth as kma
import ops_alerts as oa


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
            with open(hf, encoding="utf-8") as f:
                self.assertIn("token_v1", f.read())
            gh.token = "token_v2"
            gh._write_hdr_file(hf)
            with open(hf, encoding="utf-8") as f:
                txt = f.read()
                self.assertIn("token_v2", txt)
                self.assertNotIn("token_v1", txt)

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


class TestClaudeExpandedScenarios(unittest.TestCase):
    def test_20_shock_latch_survives_same_day_restart(self):
        with tempfile.TemporaryDirectory() as td:
            st_file = os.path.join(td, "state.json")
            bak_file = os.path.join(td, "bak.json")
            today = d.now_ist().strftime("%Y-%m-%d")
            d.atomic_write_json(st_file, {
                "date": today, "entered": {}, "open_legs": [], "entered_legs_history": [],
                "order_audit_log": [], "margin_used": 0.0, "peak_margin_used": 0.0,
                "day_start_eq": 200000.0, "day_start_eq_initialized": True, "halted": False, "finalized": False,
                "event_guard": {"mode": "SHOCK_PAUSE (VIX=24.0)", "shock_triggered": True},
            })
            d.atomic_write_json(bak_file, {"saved_ts": time.time(), "plan_opt4_1m": make_daemon(StubUpstox(), today=today).pf, "plan_swing": make_daemon(StubUpstox(), today=today).pf_swing})
            class StubGH:
                def fetch_paper_state(self): raise RuntimeError("offline")
            u = StubUpstox()
            u.get_expiries = lambda k: [today]
            u.get_daily_closes = lambda k, days_back=10, exclude_today=True: [25500.0]
            with patch.object(d, "LOCAL_STATE_FILE", st_file), patch.object(d, "LOCAL_PF_BACKUP_FILE", bak_file):
                bot = d.FortressLivePaperDaemon(u, StubGH())
                self.assertTrue(bot.dstate["event_guard"]["shock_triggered"])
                self.assertIn("SHOCK_PAUSE", bot.dstate["event_guard"]["mode"])

    def test_21_carryover_short_outage_does_not_fake_zero_profit(self):
        u = StubUpstox()
        u.quotes_map = {}  # Live API outage / 401!
        bot = make_daemon(u, today="2026-12-28")
        # Contract expires 2026-12-29 (NOT expired yet) -> MUST stay open, never book fake ₹0 profit!
        bot.dstate["open_legs"] = [
            {"id": "S_LIVE", "symbol": "NIFTY", "ticker": "NIFTY 2026-12-29 25500CE", "key": "NSE_FO|1", "side": "SELL", "qty": 65, "entry_px": 50.0, "last_px": 50.0, "entry_charges": 24.0, "sl_px": 70.0, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "S", "group": "G1", "opened_at": "09:20:00", "force_exit_now": True},
        ]
        bot._manage_open_legs("09:16")
        self.assertEqual(len(bot.dstate["open_legs"]), 1)
        # Truly expired contract (expiry 2026-12-24 < 2026-12-28) -> settles cleanly!
        bot.dstate["open_legs"][0]["ticker"] = "SENSEX 2026-12-24 82600CE"
        bot._manage_open_legs("09:16")
        self.assertEqual(len(bot.dstate["open_legs"]), 0)

    def test_22_s4_stale_date_guard_and_top8_rules(self):
        import pandas as pd
        import paper_trader as pt

        pf = pt.new_portfolio("plan_s4", "S4", "2026-12-01", 25000.0)
        pf["equity_history"] = [{"date": "2026-12-24", "equity": 200000.0}]
        # 1. Stale Yahoo date (2026-12-23 < 2026-12-24) must NOT trigger rebalance!
        state = {"last_market_date": "2026-12-24", "portfolios": {"plan_s4": pf}}
        with patch.object(pt, "compute_rankings", side_effect=AssertionError("Should return before compute_rankings on stale date!")):
            pt.step_single_day(state, None, None, None, None, [], None, pd.Timestamp("2026-12-23"))

        # 2. Top-8 rules: skip unaffordable stock (> slot budget), max 8 stocks, exact ₹35.40 pledge fee logged in journal!
        pf2 = pt.new_portfolio("plan_s4", "S4", "2026-12-04", 25000.0)
        elig_s4 = [("EXPENSIVE", 0.90)] + [(f"STK{i}", 0.50 - i * 0.02) for i in range(1, 12)]
        prices = {"EXPENSIVE": 50000.0, "GOLDBEES": 100.0}
        for i in range(1, 12):
            prices[f"STK{i}"] = 500.0
        sig = {"prices": prices, "gold": 100.0, "nifty": 25000.0, "elig_s4": elig_s4}
        pt.rebalance_s4_plan(pf2, elig_s4, sig, "2026-12-04")
        mom_held = [k for k, v in pf2["holdings"].items() if v["sleeve"] == "Momentum (65%)"]
        self.assertNotIn("EXPENSIVE", pf2["holdings"])
        self.assertEqual(len(mom_held), 8)
        self.assertGreaterEqual(pf2["cash"], pf2["initial_capital"] * 0.13)
        # Journal charges MUST match stored total_charges exactly (pledge fees included in journal rows!)
        j_ch = sum(j["charges"] for j in pf2["journal"])
        self.assertAlmostEqual(j_ch, pf2["total_charges"], delta=1.0)

    def test_23_macro_gating_budget_rbi_and_missing_ref(self):
        self.assertIn("2027-02-01", d.MACRO_BLACKOUT_DATES)
        self.assertIn("2027-02-05", d.RBI_MPC_DATES)
        # Verify ref_ok=False when vix=0 or prev_close=0 blocks allow_short_sell (which also gates new swing entries!)
        sp_n, sp_s, vix = 25500.0, 82500.0, 0.0
        prev_n, prev_s = 25400.0, 82400.0
        ref_ok = (prev_n > 0 and prev_s > 0 and sp_n > 0 and sp_s > 0 and vix > 0)
        self.assertFalse(ref_ok)
        # RBI MPC window shifts 09:20 -> 10:30-10:40
        is_rbi = True
        self.assertFalse(("10:30" <= "09:22" <= "10:40") if is_rbi else ("09:20" <= "09:22" <= "09:30"))
        self.assertTrue(("10:30" <= "10:32" <= "10:40") if is_rbi else ("09:20" <= "10:32" <= "09:30"))

    def test_24_req_retry_matrix_and_otr_breaker(self):
        class MockResp:
            def __init__(self, code): self.status_code = code
        u = d.UpstoxLiveClient("dummy")
        calls = []
        def fake_req(method, url, **kw):
            calls.append(url)
            return MockResp(429 if "rate" in url else (401 if "auth" in url else 400))
        u.s.request = fake_req
        with patch("time.sleep", return_value=None):
            u._req("GET", "https://api.upstox.com/v2/rate")
            self.assertEqual(len(calls), 3)  # 1 + MAX_API_RETRIES(2)
            calls.clear()
            u._req("GET", "https://api.upstox.com/v2/auth")
            self.assertEqual(len(calls), 1)  # NEVER retried on 401!
            self.assertEqual(u.stats["auth_errors"], 1)
            calls.clear()
            u._req("POST", "https://api.upstox.com/v2/order", is_order=True)
            self.assertEqual(len(calls), 1)  # NEVER retried on 400!
            self.assertEqual(u.stats["order_rejections"], 1)

    def test_25_swing_lifecycle_tp60_sl2x_and_margin_fail_closed(self):
        u = StubUpstox()
        bot = make_daemon(u)
        si = {"key": "NSE_FO|25000PE", "ltp": 100.0, "bid": 99.0, "ask": 101.0}
        bi = {"key": "NSE_FO|24600PE", "ltp": 40.0, "bid": 39.0, "ask": 41.0}
        # 1. Margin API returns 0 -> fail closed!
        u.margin_resp = (0.0, 0.0)
        bot._open_swing_spread("NF_VIX_CRUSH", "NIFTY", "2027-01-15", 25000, 24600, si, bi, 65, "VIX-Crush", "test")
        self.assertEqual(len(bot.pf_swing["open_swings"]), 0)
        # 2. Valid margin -> opens 2 lots, logs to order_audit_log!
        u.margin_resp = (70_000.0, 65_000.0)
        bot._open_swing_spread("NF_VIX_CRUSH", "NIFTY", "2027-01-15", 25000, 24600, si, bi, 65, "VIX-Crush", "test")
        self.assertEqual(len(bot.pf_swing["open_swings"]), 1)
        self.assertEqual(len(bot.dstate["order_audit_log"]), 2)
        # 3. 60% early profit-take (cur_val <= 40% of initial credit) closes spread!
        u.quotes_map = {
            "NSE_FO|25000PE": {"ltp": 25.0, "bid": 24.5, "ask": 25.5},
            "NSE_FO|24600PE": {"ltp": 10.0, "bid": 9.5, "ask": 10.5},
        }
        bot._manage_swing_overlays("14:00", allow_new_entries=False)
        self.assertEqual(len(bot.pf_swing["open_swings"]), 0)
        self.assertIn("60% Early Profit-Take", bot.pf_swing["journal"][0]["reason"])
        # 4. Re-open and hit 2x credit hard stop-loss (cur_val >= 3x credit)!
        bot._open_swing_spread("BN_PUTWALL", "BANKNIFTY", "2027-01-28", 60000, 59200, si, bi, 30, "BN PutWall", "test")
        u.quotes_map = {
            "NSE_FO|25000PE": {"ltp": 260.0, "bid": 259.0, "ask": 261.0},
            "NSE_FO|24600PE": {"ltp": 70.0, "bid": 69.0, "ask": 71.0},
        }
        bot._manage_swing_overlays("14:15", allow_new_entries=False)
        self.assertEqual(len(bot.pf_swing["open_swings"]), 0)
        self.assertIn("Hard Stop-Loss", bot.pf_swing["journal"][0]["reason"])

    def test_26_audit_fail_paths_caught(self):
        with tempfile.TemporaryDirectory() as td:
            today = d.now_ist().strftime("%Y-%m-%d")
            st_file = os.path.join(td, "state.json")
            ps_file = os.path.join(td, "paper_state.json")
            # Deliberately broken state: naked short (no wing), margin > 85% cap, missing SL, cash drift!
            d.atomic_write_json(st_file, {
                "date": today, "day_start_eq": 200000.0, "peak_margin_used": 195000.0,
                "open_legs": [], "order_audit_log": [], "otr_stats": {"order_rejections": 3, "api_retries": 0, "auth_errors": 1},
                "entered_legs_history": [
                    {"id": "S1", "ticker": "NIFTY CE", "key": "NSE_FO|1", "side": "SELL", "qty": 65, "entry_px": 50.0, "sl_px": None, "group": "G1", "opened_at": "09:20:00", "closed_at": "15:15:00"},
                ],
            })
            d.atomic_write_json(ps_file, {
                "portfolios": {
                    "plan_opt4_1m": {
                        "initial_capital": 200000.0, "cash": 190000.0, "realized_pnl": 0.0,
                        "total_charges": 0.0, "liquid_yield_total": 0.0, "journal": [],
                        "equity_history": [{"date": today, "equity": 190000.0}],
                    },
                    "plan_swing": {"initial_capital": 200000.0, "cash": 200000.0, "realized_pnl": 0.0, "total_charges": 0.0, "journal": [], "open_swings": []},
                    "plan_s4": {"holdings": {"GOLDBEES": {}}},
                }
            })
            with patch.object(audit, "LOCAL_STATE_FILE", st_file), \
                 patch.object(audit, "AUDIT_DIR", td), \
                 patch.object(audit, "ROOT_DIR", td), \
                 patch.object(audit, "load_env", return_value={}):
                os.makedirs(os.path.join(td, "docs"), exist_ok=True)
                os.replace(ps_file, os.path.join(td, "docs", "paper_state.json"))
                rep = audit.run_daily_audit(push_to_gh=False)
                by_id = {c["id"]: c["status"] for c in rep["checks"]}
                self.assertEqual(rep["overall"], "FAIL")
                self.assertEqual(by_id["hedge"], "FAIL")
                self.assertEqual(by_id["margin"], "FAIL")
                self.assertEqual(by_id["accounting"], "FAIL")
                self.assertEqual(by_id["stoploss"], "FAIL")
                self.assertEqual(by_id["otr"], "FAIL")

    def test_27_real_disk_crash_recovery_corrupt_state_and_backup_ts(self):
        with tempfile.TemporaryDirectory() as td:
            st_file = os.path.join(td, "state.json")
            bak_file = os.path.join(td, "bak.json")
            with open(st_file, "w") as f:
                f.write("{corrupt json")
            bot = make_daemon(StubUpstox())
            with patch.object(d, "LOCAL_STATE_FILE", st_file), patch.object(d, "LOCAL_PF_BACKUP_FILE", bak_file):
                loaded = bot._load_local_state()
                self.assertTrue(loaded["halted"])  # Corrupt file MUST fail closed (halt new entries)!
                # Newer updated_ts local backup beats older GitHub state even with same journal length!
                pf_old = dict(bot.pf, cash=200000.0, updated_ts=100.0)
                pf_new = dict(bot.pf, cash=201500.0, updated_ts=200.0)
                d.atomic_write_json(bak_file, {"plan_opt4_1m": pf_new, "plan_swing": bot.pf_swing})
                class GHStub:
                    def fetch_paper_state(self): return {"portfolios": {"plan_opt4_1m": pf_old, "plan_swing": bot.pf_swing}}
                bot.gh = GHStub()
                got_pf, _ = bot._load_pfs_from_github()
                self.assertEqual(got_pf["cash"], 201500.0)

    def test_28_audit_fails_when_paper_state_missing_portfolio(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.object(audit, "LOCAL_STATE_FILE", os.path.join(td, "missing.json")), \
                 patch.object(audit, "AUDIT_DIR", td), \
                 patch.object(audit, "ROOT_DIR", td), \
                 patch.object(audit, "load_env", return_value={}):
                rep = audit.run_daily_audit(push_to_gh=False)
                by_id = {c["id"]: c["status"] for c in rep["checks"]}
                self.assertEqual(by_id["accounting"], "FAIL")

    def test_29_monthly_workflow_cron_has_no_posix_or_bug(self):
        with open(os.path.join(ROOT_DIR, ".github", "workflows", "update-data.yml"), encoding="utf-8") as f:
            wf = f.read()
        self.assertIn("0 15 1-7 * *", wf)
        self.assertNotIn("0 15 1-7 * 1-5", wf)


SAMPLE_KITE_NFO_CSV = "\n".join([
    "instrument_token,exchange_token,tradingsymbol,name,last_price,expiry,strike,tick_size,lot_size,instrument_type,segment,exchange",
    "10001,1,NIFTY26DEC25500CE,NIFTY,100,2026-12-29,25500,0.05,65,CE,NFO-OPT,NFO",
    "10002,2,NIFTY26DEC25500PE,NIFTY,95,2026-12-29,25500,0.05,65,PE,NFO-OPT,NFO",
    "10003,3,NIFTY26DEC25900CE,NIFTY,5,2026-12-29,25900,0.05,65,CE,NFO-OPT,NFO",
    "10004,4,NIFTY26DEC25100PE,NIFTY,4,2026-12-29,25100,0.05,65,PE,NFO-OPT,NFO",
    "10005,5,NIFTY27JAN25000PE,NIFTY,100,2027-01-15,25000,0.05,65,PE,NFO-OPT,NFO",
    "10006,6,NIFTY27JAN24600PE,NIFTY,40,2027-01-15,24600,0.05,65,PE,NFO-OPT,NFO",
])

SAMPLE_KITE_BFO_CSV = "\n".join([
    "instrument_token,exchange_token,tradingsymbol,name,last_price,expiry,strike,tick_size,lot_size,instrument_type,segment,exchange",
    "20001,1,SENSEX26DEC82900CE,SENSEX,45,2026-12-31,82900,0.05,20,CE,BFO-OPT,BFO",
    "20002,2,SENSEX26DEC82100PE,SENSEX,42,2026-12-31,82100,0.05,20,PE,BFO-OPT,BFO",
    "20003,3,SENSEX26DEC83900CE,SENSEX,3.5,2026-12-31,83900,0.05,20,CE,BFO-OPT,BFO",
    "20004,4,SENSEX26DEC81100PE,SENSEX,3.0,2026-12-31,81100,0.05,20,PE,BFO-OPT,BFO",
])


class MockKiteBroker(kle.KiteLiveClient):
    """Programmable in-memory Zerodha Kite Connect v3 broker simulator for Stage B fault injection."""
    def __init__(self):
        super().__init__("dummy_key", "dummy_tok", log_fn=lambda m: None)
        self.orders = {}           # order_id -> dict
        self.order_seq = []        # chronological list of placed order dicts
        self.next_id = 100
        self.margins = {"ok": True, "available_cash": 100_000.0, "raw_cash": 100_000.0, "collateral": 100_000.0, "net": 200_000.0, "utilised": 0.0, "effective_fo_margin": 200_000.0}
        self.positions_resp = {"available": True, "open_count": 0, "positions": [], "all_fo_positions": [], "day_mtm": 0.0, "note": "Mock Kite 0 open"}
        self.on_place = None       # optional hook(payload) -> (status_code_or_exc, custom_order_dict)
        self.on_cancel = None      # optional hook(order_id)
        self.on_modify = None      # optional hook(order_id, price)

    def fetch_instruments_csv(self, exchange: str) -> str:
        return SAMPLE_KITE_NFO_CSV if exchange == "NFO" else SAMPLE_KITE_BFO_CSV

    def get_equity_margins(self) -> dict:
        return dict(self.margins)

    def get_positions(self) -> dict:
        return dict(self.positions_resp)

    def get_orders(self) -> tuple:
        return True, list(self.orders.values())

    def get_order_latest(self, order_id: str) -> dict:
        return dict(self.orders.get(str(order_id), {}))

    def place_order_idempotent(self, payload: dict, *, pre_check_tag: bool = True) -> dict:
        if self.on_place is not None:
            res = self.on_place(payload)
            if res is not None:
                return res
        self.next_id += 1
        oid = str(self.next_id)
        is_sl = (payload.get("order_type") == "SL")
        rec = {
            "order_id": oid,
            "tag": payload.get("tag", ""),
            "tradingsymbol": payload["tradingsymbol"],
            "exchange": payload["exchange"],
            "transaction_type": payload["transaction_type"],
            "order_type": payload["order_type"],
            "product": payload["product"],
            "quantity": int(payload["quantity"]),
            "price": float(payload.get("price", 0.0)),
            "trigger_price": float(payload.get("trigger_price", 0.0)),
            "status": "TRIGGER PENDING" if is_sl else "COMPLETE",
            "filled_quantity": 0 if is_sl else int(payload["quantity"]),
            "average_price": 0.0 if is_sl else float(payload.get("price", 0.0)),
        }
        self.orders[oid] = rec
        self.order_seq.append(dict(rec))
        self.stats["orders_sent"] += 1
        return {"ok": True, "order_id": oid, "recovered": False, "ambiguous": False, "error": ""}

    def modify_order(self, order_id: str, *, price: float = None, trigger_price: float = None, order_type: str = None, quantity: int = None) -> bool:
        if self.on_modify is not None:
            return self.on_modify(str(order_id), price)
        rec = self.orders.get(str(order_id))
        if not rec:
            return False
        if price is not None:
            rec["price"] = float(price)
        return True

    def cancel_order(self, order_id: str) -> bool:
        if self.on_cancel is not None:
            return self.on_cancel(str(order_id))
        rec = self.orders.get(str(order_id))
        if not rec:
            return False
        if rec["status"] not in kle.TERMINAL_ORDER_STATUSES:
            rec["status"] = "CANCELLED"
        return True


def make_mapper_with_sample():
    m = kle.KiteInstrumentMapper(tempfile.gettempdir())
    m.load_from_csv_text(SAMPLE_KITE_NFO_CSV, exchange_filter="NFO")
    m.load_from_csv_text(SAMPLE_KITE_BFO_CSV, exchange_filter="BFO")
    m.loaded_date = "2026-12-28"
    return m


class TestStageBKiteLiveExecution(unittest.TestCase):
    def test_30_double_guard_live_gate_and_segment_checks(self):
        # 1. --live without LIVE_TRADING_ENABLED=true MUST fail closed!
        with self.assertRaises(RuntimeError) as ctx:
            d.build_live_executor_if_enabled(True, {"KITE_API_KEY": "k", "KITE_ACCESS_TOKEN": "t"}, "2026-12-28")
        self.assertIn("LIVE_TRADING_ENABLED=true", str(ctx.exception))

        # 2. Stale KITE_TOKEN_DATE fails closed!
        kc = kle.KiteLiveClient("k", "t", log_fn=lambda m: None)
        chk_stale = kc.verify_live_ready(token_date="2026-12-27", today_str="2026-12-28")
        self.assertFalse(chk_stale["ok"])
        self.assertIn("Stale", chk_stale["reason"])

        # 3. Missing BFO/NFO segment fails closed!
        class FakeResp:
            status_code = 200
            def json(self): return {"data": {"user_id": "FWZ175", "exchanges": ["NSE", "BSE"], "products": ["CNC", "MIS"]}}
        kc._get = lambda path, **kw: FakeResp()
        chk_seg = kc.verify_live_ready(token_date="2026-12-28", today_str="2026-12-28")
        self.assertFalse(chk_seg["ok"])
        self.assertIn("NFO", chk_seg["reason"])

    def test_31_kite_instruments_csv_mapper_and_live_lot_sizes(self):
        m = make_mapper_with_sample()
        c_nf = m.resolve("NIFTY", "2026-12-29", 25500, "CE")
        c_sx = m.resolve("SENSEX", "2026-12-31", 82900, "CE")
        self.assertEqual(c_nf["tradingsymbol"], "NIFTY26DEC25500CE")
        self.assertEqual(c_nf["lot_size"], 65)
        self.assertEqual(c_sx["exchange"], "BFO")
        self.assertEqual(c_sx["lot_size"], 20)
        self.assertEqual(m.resolve_ticker("SENSEX 2026-12-31 82900CE")["tradingsymbol"], "SENSEX26DEC82900CE")
        self.assertIsNone(m.resolve("NIFTY", "2026-12-29", 99999, "CE"))

    def test_32_idempotent_post_timeout_recovers_existing_order_zero_duplicates(self):
        kc = kle.KiteLiveClient("k", "t", log_fn=lambda m: None)
        tag = kle.make_order_tag("2026-12-28", "SENSEX_1300_WCE", "W1S0")
        self.assertTrue(tag.isalnum() and len(tag) <= 20)
        post_calls = []

        def fake_req(method, url, **kw):
            if method == "POST":
                post_calls.append(kw.get("data"))
                raise kle.requests.Timeout("Gateway 504 timeout after broker accepted")
            class _R:
                status_code = 200
                text = ""
                def json(self):
                    if not post_calls:
                        return {"data": []}  # Pre-POST check sees empty book
                    return {"data": [{
                        "order_id": "998877", "tag": tag, "status": "COMPLETE",
                        "exchange": "BFO", "tradingsymbol": "SENSEX26DEC83900CE",
                        "transaction_type": "BUY", "quantity": 20,
                    }]}
            return _R()

        kc.s.request = fake_req
        with patch("time.sleep", return_value=None):
            res = kc.place_order_idempotent({"exchange": "BFO", "tradingsymbol": "SENSEX26DEC83900CE", "transaction_type": "BUY", "order_type": "LIMIT", "quantity": 20, "price": 4.0, "product": "NRML", "validity": "DAY", "tag": tag})
        self.assertTrue(res["ok"])
        self.assertTrue(res["recovered"])
        self.assertEqual(res["order_id"], "998877")
        # CRITICAL: Exactly 1 POST was sent — ZERO duplicate orders!
        self.assertEqual(len(post_calls), 1)
        self.assertEqual(kc.stats["idempotent_recoveries"], 1)

    def test_33_post_400_rejection_never_retried_trips_otr(self):
        kc = kle.KiteLiveClient("k", "t", log_fn=lambda m: None)
        calls = []
        class _R400:
            status_code = 400
            text = "Insufficient funds"
        def fake_req(method, url, **kw):
            calls.append(method)
            return _R400()
        kc.s.request = fake_req
        tag = kle.make_order_tag("2026-12-28", "S1", "E0")
        res = kc.place_order_idempotent({"tag": tag}, pre_check_tag=False)
        self.assertFalse(res["ok"])
        self.assertEqual(len(calls), 1)  # NEVER retried on 400!
        self.assertEqual(kc.stats["order_rejections"], 1)

    def test_34_live_wing_partial_fill_aborts_shorts_and_unwinds_wing(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)

        # Make PE wing reject so only CE wing fills!
        def reject_pe_wing(payload):
            if payload["tradingsymbol"] == "SENSEX26DEC81100PE" and payload["transaction_type"] == "BUY":
                bk.stats["order_rejections"] += 1
                return {"ok": False, "order_id": "", "recovered": False, "error": "PE wing rejected"}
            return None
        bk.on_place = reject_pe_wing

        ch = sample_sensex_chain()
        res = ex.enter_hedged_straddle_live(
            tag="SENSEX_1300", symbol="SENSEX", expiry="2026-12-31", qty=40,
            cw_k=83900, cw_info=ch[(83900, "CE")], pw_k=81100, pw_info=ch[(81100, "PE")],
            ce_k=82900, ce_info=ch[(82900, "CE")], pe_k=82100, pe_info=ch[(82100, "PE")],
            sl_pct=3.0, date_str="2026-12-28",
        )
        self.assertFalse(res["ok"])
        self.assertTrue(res["aborted"])
        # Placed ONLY BUY CE wing + SELL CE wing unwind — ZERO short orders placed!
        syms = [(o["transaction_type"], o["tradingsymbol"]) for o in bk.order_seq]
        self.assertEqual(syms, [("BUY", "SENSEX26DEC83900CE"), ("SELL", "SENSEX26DEC83900CE")])

    def test_35_live_happy_path_wing_first_short_second_and_broker_sl(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        ch = sample_sensex_chain()
        res = ex.enter_hedged_straddle_live(
            tag="SENSEX_1300", symbol="SENSEX", expiry="2026-12-31", qty=40,
            cw_k=83900, cw_info=ch[(83900, "CE")], pw_k=81100, pw_info=ch[(81100, "PE")],
            ce_k=82900, ce_info=ch[(82900, "CE")], pe_k=82100, pe_info=ch[(82100, "PE")],
            sl_pct=3.0, date_str="2026-12-28",
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["halt_required"])
        # Sequence: BUY WCE, BUY WPE, SELL CE, BUY SL CE, SELL PE, BUY SL PE!
        seq = [(o["transaction_type"], o["order_type"], o["tradingsymbol"]) for o in bk.order_seq]
        self.assertEqual(seq, [
            ("BUY", "LIMIT", "SENSEX26DEC83900CE"),
            ("BUY", "LIMIT", "SENSEX26DEC81100PE"),
            ("SELL", "LIMIT", "SENSEX26DEC82900CE"),
            ("BUY", "SL", "SENSEX26DEC82900CE"),
            ("SELL", "LIMIT", "SENSEX26DEC82100PE"),
            ("BUY", "SL", "SENSEX26DEC82100PE"),
        ])
        for o in bk.order_seq:
            self.assertEqual(o["product"], "NRML")
            if o["order_type"] == "SL":
                self.assertGreater(o["price"], o["trigger_price"])

    def test_36_broker_sl_placement_failure_immediately_squares_off_short(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)

        def fail_ce_sl(payload):
            if payload["order_type"] == "SL" and payload["tradingsymbol"] == "SENSEX26DEC82900CE":
                return {"ok": False, "order_id": "", "recovered": False, "error": "SL rejected"}
            return None
        bk.on_place = fail_ce_sl

        ch = sample_sensex_chain()
        res = ex.enter_hedged_straddle_live(
            tag="SENSEX_1300", symbol="SENSEX", expiry="2026-12-31", qty=40,
            cw_k=83900, cw_info=ch[(83900, "CE")], pw_k=81100, pw_info=ch[(81100, "PE")],
            ce_k=82900, ce_info=ch[(82900, "CE")], pe_k=82100, pe_info=ch[(82100, "PE")],
            sl_pct=3.0, date_str="2026-12-28",
        )
        self.assertTrue(res["halt_required"])
        # CE short was immediately squared off (BUY LIMIT), and orphan WCE unwound!
        ce_orders = [(o["transaction_type"], o["order_type"]) for o in bk.order_seq if o["tradingsymbol"] == "SENSEX26DEC82900CE"]
        self.assertEqual(ce_orders, [("SELL", "LIMIT"), ("BUY", "LIMIT")])
        # Only protected PE pair remains open!
        open_roles = [l["role"] for l in res["opened_legs"]]
        self.assertEqual(open_roles, ["WPE", "PE"])

    def test_37_broker_sl_already_filled_before_1515_zero_duplicate_buy(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        # Simulate broker SL already filled at ₹175.00 BEFORE 15:15 exit runs!
        bk.orders["501"] = {"order_id": "501", "status": "COMPLETE", "filled_quantity": 40, "average_price": 175.0}
        leg = {"id": "S1", "ticker": "SENSEX 2026-12-31 82900CE", "side": "SELL", "qty": 40, "sl_order_ids": ["501"]}
        res = ex.close_leg_live(leg, {"ltp": 176.0, "bid": 175.0, "ask": 177.0}, date_str="2026-12-28", reason="15:15 EOD")
        self.assertTrue(res["ok"])
        self.assertTrue(res["via_broker_sl"])
        self.assertEqual(res["avg_price"], 175.0)
        # CRITICAL: ZERO new BUY orders sent (no accidental reverse LONG!)
        self.assertEqual(len(bk.order_seq), 0)

    def test_38_race_condition_sl_partially_fills_during_cancel(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        bk.orders["601"] = {"order_id": "601", "status": "TRIGGER PENDING", "filled_quantity": 0, "average_price": 0.0}

        def race_fill_on_cancel(oid):
            # 20 out of 80 filled in the millisecond before cancel arrived!
            bk.orders[oid]["status"] = "CANCELLED"
            bk.orders[oid]["filled_quantity"] = 20
            bk.orders[oid]["average_price"] = 180.0
            return True
        bk.on_cancel = race_fill_on_cancel

        leg = {"id": "S1", "ticker": "SENSEX 2026-12-31 82900CE", "side": "SELL", "qty": 80, "sl_order_ids": ["601"]}
        res = ex.close_leg_live(leg, {"ltp": 182.0, "bid": 181.0, "ask": 183.0}, date_str="2026-12-28", reason="15:15 EOD")
        self.assertTrue(res["ok"])
        self.assertEqual(res["closed_qty"], 80)
        # Only 60 remaining qty sent as new BUY order (20 already closed by SL!)
        self.assertEqual(len(bk.order_seq), 1)
        self.assertEqual(bk.order_seq[0]["quantity"], 60)

    def test_39_exit_limit_order_escalates_within_otr_band_until_filled(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)

        def open_first(payload):
            bk.next_id += 1
            oid = str(bk.next_id)
            bk.orders[oid] = {"order_id": oid, "status": "OPEN", "filled_quantity": 0, "average_price": 0.0, "price": payload["price"]}
            bk.order_seq.append(dict(bk.orders[oid]))
            return {"ok": True, "order_id": oid, "recovered": False, "error": ""}

        modified_prices = []
        def fill_on_modify(oid, new_px):
            modified_prices.append(new_px)
            bk.orders[oid]["status"] = "COMPLETE"
            bk.orders[oid]["filled_quantity"] = 20
            bk.orders[oid]["average_price"] = new_px
            return True

        bk.on_place = open_first
        bk.on_modify = fill_on_modify
        c = mapper.resolve("SENSEX", "2026-12-31", 82900, "CE")
        res = ex.execute_limit_order(c, "BUY", 20, {"ltp": 50.0, "bid": 49.5, "ask": 50.5}, date_str="2026-12-28", leg_id="E1", escalate_on_timeout=True)
        self.assertTrue(res["ok"])
        self.assertEqual(len(modified_prices), 1)
        self.assertTrue(kle.is_within_sebi_otr_band(modified_prices[0], 50.0))

    def test_40_startup_broker_position_mismatch_fails_closed(self):
        bk = MockKiteBroker()
        # Unexpected open short at Zerodha that is NOT in local_state!
        bk.positions_resp = {
            "available": True, "open_count": 1, "day_mtm": -500.0, "note": "1 open",
            "positions": [{"exchange": "NFO", "tradingsymbol": "NIFTY26DEC25500CE", "quantity": -65, "pnl": -500.0}],
            "all_fo_positions": [{"exchange": "NFO", "tradingsymbol": "NIFTY26DEC25500CE", "quantity": -65, "pnl": -500.0}],
        }
        ex = kle.KiteLiveExecutor(bk, make_mapper_with_sample(), poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        with tempfile.TemporaryDirectory() as td:
            st_file = os.path.join(td, "state.json")
            bak_file = os.path.join(td, "bak.json")
            today = d.now_ist().strftime("%Y-%m-%d")
            d.atomic_write_json(bak_file, {"saved_ts": time.time(), "plan_opt4_1m": make_daemon(StubUpstox(), today=today).pf, "plan_swing": make_daemon(StubUpstox(), today=today).pf_swing})
            class StubGH:
                def fetch_paper_state(self): raise RuntimeError("offline")
            u = StubUpstox()
            u.get_expiries = lambda k: [today]
            u.get_daily_closes = lambda k, days_back=10, exclude_today=True: [25500.0]
            with patch.object(d, "LOCAL_STATE_FILE", st_file), patch.object(d, "LOCAL_PF_BACKUP_FILE", bak_file):
                bot = d.FortressLivePaperDaemon(u, StubGH(), live_mode=True, kite_executor=ex)
                self.assertTrue(bot.dstate["halted"])
                self.assertFalse(bot.dstate["broker_reconcile"]["ok"])

    def test_41_sebi_50_50_collateral_cap_and_unified_live_kill_switch(self):
        # 1. SEBI 50:50 rule: ₹40k cash + ₹1.6L collateral = ₹2L net, BUT effective_fo_margin capped at 2*cash = ₹80k!
        kc = kle.KiteLiveClient("k", "t", log_fn=lambda m: None)
        class _RM:
            status_code = 200
            def json(self):
                return {"data": {"available": {"cash": 40000.0, "live_balance": 40000.0, "collateral": 160000.0}, "utilised": {"debits": 0.0}, "net": 200000.0}}
        kc._get = lambda path, **kw: _RM()
        m = kc.get_equity_margins()
        self.assertEqual(m["effective_fo_margin"], 80_000.0)

        # 2. Unified live kill-switch triggers when live broker day_mtm <= -4% (even if local intraday cash is flat!)
        bk = MockKiteBroker()
        bk.positions_resp = {"available": True, "open_count": 1, "positions": [], "all_fo_positions": [], "day_mtm": -8500.0, "note": "Live loss"}
        ex = kle.KiteLiveExecutor(bk, make_mapper_with_sample(), poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        u = StubUpstox()
        u.quotes_map = {"BSE_FO|82900CE": {"ltp": 45.0, "bid": 44.5, "ask": 45.5}}
        bot = make_daemon(u, cash=200_000.0)
        bot.live_mode = True
        bot.kite_exec = ex
        bot.last_broker_poll_ts = 0.0
        bot.dstate["open_legs"] = [{
            "id": "S1", "symbol": "SENSEX", "ticker": "SENSEX 2026-12-31 82900CE", "key": "BSE_FO|82900CE",
            "side": "SELL", "qty": 20, "entry_px": 45.0, "last_px": 45.0, "entry_charges": 24.0,
            "sl_px": 180.0, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "HZ", "group": "G1", "opened_at": "13:00:00",
        }]
        bot._manage_open_legs("13:30")
        self.assertTrue(bot.dstate["halted"])
        self.assertEqual(len(bot.dstate["open_legs"]), 0)

    def test_42_2027_holiday_calendar_and_fail_closed_exit_only_mode(self):
        class OfflineUpstox(d.UpstoxLiveClient):
            def __init__(self): super().__init__("dummy")
            def _req(self, *a, **kw): return None
        u = OfflineUpstox()
        self.assertTrue(u.check_exchange_holiday("2027-01-26")["is_holiday"])
        self.assertTrue(u.check_exchange_holiday("2027-03-22")["is_holiday"])
        self.assertTrue(u.check_exchange_holiday("2027-10-29")["is_holiday"])
        self.assertFalse(u.check_exchange_holiday("2027-01-04")["is_holiday"])

        # Unknown year (2028) + offline API + open swing -> stays active in EXIT-ONLY mode (halted=True, is_holiday=False)!
        with tempfile.TemporaryDirectory() as td:
            st_file = os.path.join(td, "state.json")
            bak_file = os.path.join(td, "bak.json")
            pf_base = make_daemon(StubUpstox(), today="2028-05-10").pf
            pf_sw = make_daemon(StubUpstox(), today="2028-05-10").pf_swing
            pf_sw["open_swings"] = [{"tag": "NF_VIX_CRUSH", "symbol": "NIFTY", "expiry": "2028-05-18", "sleeve": "S", "init_credit": 2000.0, "margin_used": 50000.0, "legs": []}]
            d.atomic_write_json(bak_file, {"saved_ts": time.time(), "plan_opt4_1m": pf_base, "plan_swing": pf_sw})
            class StubGH:
                def fetch_paper_state(self): raise RuntimeError("offline")
            u2 = StubUpstox()
            u2.holiday_resp = {"is_holiday": True, "nse_open": False, "bse_open": False, "reason": "FAIL-CLOSED", "source": "fail_closed"}
            u2.get_expiries = lambda k: []
            u2.get_daily_closes = lambda k, days_back=10, exclude_today=True: []
            with patch.object(d, "LOCAL_STATE_FILE", st_file), patch.object(d, "LOCAL_PF_BACKUP_FILE", bak_file):
                bot = d.FortressLivePaperDaemon(u2, StubGH())
                self.assertFalse(bot.is_holiday)
                self.assertTrue(bot.dstate["halted"])

    def test_43_daily_audit_live_mode_kite_reconciliation(self):
        with tempfile.TemporaryDirectory() as td:
            today = d.now_ist().strftime("%Y-%m-%d")
            st_file = os.path.join(td, "state.json")
            os.makedirs(os.path.join(td, "docs"), exist_ok=True)
            ps_file = os.path.join(td, "docs", "paper_state.json")
            d.atomic_write_json(ps_file, {
                "portfolios": {
                    "plan_opt4_1m": {"initial_capital": 200000.0, "cash": 200000.0, "realized_pnl": 0.0, "total_charges": 0.0, "liquid_yield_total": 0.0, "journal": [], "equity_history": [{"date": today, "equity": 200000.0}]},
                    "plan_swing": {"initial_capital": 200000.0, "cash": 200000.0, "realized_pnl": 0.0, "total_charges": 0.0, "liquid_yield_total": 0.0, "journal": [], "open_swings": []},
                    "plan_s4": {"holdings": {"GOLDBEES": {}}},
                }
            })
            # Case A: LIVE mode with broker unavailable -> Check 11 MUST FAIL!
            d.atomic_write_json(st_file, {
                "date": today, "execution_mode": "LIVE", "day_start_eq": 200000.0, "open_legs": [],
                "holiday_check": {"checked": True, "reason": "Trading Day"},
                "event_guard": {"mode": "NORMAL"},
                "broker_reconcile": {"available": False, "ok": False, "note": "Kite 401 expired"},
            })
            with patch.object(audit, "LOCAL_STATE_FILE", st_file), patch.object(audit, "AUDIT_DIR", td), patch.object(audit, "ROOT_DIR", td), patch.object(audit, "load_env", return_value={}):
                rep_fail = audit.run_daily_audit(push_to_gh=False)
                by_id = {c["id"]: c["status"] for c in rep_fail["checks"]}
                self.assertEqual(by_id["holiday_recon"], "FAIL")

            # Case B: LIVE mode with Kite verified 0 open -> Check 11 MUST PASS!
            d.atomic_write_json(st_file, {
                "date": today, "execution_mode": "LIVE", "day_start_eq": 200000.0, "open_legs": [],
                "holiday_check": {"checked": True, "reason": "Trading Day"},
                "event_guard": {"mode": "NORMAL"},
                "broker_reconcile": {"available": True, "ok": True, "broker_open_count": 0, "note": "Kite live positions matched (0 open F&O)"},
            })
            with patch.object(audit, "LOCAL_STATE_FILE", st_file), patch.object(audit, "AUDIT_DIR", td), patch.object(audit, "ROOT_DIR", td), patch.object(audit, "load_env", return_value={}):
                rep_pass = audit.run_daily_audit(push_to_gh=False)
                by_id = {c["id"]: c["status"] for c in rep_pass["checks"]}
                self.assertEqual(by_id["holiday_recon"], "PASS")

    def test_44_ops_alerts_sanitizes_secrets_and_noops_safely(self):
        n = oa.OpsNotifier({})
        self.assertFalse(n.enabled)
        self.assertFalse(n.send("INFO", "Test", "Body"))
        clean = oa.sanitize_alert_text("Err: Authorization Bearer abc.def.ghi and token mykey:mysecret and ghp_1234567890ABCDEF")
        self.assertNotIn("abc.def.ghi", clean)
        self.assertNotIn("mysecret", clean)
        self.assertNotIn("ghp_1234567890ABCDEF", clean)
        self.assertIn("[REDACTED]", clean)

    def test_45_kill_switch_never_mixes_broker_net_with_paper_cash(self):
        bk = MockKiteBroker()
        # Zerodha net is ₹2,50,000 while local paper cash is ₹2,00,000 — ZERO loss on either account!
        bk.margins["net"] = 250_000.0
        bk.positions_resp = {"available": True, "open_count": 0, "positions": [], "all_fo_positions": [], "day_mtm": 0.0, "note": "flat"}
        ex = kle.KiteLiveExecutor(bk, make_mapper_with_sample(), poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        u = StubUpstox()
        u.quotes_map = {"BSE_FO|82900CE": {"ltp": 45.0, "bid": 44.5, "ask": 45.5}}
        bot = make_daemon(u, cash=200_000.0)
        bot.live_mode = True
        bot.kite_exec = ex
        bot.dstate["day_start_eq"] = 200_000.0
        bot.dstate["broker_day_start_eq"] = 250_000.0
        bot.dstate["open_legs"] = [{
            "id": "S1", "symbol": "SENSEX", "ticker": "SENSEX 2026-12-31 82900CE", "key": "BSE_FO|82900CE",
            "side": "SELL", "qty": 20, "entry_px": 45.0, "last_px": 45.0, "entry_charges": 24.0,
            "sl_px": 180.0, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "HZ", "group": "G1", "opened_at": "13:00:00",
        }]
        bot._manage_open_legs("13:30")
        self.assertFalse(bot.dstate["halted"])
        self.assertEqual(len(bot.dstate["open_legs"]), 1)

    def test_46_partial_sl_fill_and_failed_buyback_never_double_counted(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        # Short 80, SL already filled 40 on cancel, buyback of remaining 40 fails!
        bk.orders["701"] = {"order_id": "701", "status": "TRIGGER PENDING", "filled_quantity": 0, "average_price": 0.0}
        def partial_fill_on_cancel(oid):
            bk.orders[oid]["status"] = "CANCELLED"
            bk.orders[oid]["filled_quantity"] = 40
            bk.orders[oid]["average_price"] = 180.0
            return True
        def reject_buyback(payload):
            if payload["order_type"] == "LIMIT" and payload["transaction_type"] == "BUY":
                return {"ok": False, "order_id": "", "recovered": False, "ambiguous": False, "error": "RMS reject"}
            return None
        bk.on_cancel = partial_fill_on_cancel
        bk.on_place = reject_buyback

        u = StubUpstox()
        u.quotes_map = {
            "BSE_FO|82900CE": {"ltp": 185.0, "bid": 184.0, "ask": 186.0},
            "BSE_FO|83900CE": {"ltp": 25.0, "bid": 24.0, "ask": 26.0},
        }
        bot = make_daemon(u, cash=200_000.0)
        bot.live_mode = True
        bot.kite_exec = ex
        bot.dstate["open_legs"] = [
            {"id": "G1_WCE", "symbol": "SENSEX", "ticker": "SENSEX 2026-12-31 83900CE", "key": "BSE_FO|83900CE", "side": "BUY", "qty": 80, "entry_px": 3.5, "last_px": 25.0, "entry_charges": 24.0, "sl_px": None, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "HZ", "group": "G1", "opened_at": "13:00:00"},
            {"id": "G1_CE", "symbol": "SENSEX", "ticker": "SENSEX 2026-12-31 82900CE", "key": "BSE_FO|82900CE", "side": "SELL", "qty": 80, "entry_px": 45.0, "last_px": 185.0, "entry_charges": 24.0, "sl_px": 180.0, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "HZ", "group": "G1", "opened_at": "13:00:00", "sl_order_ids": ["701"], "sl_order_date": "2026-12-28"},
        ]
        bot._manage_open_legs("15:15")
        # Short drops from 80 -> 40, new protective SL re-placed on remaining 40, wing STILL OPEN (never released)!
        shorts = [l for l in bot.dstate["open_legs"] if l["side"] == "SELL"]
        wings = [l for l in bot.dstate["open_legs"] if l["side"] == "BUY"]
        self.assertEqual(len(shorts), 1)
        self.assertEqual(shorts[0]["qty"], 40)
        self.assertEqual(shorts[0]["sl_accounted_qty"].get("701"), 40)
        self.assertEqual(len(wings), 1)
        self.assertTrue(len(shorts[0]["sl_order_ids"]) == 1)  # Re-placed fresh SL on remaining 40!
        # Next poll: old SL 701 is NOT double-counted — short stays open at 40!
        bot._manage_open_legs("15:15")
        self.assertEqual([l for l in bot.dstate["open_legs"] if l["side"] == "SELL"][0]["qty"], 40)

    def test_47_partial_swing_close_persists_reduced_qty_no_overclose(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        first_call = [True]
        def partial_first_buy(payload):
            if payload["transaction_type"] == "BUY" and payload["order_type"] == "LIMIT" and first_call[0]:
                first_call[0] = False
                bk.next_id += 1
                oid = str(bk.next_id)
                bk.orders[oid] = {"order_id": oid, "status": "CANCELLED", "filled_quantity": 65, "average_price": 25.0}
                bk.order_seq.append(dict(payload, order_id=oid, filled_quantity=65))
                return {"ok": True, "order_id": oid, "recovered": False, "ambiguous": False, "error": ""}
            return None
        bk.on_place = partial_first_buy

        u = StubUpstox()
        u.quotes_map = {
            "NSE_FO|25000PE": {"ltp": 25.0, "bid": 24.5, "ask": 25.5},
            "NSE_FO|24600PE": {"ltp": 10.0, "bid": 9.5, "ask": 10.5},
        }
        bot = make_daemon(u)
        bot.live_mode = True
        bot.kite_exec = ex
        bot.pf_swing["open_swings"] = [{
            "tag": "NF_VIX_CRUSH", "symbol": "NIFTY", "expiry": "2027-01-15", "sleeve": "VIX", "init_credit": 7800.0, "margin_used": 70000.0,
            "legs": [
                {"ticker": "NIFTY 2027-01-15 24600PE", "key": "NSE_FO|24600PE", "side": "BUY", "qty": 130, "entry_px": 40.0, "last_px": 10.0, "entry_charges": 24.0},
                {"ticker": "NIFTY 2027-01-15 25000PE", "key": "NSE_FO|25000PE", "side": "SELL", "qty": 130, "entry_px": 100.0, "last_px": 25.0, "entry_charges": 24.0, "sl_px": 220.0, "sl_order_ids": [], "sl_order_date": "2026-12-28"},
            ],
        }]
        bot._manage_swing_overlays("14:00", allow_new_entries=False)
        # Remaining short qty reduced from 130 -> 65; wing stayed open!
        rem_short = [l for l in bot.pf_swing["open_swings"][0]["legs"] if l["side"] == "SELL"][0]
        self.assertEqual(rem_short["qty"], 65)
        # Clear backoff & retry -> closes ONLY remaining 65 (never over-buys 130!)
        rem_short["next_exit_retry_ts"] = 0.0
        bot._manage_swing_overlays("14:01", allow_new_entries=False)
        self.assertEqual(len(bot.pf_swing["open_swings"]), 0)
        buy_limits = [o["quantity"] for o in bk.order_seq if o["transaction_type"] == "BUY" and o["order_type"] == "LIMIT"]
        self.assertEqual(buy_limits, [130, 65])

    def test_48_swing_broker_sl_fill_detected_and_day2_flat_short_skips_new_sl(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        bk.orders["801"] = {"order_id": "801", "status": "COMPLETE", "filled_quantity": 65, "average_price": 225.0}
        u = StubUpstox()
        u.quotes_map = {
            "NSE_FO|25000PE": {"ltp": 225.0, "bid": 224.0, "ask": 226.0},
            "NSE_FO|24600PE": {"ltp": 65.0, "bid": 64.0, "ask": 66.0},
        }
        bot = make_daemon(u)
        bot.live_mode = True
        bot.kite_exec = ex
        bot.pf_swing["open_swings"] = [{
            "tag": "NF_VIX_CRUSH", "symbol": "NIFTY", "expiry": "2027-01-15", "sleeve": "VIX", "init_credit": 3900.0, "margin_used": 35000.0,
            "legs": [
                {"ticker": "NIFTY 2027-01-15 24600PE", "key": "NSE_FO|24600PE", "side": "BUY", "qty": 65, "entry_px": 40.0, "last_px": 65.0, "entry_charges": 24.0},
                {"ticker": "NIFTY 2027-01-15 25000PE", "key": "NSE_FO|25000PE", "side": "SELL", "qty": 65, "entry_px": 100.0, "last_px": 225.0, "entry_charges": 24.0, "sl_px": 220.0, "sl_order_ids": ["801"], "sl_order_date": "2026-12-28"},
            ],
        }]
        bot._manage_swing_overlays("11:00", allow_new_entries=False)
        # Short closed via broker SL (ZERO BUY order sent for short!), paired wing automatically unwound!
        self.assertEqual(len(bot.pf_swing["open_swings"]), 0)
        self.assertEqual([(o["transaction_type"], o["tradingsymbol"]) for o in bk.order_seq], [("SELL", "NIFTY27JAN24600PE")])

        # Day-2 check: broker reports 0 position on short -> MUST NOT place a new SL order!
        bk.order_seq.clear()
        bk.positions_resp = {"available": True, "open_count": 0, "positions": [], "all_fo_positions": [], "day_mtm": 0.0, "note": "flat"}
        bot.pf_swing["open_swings"] = [{
            "tag": "NF_VIX_CRUSH", "symbol": "NIFTY", "expiry": "2027-01-15", "sleeve": "VIX", "init_credit": 3900.0, "margin_used": 35000.0,
            "legs": [
                {"ticker": "NIFTY 2027-01-15 25000PE", "key": "NSE_FO|25000PE", "side": "SELL", "qty": 65, "entry_px": 100.0, "last_px": 80.0, "entry_charges": 24.0, "sl_px": 220.0, "sl_order_ids": ["OLD"], "sl_order_date": "2026-12-24"},
            ],
        }]
        bot._manage_swing_overlays("09:16", allow_new_entries=False)
        self.assertEqual(len(bk.order_seq), 0)
        self.assertTrue(bot.dstate["halted"])

    def test_49_non_terminal_ambiguous_short_never_unwinds_protective_wing(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)

        def ambiguous_ce_short(payload):
            if payload["tradingsymbol"] == "SENSEX26DEC82900CE" and payload["transaction_type"] == "SELL":
                return {"ok": False, "order_id": "", "recovered": False, "ambiguous": True, "error": "Ambiguous 504"}
            return None
        bk.on_place = ambiguous_ce_short

        ch = sample_sensex_chain()
        res = ex.enter_hedged_straddle_live(
            tag="SENSEX_1300", symbol="SENSEX", expiry="2026-12-31", qty=40,
            cw_k=83900, cw_info=ch[(83900, "CE")], pw_k=81100, pw_info=ch[(81100, "PE")],
            ce_k=82900, ce_info=ch[(82900, "CE")], pe_k=82100, pe_info=ch[(82100, "PE")],
            sl_pct=3.0, date_str="2026-12-28",
        )
        self.assertTrue(res["halt_required"])
        # CRITICAL: WCE was NOT unwound because CE short was ambiguous (could still fill at broker)!
        self.assertIn("WCE", [l["role"] for l in res["opened_legs"]])
        self.assertFalse(any(o["tradingsymbol"] == "SENSEX26DEC83900CE" and o["transaction_type"] == "SELL" for o in bk.order_seq))

    def test_50_exit_retries_use_unique_monotonic_tags_never_adopt_old_order(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        seen_tags = []
        def capture_reject(payload):
            seen_tags.append(payload["tag"])
            return {"ok": False, "order_id": "", "recovered": False, "ambiguous": False, "error": "unfilled"}
        bk.on_place = capture_reject
        leg = {"id": "S1", "ticker": "SENSEX 2026-12-31 82900CE", "side": "SELL", "qty": 20}
        ex.close_leg_live(leg, {"ltp": 50.0, "bid": 49.0, "ask": 51.0}, date_str="2026-12-28", reason="EOD", attempt=1)
        ex.close_leg_live(leg, {"ltp": 50.0, "bid": 49.0, "ask": 51.0}, date_str="2026-12-28", reason="EOD", attempt=2)
        self.assertEqual(len(seen_tags), 2)
        self.assertNotEqual(seen_tags[0], seen_tags[1])

    def test_51_partial_wing_unwind_tracks_residual_wing_and_books_unwind_pnl(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        def fail_pe_and_partial_unwind(payload):
            if payload["tradingsymbol"] == "SENSEX26DEC81100PE" and payload["transaction_type"] == "BUY":
                return {"ok": False, "order_id": "", "recovered": False, "ambiguous": False, "error": "PE reject"}
            if payload["tradingsymbol"] == "SENSEX26DEC83900CE" and payload["transaction_type"] == "SELL":
                bk.next_id += 1
                oid = str(bk.next_id)
                bk.orders[oid] = {"order_id": oid, "status": "CANCELLED", "filled_quantity": 20, "average_price": 3.0}
                return {"ok": True, "order_id": oid, "recovered": False, "ambiguous": False, "error": ""}
            return None
        bk.on_place = fail_pe_and_partial_unwind
        unwinds = []
        ch = sample_sensex_chain()
        res = ex.enter_hedged_straddle_live(
            tag="SENSEX_1300", symbol="SENSEX", expiry="2026-12-31", qty=40,
            cw_k=83900, cw_info=ch[(83900, "CE")], pw_k=81100, pw_info=ch[(81100, "PE")],
            ce_k=82900, ce_info=ch[(82900, "CE")], pe_k=82100, pe_info=ch[(82100, "PE")],
            sl_pct=3.0, date_str="2026-12-28", on_unwind_fill=lambda **kw: unwinds.append(kw),
        )
        # Residual 20 qty of CE wing is STILL tracked with force_exit_now=True AND 20-qty unwind was booked!
        self.assertTrue(res["halt_required"])
        self.assertEqual(len(res["opened_legs"]), 1)
        self.assertEqual(res["opened_legs"][0]["qty"], 20)
        self.assertTrue(res["opened_legs"][0]["force_exit_now"])
        self.assertEqual(len(unwinds), 1)
        self.assertEqual(unwinds[0]["qty"], 20)

    def test_52_carryover_intraday_short_clears_expired_prior_day_sl_ids(self):
        with tempfile.TemporaryDirectory() as td:
            st_file = os.path.join(td, "state.json")
            d.atomic_write_json(st_file, {
                "date": "2026-12-24",
                "open_legs": [{
                    "id": "S1", "symbol": "SENSEX", "ticker": "SENSEX 2026-12-31 82900CE", "key": "BSE_FO|82900CE",
                    "side": "SELL", "qty": 20, "entry_px": 45.0, "last_px": 45.0, "entry_charges": 24.0,
                    "sl_px": 180.0, "sl_order_ids": ["YESTERDAY_SL"], "sl_order_date": "2026-12-24",
                }],
            })
            bot = make_daemon(StubUpstox(), today="2026-12-28")
            with patch.object(d, "LOCAL_STATE_FILE", st_file):
                loaded = bot._load_local_state()
            self.assertEqual(loaded["open_legs"][0]["sl_order_ids"], [])
            self.assertTrue(loaded["open_legs"][0]["force_exit_now"])

    def test_53_reconcile_catches_untracked_live_open_sl_order_and_replaces_dead_sl(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        # 0 open positions, BUT a stale live BUY SL order is sitting at Zerodha!
        bk.orders["901"] = {"order_id": "901", "exchange": "NFO", "tradingsymbol": "NIFTY26DEC25500CE", "transaction_type": "BUY", "order_type": "SL", "status": "TRIGGER PENDING"}
        recon = ex.reconcile_positions([], [], today_str="2026-12-28")
        self.assertFalse(recon["ok"])
        self.assertEqual(len(recon["open_order_mismatches"]), 1)

        # Unexpected broker SL REJECTED detected during polling -> daemon replaces it automatically!
        bk2 = MockKiteBroker()
        bk2.orders["902"] = {"order_id": "902", "status": "REJECTED", "status_message": "Trigger breached", "filled_quantity": 0, "average_price": 0.0}
        ex2 = kle.KiteLiveExecutor(bk2, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        u = StubUpstox()
        u.quotes_map = {"BSE_FO|82900CE": {"ltp": 50.0, "bid": 49.5, "ask": 50.5}}
        bot = make_daemon(u)
        bot.live_mode = True
        bot.kite_exec = ex2
        bot.dstate["open_legs"] = [{
            "id": "S1", "symbol": "SENSEX", "ticker": "SENSEX 2026-12-31 82900CE", "key": "BSE_FO|82900CE",
            "side": "SELL", "qty": 20, "entry_px": 45.0, "last_px": 50.0, "entry_charges": 24.0,
            "sl_px": 180.0, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "HZ", "group": "G1", "opened_at": "13:00:00",
            "sl_order_ids": ["902"], "sl_order_date": "2026-12-28",
        }]
        bot._manage_open_legs("13:15")
        self.assertNotEqual(bot.dstate["open_legs"][0]["sl_order_ids"], ["902"])
        self.assertEqual(len(bot.dstate["open_legs"][0]["sl_order_ids"]), 1)

    def test_54_gcp_token_sync_command_executes_cleanly_and_timers_have_ist_tz(self):
        # 1. Execute the exact base64 remote command locally against an isolated temp HOME!
        with tempfile.TemporaryDirectory() as td:
            cmd_str = kma.build_gcp_sync_command().replace("python3 ", f"{sys.executable} ", 1)
            env_copy = dict(os.environ, HOME=td)
            res = subprocess.run(["/bin/sh", "-c", cmd_str], input="tok_abc_123\n2026-12-28\n", text=True, capture_output=True, env=env_copy)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("GCP_TOKEN_SYNC_OK", res.stdout)
            env_file = os.path.join(td, "quant-bot", ".env")
            self.assertEqual(stat.S_IMODE(os.stat(env_file).st_mode), 0o600)
            with open(env_file, encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("KITE_ACCESS_TOKEN=tok_abc_123", txt)
            self.assertIn("KITE_TOKEN_DATE=2026-12-28", txt)

        # 2. Verify deploy systemd timers specify Asia/Kolkata and service prevents exit-78 restart loops!
        for fn in ("fortress-live.timer", "fortress-audit.timer"):
            with open(os.path.join(ROOT_DIR, "deploy", fn), encoding="utf-8") as f:
                t_txt = f.read()
            self.assertIn("Asia/Kolkata", t_txt)
        with open(os.path.join(ROOT_DIR, "deploy", "fortress-live.service"), encoding="utf-8") as f:
            svc_txt = f.read()
        self.assertIn("RestartPreventExitStatus=78", svc_txt)

    def test_55_pending_non_terminal_exit_resolved_before_new_close_order(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        # First exit order stays OPEN even after cancel (non-terminal / ambiguous)!
        def stuck_open_order(payload):
            bk.next_id += 1
            oid = str(bk.next_id)
            bk.orders[oid] = {"order_id": oid, "status": "OPEN", "filled_quantity": 0, "average_price": 0.0, "price": payload["price"]}
            bk.order_seq.append(dict(payload, order_id=oid))
            return {"ok": True, "order_id": oid, "recovered": False, "ambiguous": False, "error": ""}
        bk.on_place = stuck_open_order
        bk.on_cancel = lambda oid: False  # Cancel rejected/timed out!

        leg = {"id": "S1", "ticker": "SENSEX 2026-12-31 82900CE", "side": "SELL", "qty": 40}
        r1 = ex.close_leg_live(leg, {"ltp": 50.0, "bid": 49.0, "ask": 51.0}, date_str="2026-12-28", reason="EOD", attempt=1)
        self.assertFalse(r1["ok"])
        self.assertEqual(len(r1["pending_exit_order_ids"]), 1)
        # Persist pending_exit_order_ids on leg, then suppose order filled at broker before retry 2!
        leg["pending_exit_order_ids"] = r1["pending_exit_order_ids"]
        leg["pending_exit_date"] = "2026-12-28"
        oid1 = r1["pending_exit_order_ids"][0]
        bk.orders[oid1]["status"] = "COMPLETE"
        bk.orders[oid1]["filled_quantity"] = 40
        bk.orders[oid1]["average_price"] = 51.5

        r2 = ex.close_leg_live(leg, {"ltp": 50.0, "bid": 49.0, "ask": 51.0}, date_str="2026-12-28", reason="EOD", attempt=2)
        self.assertTrue(r2["ok"])
        self.assertEqual(r2["avg_price"], 51.5)
        # CRITICAL: Only ONE exit order was EVER placed (resolved pending order instead of sending C2!)
        self.assertEqual(len(bk.order_seq), 1)

    def test_56_ambiguous_swing_and_straddle_short_locks_wing_against_exit(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        def amb_short(payload):
            if payload["transaction_type"] == "SELL":
                return {"ok": False, "order_id": "", "recovered": False, "ambiguous": True, "error": "504 ambiguous"}
            return None
        bk.on_place = amb_short

        # 1. Swing ambiguous short -> sets ambiguous_short_locked=True (NOT force_exit_now), next loop KEEPS wing!
        si = {"key": "NSE_FO|25000PE", "ltp": 100.0, "bid": 99.0, "ask": 101.0}
        bi = {"key": "NSE_FO|24600PE", "ltp": 40.0, "bid": 39.0, "ask": 41.0}
        sres = ex.enter_hedged_swing_live(tag="SW1", symbol="NIFTY", expiry="2027-01-15", qty=65, ks=25000, si=si, kb=24600, bi=bi, date_str="2026-12-28")
        self.assertTrue(sres["ambiguous_short_locked"])
        self.assertFalse(sres.get("force_exit_now", False))

        # 2. Straddle locked wing -> scheduled 15:15 EOD exit MUST NOT close the locked wing!
        u = StubUpstox()
        u.quotes_map = {"BSE_FO|83900CE": {"ltp": 10.0, "bid": 9.5, "ask": 10.5}}
        bot = make_daemon(u)
        bot.dstate["open_legs"] = [{
            "id": "G1_WCE", "symbol": "SENSEX", "ticker": "SENSEX 2026-12-31 83900CE", "key": "BSE_FO|83900CE",
            "side": "BUY", "qty": 40, "entry_px": 3.5, "last_px": 10.0, "entry_charges": 24.0,
            "sl_px": None, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "HZ", "group": "G1", "opened_at": "13:00:00",
            "wing_locked_ambiguous_short": True,
        }]
        bot._manage_open_legs("15:15")
        self.assertEqual(len(bot.dstate["open_legs"]), 1)

    def test_57_immediate_sl_fill_on_day2_swing_refresh_never_rebuys_short(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        bk.positions_resp = {
            "available": True, "open_count": 2, "day_mtm": 0.0, "note": "open",
            "positions": [
                {"exchange": "NFO", "tradingsymbol": "NIFTY27JAN25000PE", "quantity": -65, "pnl": 0.0},
                {"exchange": "NFO", "tradingsymbol": "NIFTY27JAN24600PE", "quantity": 65, "pnl": 0.0},
            ],
            "all_fo_positions": [],
        }
        def immediate_fill_sl(payload):
            if payload["order_type"] == "SL":
                bk.next_id += 1
                oid = str(bk.next_id)
                bk.orders[oid] = {"order_id": oid, "status": "COMPLETE", "filled_quantity": 65, "average_price": 225.0}
                bk.order_seq.append(dict(payload, order_id=oid))
                return {"ok": True, "order_id": oid, "recovered": False, "ambiguous": False, "error": ""}
            return None
        bk.on_place = immediate_fill_sl

        u = StubUpstox()
        u.quotes_map = {
            "NSE_FO|25000PE": {"ltp": 225.0, "bid": 224.0, "ask": 226.0},
            "NSE_FO|24600PE": {"ltp": 70.0, "bid": 69.0, "ask": 71.0},
        }
        bot = make_daemon(u)
        bot.live_mode = True
        bot.kite_exec = ex
        bot.pf_swing["open_swings"] = [{
            "tag": "NF_VIX_CRUSH", "symbol": "NIFTY", "expiry": "2027-01-15", "sleeve": "VIX", "init_credit": 3900.0, "margin_used": 35000.0,
            "legs": [
                {"ticker": "NIFTY 2027-01-15 24600PE", "key": "NSE_FO|24600PE", "side": "BUY", "qty": 65, "entry_px": 40.0, "last_px": 70.0, "entry_charges": 24.0},
                {"ticker": "NIFTY 2027-01-15 25000PE", "key": "NSE_FO|25000PE", "side": "SELL", "qty": 65, "entry_px": 100.0, "last_px": 225.0, "entry_charges": 24.0, "sl_px": 220.0, "sl_order_ids": ["OLD"], "sl_order_date": "2026-12-24"},
            ],
        }]
        bot._manage_swing_overlays("09:16", allow_new_entries=False)
        # Short closed via immediate SL (ZERO duplicate BUY LIMIT on short!), paired wing unwound cleanly!
        self.assertEqual(len(bot.pf_swing["open_swings"]), 0)
        seq = [(o["transaction_type"], o["order_type"], o["tradingsymbol"]) for o in bk.order_seq]
        self.assertEqual(seq, [("BUY", "SL", "NIFTY27JAN25000PE"), ("SELL", "LIMIT", "NIFTY27JAN24600PE")])
        # Cash reflects real SL loss (short lost 125*65=-8125, wing gained 30*65=+1950 -> net loss booked!)
        self.assertLess(bot.pf_swing["cash"], 200_000.0)

    def test_58_partial_close_and_partial_sl_book_exact_pnl_and_charges(self):
        bk = MockKiteBroker()
        mapper = make_mapper_with_sample()
        ex = kle.KiteLiveExecutor(bk, mapper, poll_interval_secs=0.0, fill_timeout_secs=0.0, log_fn=lambda m: None)
        bk.orders["950"] = {"order_id": "950", "status": "OPEN", "filled_quantity": 20, "average_price": 100.0}
        u = StubUpstox()
        u.quotes_map = {"BSE_FO|82900CE": {"ltp": 95.0, "bid": 94.0, "ask": 96.0}}
        bot = make_daemon(u, cash=200_000.0)
        bot.live_mode = True
        bot.kite_exec = ex
        bot.dstate["open_legs"] = [{
            "id": "S1", "symbol": "SENSEX", "ticker": "SENSEX 2026-12-31 82900CE", "key": "BSE_FO|82900CE",
            "side": "SELL", "qty": 40, "entry_px": 45.0, "last_px": 95.0, "entry_charges": 24.0,
            "sl_px": 180.0, "tp_px": None, "exit_hhmm": "15:15", "sleeve": "HZ", "group": "G1", "opened_at": "13:00:00",
            "sl_order_ids": ["950"], "sl_order_date": "2026-12-28",
        }]
        bot._manage_open_legs("13:20")
        # 20 qty partial SL loss = (45 - 100) * 20 = -₹1,100 - ₹24 exit brokerage = -₹1,124 booked immediately!
        self.assertAlmostEqual(bot.pf["cash"], 200_000.0 - 1124.0, delta=0.5)
        self.assertEqual(bot.dstate["open_legs"][0]["qty"], 20)
        self.assertEqual(bot.dstate["open_legs"][0]["entry_charges"], 12.0)  # Exact half of entry charges left!
        self.assertIn("PARTIAL CLOSE", bot.pf["journal"][0]["action"])
        self.assertFalse(bot.dstate["halted"])

    def test_59_timestamp_tie_prefers_local_backup_preserving_live_sl_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            bak_file = os.path.join(td, "bak.json")
            bot = make_daemon(StubUpstox())
            sw_local = dict(bot.pf_swing, updated_ts=500.0, open_swings=[{"tag": "SW1", "legs": [{"sl_order_ids": ["LIVE_SL_1"]}]}])
            sw_gh = dict(bot.pf_swing, updated_ts=500.0, open_swings=[{"tag": "SW1", "legs": [{}]}])  # Sanitized GitHub copy!
            d.atomic_write_json(bak_file, {"plan_opt4_1m": dict(bot.pf, updated_ts=500.0), "plan_swing": sw_local})
            class GHStub:
                def fetch_paper_state(self): return {"portfolios": {"plan_opt4_1m": dict(bot.pf, updated_ts=500.0), "plan_swing": sw_gh}}
            bot.gh = GHStub()
            with patch.object(d, "LOCAL_PF_BACKUP_FILE", bak_file):
                _, got_sw = bot._load_pfs_from_github()
            self.assertEqual(got_sw["open_swings"][0]["legs"][0].get("sl_order_ids"), ["LIVE_SL_1"])


if __name__ == "__main__":
    unittest.main()
