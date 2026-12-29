import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import realistic_1m_backtester as bt

M920 = bt.hhmm_to_m("09:20")  # fill bar of the 09:20 straddle
DATE = "2026-05-12"


def series(price, volume=100_000):
    o = np.full(bt.N_BARS, float(price))
    return bt.OptionSeries(o, o.copy(), o.copy(), o.copy(), np.full(bt.N_BARS, float(volume)))


def edit(s, m, o=None, h=None, l=None, c=None):
    for arr, val in ((s.o, o), (s.h, h), (s.l, l), (s.c, c)):
        if val is not None:
            arr[m] = val


def hole(s, start, stop):
    """Remove all trades in [start, stop)."""
    for arr in (s.o, s.h, s.l, s.c):
        arr[start:stop] = np.nan
    s.v[start:stop] = 0
    s.__init__(s.o, s.h, s.l, s.c, s.v)


def make_day(symbol="SENSEX", short_px=100.0, wing_px=10.0):
    atm, wing = (80000, 1000) if symbol == "SENSEX" else (24000, 400)
    opt = {
        (atm, "CE"): series(short_px), (atm, "PE"): series(short_px),
        (atm + wing, "CE"): series(wing_px), (atm - wing, "PE"): series(wing_px),
    }
    if symbol == "SENSEX":  # 13:00 +/-400 hero-zero strikes and wings
        opt.update({(80400, "CE"): series(short_px), (79600, "PE"): series(short_px),
                    (81400, "CE"): series(wing_px), (78600, "PE"): series(wing_px)})
    spot = np.full(bt.N_BARS, float(atm))
    return bt.DayData(DATE, symbol, spot.copy(), spot.copy(), spot.copy(), opt, prev_close=float(atm), vix_prev=13.0)


def run(days, strategies, **cfg):
    return bt.run_backtest([DATE], {DATE: {d.symbol: d for d in days}}, strategies, bt.Config(**cfg))


def events(trade, key, action):
    return [e for e in trade.events if e[1] == key and e[2] == action]


CE, PE, WCE = (80000, "CE"), (80000, "PE"), (81000, "CE")


class NoForwardFillTests(unittest.TestCase):
    def test_zero_volume_bar_is_not_observed(self):
        s = bt.OptionSeries([10, 10], [10, 10], [10, 10], [10, 10], [5, 0])
        self.assertEqual(s.obs_mask.tolist(), [True, False])
        self.assertEqual(s.quote_age(1), 1)

    def test_stale_short_quote_rejects_entry(self):
        day = make_day()
        hole(day.opt[CE], M920 - 3, M920)  # age 3 at the signal bar
        eng = run([day], ["SENSEX_0920"])
        self.assertEqual(eng.trades, [])
        self.assertEqual(eng.stats["SENSEX_0920"]["skipped_liquidity"], 1)

    def test_quote_age_two_is_accepted(self):
        day = make_day()
        hole(day.opt[CE], M920 - 2, M920)
        self.assertEqual(len(run([day], ["SENSEX_0920"]).trades), 1)

    def test_wing_without_recent_volume_rejects_entry(self):
        day = make_day()
        signal = bt.STRATEGIES["SENSEX_1300"]["signal_m"]
        hole(day.opt[(81400, "CE")], signal - 4, signal + 1)  # traded earlier, silent for 5 bars
        eng = run([day], ["SENSEX_1300"])
        self.assertEqual(eng.trades, [])
        self.assertEqual(eng.stats["SENSEX_1300"]["skipped_liquidity"], 1)

    def test_no_print_on_fill_bar_is_unfilled(self):
        day = make_day()
        hole(day.opt[PE], M920, M920 + 1)
        eng = run([day], ["SENSEX_0920"])
        self.assertEqual(eng.trades, [])
        self.assertEqual(eng.stats["SENSEX_0920"]["liq_no_print_next_bar"], 1)

    def test_time_exit_waits_for_next_observed_bar(self):
        day = make_day()
        hole(day.opt[CE], bt.EXIT_M, bt.EXIT_M + 4)
        edit(day.opt[CE], bt.EXIT_M + 4, o=70)
        t = run([day], ["SENSEX_0920"]).trades[0]
        (m, _, _, px, _), = events(t, CE, "CLOSE_BUY")
        self.assertEqual(m, bt.EXIT_M + 4)
        self.assertGreaterEqual(px, 70)
        self.assertLess(px, 71)
        self.assertGreaterEqual(events(t, WCE, "CLOSE_SELL")[0][0], m)  # wing never leaves first

    def test_stop_waits_for_next_observed_bar(self):
        day = make_day()
        hole(day.opt[CE], 50, 60)
        edit(day.opt[CE], 60, o=180, h=185, l=175, c=180)
        t = run([day], ["SENSEX_0920"]).trades[0]
        (m, _, _, px, reason), = events(t, CE, "CLOSE_BUY")
        self.assertEqual((m, reason), (60, "stop_loss"))
        self.assertGreaterEqual(px, 180)  # gap through the ~135 stop, no invented stop-price fill

    def test_never_traded_again_settles_at_intrinsic(self):
        day = make_day()
        hole(day.opt[CE], 100, bt.N_BARS)
        t = run([day], ["SENSEX_0920"]).trades[0]
        (_, _, _, px, reason), = events(t, CE, "CLOSE_BUY")
        self.assertEqual((px, reason), (0.0, "expiry_settlement"))


class NextBarFillTests(unittest.TestCase):
    def test_entry_fills_at_next_bar_open_not_signal_close(self):
        day = make_day()
        edit(day.opt[CE], M920 - 1, c=150, h=150)
        edit(day.opt[CE], M920, o=120, h=120, c=100)
        t = run([day], ["SENSEX_0920"]).trades[0]
        (m, _, _, px, _), = events(t, CE, "OPEN_SELL")
        self.assertEqual(m, M920)
        self.assertEqual(px, bt.fill_price(120, "SELL", day.opt[CE].recent_volume(M920 - 1), t.legs[-1].qty, 1.0))
        self.assertLess(px, 120)

    def test_breakout_fills_on_following_bar(self):
        day = make_day("NIFTY", short_px=50)
        day.spot_c[220:] = 24100
        day.opt[(24100, "CE")] = series(40)
        edit(day.opt[(24100, "CE")], 221, o=44)
        t = run([day], ["NIFTY_PM_BO"]).trades[0]
        (m, _, _, px, _), = events(t, (24100, "CE"), "OPEN_BUY")
        self.assertEqual(m, 221)
        self.assertGreater(px, 44)
        self.assertEqual(t.legs[0].qty, 65)

    def test_slippage_wider_on_cheap_options_and_scales(self):
        cheap = bt.slippage_points(8, 1e6, 65, 1.0) / 8
        rich = bt.slippage_points(200, 1e6, 65, 1.0) / 200
        self.assertGreater(cheap, rich)
        self.assertAlmostEqual(bt.slippage_points(200, 1e6, 65, 3.0), 3 * bt.slippage_points(200, 1e6, 65, 1.0))


class MarginTests(unittest.TestCase):
    def test_overlapping_entry_blocked_while_margin_in_use(self):
        eng = run([make_day()], ["SENSEX_0920", "SENSEX_1300"])
        self.assertEqual([t.strategy for t in eng.trades], ["SENSEX_0920"])
        self.assertEqual(eng.stats["SENSEX_1300"]["skipped_margin"], 1)
        self.assertLessEqual(eng.daily[0]["peak_margin_pct"], 85.0)

    def test_simultaneous_entries_share_one_pool(self):
        eng = run([make_day("NIFTY"), make_day("SENSEX")], ["NIFTY_0920", "SENSEX_0920"])
        self.assertEqual([t.strategy for t in eng.trades], ["NIFTY_0920"])
        self.assertEqual(eng.stats["SENSEX_0920"]["skipped_margin"], 1)

    def test_integer_lots(self):
        eng = run([make_day("NIFTY")], ["NIFTY_0920"], initial_capital=350_000)
        t = eng.trades[0]
        self.assertEqual(t.lots, 3)  # 0.85 * 3.5L = 2.975L -> 3 x 95k
        self.assertTrue(all(leg.qty == 195 for leg in t.legs))

    def test_insufficient_capital_takes_no_fraction(self):
        eng = run([make_day("SENSEX")], ["SENSEX_0920"], initial_capital=180_000)
        self.assertEqual(eng.trades, [])
        self.assertEqual(eng.stats["SENSEX_0920"]["skipped_margin"], 1)

    def test_margin_released_after_both_shorts_stop(self):
        day = make_day()
        for key in (CE, PE):
            edit(day.opt[key], 30, h=140)
        eng = run([day], ["SENSEX_0920", "SENSEX_1300"], daily_loss_pct=0.5)
        self.assertEqual(len(eng.trades), 2)


class KillSwitchTests(unittest.TestCase):
    def crash_day(self, level):
        day = make_day(short_px=400)
        s = day.opt[CE]
        for arr in (s.o, s.h, s.l, s.c):
            arr[100:] = level
        return day

    def test_flatten_at_next_bar_open_and_block_new_entries(self):
        # one lot, short 400 -> 500 on CE = -2,000; below stop (540)
        day = self.crash_day(500)
        eng = run([day], ["SENSEX_0920", "SENSEX_1300"], daily_loss_pct=0.008)
        t = eng.trades[0]
        (m, _, _, _, reason), = events(t, CE, "CLOSE_BUY")
        self.assertEqual((m, reason), (101, "kill_switch"))
        self.assertEqual(events(t, PE, "CLOSE_BUY")[0][0], 101)
        self.assertEqual(events(t, WCE, "CLOSE_SELL")[0][0], 101)
        self.assertEqual(len(eng.trades), 1)
        self.assertEqual(eng.stats["SENSEX_1300"].get("signals", 0), 0)

    def test_two_percent_cap_trips_where_four_percent_does_not(self):
        # short 1000 -> 1250 on one SENSEX lot is about -5,000; the 35% stop (~1345) is untouched
        for cap, expected in ((0.02, "kill_switch"), (0.04, "time_exit")):
            day = make_day(short_px=1000)
            for arr in (day.opt[CE].o, day.opt[CE].h, day.opt[CE].l, day.opt[CE].c):
                arr[100:] = 1250
            t = run([day], ["SENSEX_0920"], daily_loss_pct=cap).trades[0]
            self.assertEqual(events(t, CE, "CLOSE_BUY")[0][4], expected)


class AccountingTests(unittest.TestCase):
    def test_cash_reconciles_with_trades_and_yield(self):
        eng = run([make_day()], ["SENSEX_0920"])
        d = eng.daily[0]
        self.assertAlmostEqual(d["trading"], sum(t.pnl for t in eng.trades), places=6)
        self.assertAlmostEqual(d["end"], d["start"] + d["trading"] + d["interest"] - d["tax"], places=6)

    def test_yield_only_on_unblocked_cash(self):
        busy = run([make_day()], ["SENSEX_0920"]).daily[0]["interest"]
        idle = bt.run_backtest([DATE], {}, ["SENSEX_0920"]).daily[0]["interest"]
        self.assertAlmostEqual(idle, 200_000 * 0.055 / 252, places=6)
        self.assertLess(busy, idle * 0.3)

    def test_sell_side_stt_is_april_2026_rate(self):
        diff = bt.charges(1000, 100, "SELL", "NIFTY") - bt.charges(1000, 100, "BUY", "NIFTY")
        self.assertAlmostEqual(diff, 100_000 * (0.0015 - 0.00003), places=6)


if __name__ == "__main__":
    unittest.main()
