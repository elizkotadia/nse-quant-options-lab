"""
realistic_1m_backtester.py
--------------------------
Standalone 1-minute options backtester for the FORTRESS-SEBI-v2.1 intraday sleeve.

Execution rules
  - A bar is tradable only if it really printed with volume > 0 (no forward-filled fills).
    Last-observed closes are used for signals, strike selection and marking ONLY.
  - A signal on bar m close fills at bar m+1 OPEN. Every leg of a structure must print on m+1.
  - Entry is rejected if any leg's quote is older than 2 minutes or it has no volume in 5 bars.
  - Stops / targets are resting orders checked on real bars only (gap-through fills at open).
    Scheduled and forced exits fill at the next observed open; shorts always before wings.
  - A leg that never prints again is cash-settled at expiry intrinsic (all trades are 0-DTE).

Run:  .venv/bin/python realistic_1m_backtester.py
"""

import glob
import hashlib
import json
import math
import os
import subprocess
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_1M_DIR = os.path.join(DATA_DIR, "intraday_1m")
REPORT_PATH = os.path.join(DATA_DIR, "realistic_1m_audit_report.json")

STRATEGY_VERSION = "FORTRESS-SEBI-v2.1"
START_DATE, END_DATE = "2024-01-01", "2026-07-31"
N_BARS = 375  # 09:15 (0) .. 15:29 (374)

LOT_SIZE = {"NIFTY": 65, "SENSEX": 20}
MARGIN_PER_LOT = {"NIFTY": 95_000.0, "SENSEX": 155_000.0}
STRIKE_STEP = {"NIFTY": 50, "SENSEX": 100}
WING_TARGET = {"NIFTY": (400, 700), "SENSEX": (1000, 1600)}  # (target distance, max distance)
MARGIN_CAP = 0.85
MAX_LOTS = 4
MAX_QUOTE_AGE = 2
LIQUIDITY_WINDOW = 5
LIQUID_YIELD = 0.055
TAX_RATE = 0.30
TICK = 0.05
EXIT_M = 360  # 15:15


def hhmm_to_m(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return (int(h) - 9) * 60 + int(m) - 15


# Signal bar = the bar that closes just before the daemon's entry time.
STRATEGIES = {
    "NIFTY_0920": {"symbol": "NIFTY", "kind": "short", "signal_m": hhmm_to_m("09:19"), "offset": 0, "sl_pct": 0.35},
    "SENSEX_0920": {"symbol": "SENSEX", "kind": "short", "signal_m": hhmm_to_m("09:19"), "offset": 0, "sl_pct": 0.35},
    "SENSEX_1300": {"symbol": "SENSEX", "kind": "short", "signal_m": hhmm_to_m("12:59"), "offset": 400, "sl_pct": 3.00},
    "NIFTY_PM_BO": {"symbol": "NIFTY", "kind": "breakout", "sl_pct": 0.35, "tp_pct": 1.80},
    "SENSEX_PM_BO": {"symbol": "SENSEX", "kind": "breakout", "sl_pct": 0.35, "tp_pct": 1.80},
}

# Daemon calendars cover 2026+ only; 2024-25 entries are added here so the same guards apply historically.
BLACKOUT_DATES = {
    "2024-02-01", "2024-06-04", "2024-07-23", "2025-02-01", "2026-02-01",
}
RBI_MPC_DATES = {
    "2024-02-08", "2024-04-05", "2024-06-07", "2024-08-08", "2024-10-09", "2024-12-06",
    "2025-02-07", "2025-04-09", "2025-06-06", "2025-08-06", "2025-10-01", "2025-12-05",
    "2026-02-06", "2026-04-08", "2026-06-05",
}
SHOCK_VIX_LIMIT = 22.0
SHOCK_MOVE_PCT = 0.018


@dataclass
class Config:
    slip_mult: float = 1.0
    daily_loss_pct: float = 0.04
    initial_capital: float = 200_000.0
    macro_guards: bool = True


class OptionSeries:
    """1-minute arrays for one contract. Unobserved bars stay NaN."""

    def __init__(self, o, h, l, c, v):
        self.o, self.h, self.l, self.c = (np.asarray(a, dtype=float) for a in (o, h, l, c))
        self.v = np.nan_to_num(np.asarray(v, dtype=float))
        self.obs_mask = (self.v > 0) & np.isfinite(self.o) & np.isfinite(self.c)
        self.last_obs = np.maximum.accumulate(np.where(self.obs_mask, np.arange(len(self.v)), -1))

    def quote_age(self, m: int) -> float:
        j = self.last_obs[m]
        return math.inf if j < 0 else float(m - j)

    def last_price(self, m: int) -> float:
        """Last traded close at or before m. For selection and marking, never for fills."""
        j = self.last_obs[m]
        return math.nan if j < 0 else float(self.c[j])

    def recent_volume(self, m: int) -> float:
        """Volume in the 5 bars ending at m."""
        if m < 0:
            return 0.0
        return float(self.v[max(0, m - LIQUIDITY_WINDOW + 1): m + 1].sum())

    def is_fresh(self, m: int) -> bool:
        return self.quote_age(m) <= MAX_QUOTE_AGE and self.recent_volume(m) > 0


@dataclass
class DayData:
    """One symbol on one 0-DTE day."""
    date: str
    symbol: str
    spot_h: np.ndarray
    spot_l: np.ndarray
    spot_c: np.ndarray
    opt: dict  # (strike, "CE"|"PE") -> OptionSeries
    prev_close: float = math.nan
    vix_prev: float = math.nan


def last_finite(arr, m: int) -> float:
    idx = np.flatnonzero(np.isfinite(arr[: m + 1]))
    return float(arr[idx[-1]]) if len(idx) else math.nan


# ------------------------------------------------------------------------------
# Costs
# ------------------------------------------------------------------------------
def slippage_points(price: float, recent_vol: float, qty: int, slip_mult: float) -> float:
    """Half-spread + impact. Percentage is wider on cheap options and on thin recent volume."""
    if price < 5:
        pct = 0.05
    elif price < 10:
        pct = 0.03
    elif price < 30:
        pct = 0.015
    elif price < 100:
        pct = 0.0075
    else:
        pct = 0.004
    if recent_vol < 3 * qty:
        liquidity = 2.0
    elif recent_vol < 10 * qty:
        liquidity = 1.5
    else:
        liquidity = 1.0
    return max(TICK, price * pct * liquidity) * slip_mult


def fill_price(raw: float, side: str, recent_vol: float, qty: int, slip_mult: float) -> float:
    s = slippage_points(raw, recent_vol, qty, slip_mult)
    if side == "BUY":
        return round(math.ceil((raw + s) / TICK - 1e-9) * TICK, 2)
    return round(max(TICK, math.floor((raw - s) / TICK + 1e-9) * TICK), 2)


def charges(price: float, qty: int, side: str, symbol: str) -> float:
    """Apr-2026 F&O option charges for one executed order."""
    turnover = price * qty
    brokerage = 20.0
    exchange = turnover * (0.0003503 if symbol == "NIFTY" else 0.000325)
    sebi = turnover * 0.000001
    gst = 0.18 * (brokerage + exchange + sebi)
    stt = turnover * 0.0015 if side == "SELL" else 0.0
    stamp = turnover * 0.00003 if side == "BUY" else 0.0
    return brokerage + exchange + sebi + gst + stt + stamp


# ------------------------------------------------------------------------------
# Portfolio state
# ------------------------------------------------------------------------------
@dataclass
class Leg:
    trade: "Trade"
    key: tuple
    series: OptionSeries
    side: str  # "BUY" or "SELL" (opening side)
    qty: int
    entry_px: float = 0.0
    sl_px: float = None
    tp_px: float = None
    open: bool = False


@dataclass
class Trade:
    strategy: str
    symbol: str
    date: str
    day: DayData
    lots: int
    entry_m: int
    margin: float
    premium_reserved: float
    legs: list = field(default_factory=list)
    pnl: float = 0.0  # net of charges
    charges: float = 0.0
    events: list = field(default_factory=list)  # (minute, leg key, action, price, reason)

    def has_open_short(self) -> bool:
        return any(leg.open and leg.side == "SELL" for leg in self.legs)


class Engine:
    def __init__(self, strategies, cfg: Config):
        self.strategies = list(strategies)
        self.cfg = cfg
        self.cash = cfg.initial_capital
        self.trades = []
        self.stats = {s: {} for s in self.strategies}
        self.daily = []
        self.fy = None
        self.fy_income = 0.0
        self.tax_paid = 0.0
        self.yield_total = 0.0

    def count(self, strategy, key):
        self.stats[strategy][key] = self.stats[strategy].get(key, 0) + 1

    # -- account ---------------------------------------------------------------
    def open_legs(self):
        return [leg for t in self.active for leg in t.legs if leg.open]

    def unrealized(self, m):
        total = 0.0
        for leg in self.open_legs():
            px = leg.series.last_price(m)
            if not math.isfinite(px):
                px = leg.entry_px
            total += (px - leg.entry_px if leg.side == "BUY" else leg.entry_px - px) * leg.qty
        return total

    def blocked_capital(self):
        """Hedged margin (held while any short is open) plus long premium paid or reserved."""
        total = 0.0
        for t in self.pending:
            total += t.margin + t.premium_reserved
        for t in self.active:
            if t.has_open_short():
                total += t.margin
            total += sum(l.entry_px * l.qty for l in t.legs if l.open and l.side == "BUY")
        return total

    # -- fills -----------------------------------------------------------------
    def open_pending(self, m):
        for t in self.pending:
            if any(not leg.series.obs_mask[m] for leg in t.legs):
                self.count(t.strategy, "skipped_liquidity")
                self.count(t.strategy, "liq_no_print_next_bar")
                continue
            spec = STRATEGIES[t.strategy]
            for leg in sorted(t.legs, key=lambda x: 0 if x.side == "BUY" else 1):  # wings first
                leg.entry_px = fill_price(float(leg.series.o[m]), leg.side, leg.series.recent_volume(m - 1),
                                          leg.qty, self.cfg.slip_mult)
                leg.open = True
                if spec["kind"] == "breakout":
                    leg.sl_px = leg.entry_px * (1 - spec["sl_pct"])
                    leg.tp_px = leg.entry_px * (1 + spec["tp_pct"])
                elif leg.side == "SELL":
                    leg.sl_px = leg.entry_px * (1 + spec["sl_pct"])
                self._book_charges(t, charges(leg.entry_px, leg.qty, leg.side, t.symbol))
                t.events.append((m, leg.key, "OPEN_" + leg.side, leg.entry_px, "entry"))
            t.entry_m = m
            self.active.append(t)
            self.trades.append(t)
            self.count(t.strategy, "filled")
        self.pending = []

    def _book_charges(self, t, amount):
        t.charges += amount
        t.pnl -= amount
        self.cash -= amount

    def close_leg(self, leg, m, raw_px, reason, *, slip=True, fee=True):
        t = leg.trade
        side = "SELL" if leg.side == "BUY" else "BUY"
        px = fill_price(raw_px, side, leg.series.recent_volume(m - 1), leg.qty, self.cfg.slip_mult) if slip else raw_px
        gross = (px - leg.entry_px if leg.side == "BUY" else leg.entry_px - px) * leg.qty
        t.pnl += gross
        self.cash += gross
        if fee:
            self._book_charges(t, charges(px, leg.qty, side, t.symbol))
        leg.open = False
        t.events.append((m, leg.key, "CLOSE_" + side, px, reason))

    def process_exits(self, m):
        legs = sorted(self.open_legs(), key=lambda x: 0 if x.side == "SELL" else 1)
        # 1. Market exits at the open (forced or scheduled), only on a real print
        for leg in legs:
            forced = id(leg.trade) in self.forced
            if not (forced or m >= EXIT_M):
                continue
            if leg.side == "BUY" and leg.trade.has_open_short():
                continue
            if m >= EXIT_M and leg.side == "BUY" and leg.sl_px is None:
                last = leg.series.last_price(m - 1)
                if math.isfinite(last) and last <= 0.25:
                    self.close_leg(leg, m, 0.0, "dust wing expired", slip=False, fee=False)
                    continue
            if leg.series.obs_mask[m]:
                self.close_leg(leg, m, float(leg.series.o[m]), "kill_switch" if forced else "time_exit")
        # 2. Resting stop / target inside the bar (stop checked first)
        for leg in legs:
            if not leg.open or leg.sl_px is None or m >= EXIT_M or not leg.series.obs_mask[m]:
                continue
            o, h, l = leg.series.o[m], leg.series.h[m], leg.series.l[m]
            if leg.side == "SELL" and h >= leg.sl_px:
                self.close_leg(leg, m, float(max(o, leg.sl_px)), "stop_loss")
            elif leg.side == "BUY" and l <= leg.sl_px:
                self.close_leg(leg, m, float(min(o, leg.sl_px)), "stop_loss")
            elif leg.side == "BUY" and h >= leg.tp_px:
                self.close_leg(leg, m, float(leg.tp_px), "take_profit")

    def settle_expiry(self):
        for leg in sorted(self.open_legs(), key=lambda x: 0 if x.side == "SELL" else 1):
            day = leg.trade.day
            window = day.spot_c[345:][np.isfinite(day.spot_c[345:])]
            spot = float(window.mean()) if len(window) else last_finite(day.spot_c, N_BARS - 1)
            strike, otype = leg.key
            value = max(0.0, spot - strike if otype == "CE" else strike - spot)
            long_itm = leg.side == "BUY" and value > 0
            self.close_leg(leg, N_BARS - 1, value, "expiry_settlement", slip=False, fee=False)
            if long_itm:  # STT on exercised long options
                self._book_charges(leg.trade, value * leg.qty * 0.0015)

    # -- signals ---------------------------------------------------------------
    def shocked(self, day, m):
        if day.vix_prev >= SHOCK_VIX_LIMIT:
            return True
        if not day.prev_close > 0:
            return False
        c = day.spot_c[: m + 1]
        c = c[np.isfinite(c)]
        return bool(len(c)) and float(np.max(np.abs(c / day.prev_close - 1))) >= SHOCK_MOVE_PCT

    def signal_short(self, name, day, m, equity, shock):
        spec = STRATEGIES[name]
        sym = day.symbol
        if self.cfg.macro_guards:
            if day.date in BLACKOUT_DATES or shock:
                self.count(name, "skipped_guard")
                return
        self.count(name, "signals")
        spot = last_finite(day.spot_c, m)
        if not math.isfinite(spot):
            self.count(name, "skipped_data")
            return
        atm = int(round(spot / STRIKE_STEP[sym]) * STRIKE_STEP[sym])
        shorts = [(atm + spec["offset"], "CE"), (atm - spec["offset"], "PE")]
        wings = [self.pick_wing(day, k, ot, m) for k, ot in shorts]
        keys = wings + shorts
        if any(k is None or k not in day.opt for k in keys):
            self.count(name, "skipped_liquidity")
            self.count(name, "liq_missing_contract")
            return
        if not all(day.opt[k].is_fresh(m) for k in keys):
            self.count(name, "skipped_liquidity")
            self.count(name, "liq_stale_quote")
            return
        if any(day.opt[k].last_price(m) < 3.0 for k in shorts):
            self.count(name, "skipped_price_filter")
            return
        lot = LOT_SIZE[sym]
        wing_px = sum(day.opt[k].last_price(m) for k in wings)
        room = MARGIN_CAP * equity - self.blocked_capital()
        for lots in range(MAX_LOTS, 0, -1):
            margin = lots * MARGIN_PER_LOT[sym]
            premium = wing_px * lots * lot
            if margin + premium <= room:
                break
        else:
            self.count(name, "skipped_margin")
            return
        t = Trade(name, sym, day.date, day, lots, m + 1, margin, premium)
        t.legs = [Leg(t, k, day.opt[k], "BUY", lots * lot) for k in wings]
        t.legs += [Leg(t, k, day.opt[k], "SELL", lots * lot) for k in shorts]
        self.pending.append(t)

    @staticmethod
    def pick_wing(day, short_k, otype, m):
        """Daemon find_wing(), using last traded prices as the chain LTP."""
        target, max_dist = WING_TARGET[day.symbol]
        sign = 1 if otype == "CE" else -1
        chain = [((k - short_k) * sign, s.last_price(m), k) for (k, ot), s in day.opt.items() if ot == otype]
        best = [(abs(d - target), px, k) for d, px, k in chain if target * 0.7 <= d <= max_dist and px >= 0.4]
        if not best:
            best = [(abs(d - target), px, k) for d, px, k in chain if d >= target * 0.5 and px >= 0.1]
        return (min(best)[2], otype) if best else None

    def signal_breakout(self, name, day, m, equity, morning):
        if m < 210 or m > 314 or morning is None:
            return
        hi, lo = morning
        spot = day.spot_c[m]
        if not math.isfinite(spot):
            return
        if spot > hi * 1.0012:
            otype = "CE"
        elif spot < lo * 0.9988:
            otype = "PE"
        else:
            return
        sym = day.symbol
        atm = int(round(spot / STRIKE_STEP[sym]) * STRIKE_STEP[sym])
        series = day.opt.get((atm, otype))
        if series is None or not 8.0 <= series.last_price(m) <= 180.0:
            return  # daemon keeps polling until the premium is in range
        self.done.add(name)
        self.count(name, "signals")
        if not series.is_fresh(m):
            self.count(name, "skipped_liquidity")
            self.count(name, "liq_stale_quote")
            return
        qty = LOT_SIZE[sym]
        premium = series.last_price(m) * qty + 40.0
        if premium > MARGIN_CAP * equity - self.blocked_capital():
            self.count(name, "skipped_margin")
            return
        t = Trade(name, sym, day.date, day, 1, m + 1, 0.0, premium)
        t.legs = [Leg(t, (atm, otype), series, "BUY", qty)]
        self.pending.append(t)

    # -- day loop --------------------------------------------------------------
    def run_day(self, date, days):
        self._roll_financial_year(date)
        start = self.cash
        self.pending, self.active, self.done, self.forced = [], [], set(), set()
        halted = False
        peak_blocked, worst_mtm = 0.0, 0.0
        names = [n for n in self.strategies if STRATEGIES[n]["symbol"] in days]
        morning = {}
        for sym, day in days.items():
            real = np.isfinite(day.spot_h[:210]) & np.isfinite(day.spot_l[:210])
            morning[sym] = ((float(day.spot_h[:210][real].max()), float(day.spot_l[:210][real].min()))
                            if real.sum() >= 120 else None)

        for m in range(N_BARS if names else 0):
            if self.pending:
                self.open_pending(m)
            if self.active:
                self.process_exits(m)
            day_pnl = self.cash - start + self.unrealized(m)
            worst_mtm = min(worst_mtm, day_pnl)
            if not halted and day_pnl <= -self.cfg.daily_loss_pct * start:
                halted = True
                self.forced = {id(t) for t in self.active}
                for n in names:
                    self.stats[n]["kill_switch_days"] = self.stats[n].get("kill_switch_days", 0) + 1
            equity = min(self.cash, self.cash + self.unrealized(m))
            for name in names:
                if halted or name in self.done or m >= N_BARS - 1:
                    continue
                spec = STRATEGIES[name]
                day = days[spec["symbol"]]
                if spec["kind"] == "short":
                    signal_m = spec["signal_m"]
                    if (self.cfg.macro_guards and date in RBI_MPC_DATES and name.endswith("0920")):
                        signal_m = hhmm_to_m("10:29")
                    if m == signal_m:
                        self.done.add(name)
                        shock = any(self.shocked(d, m) for d in days.values())
                        self.signal_short(name, day, m, equity, shock)
                else:
                    self.signal_breakout(name, day, m, equity, morning[spec["symbol"]])
            peak_blocked = max(peak_blocked, self.blocked_capital())

        if self.active:
            self.settle_expiry()
        trading = self.cash - start
        interest = max(0.0, self.cash - peak_blocked) * LIQUID_YIELD / 252.0
        self.cash += interest
        self.yield_total += interest
        self.fy_income += trading + interest
        self.daily.append({
            "date": date, "start": start, "trading": trading, "interest": interest, "tax": 0.0,
            "end": self.cash, "peak_margin_pct": peak_blocked / start * 100 if start > 0 else 0.0,
            "worst_mtm": worst_mtm,
        })

    def _roll_financial_year(self, date):
        fy = int(date[:4]) if date[5:7] >= "04" else int(date[:4]) - 1
        if self.fy is not None and fy != self.fy:
            self._pay_tax()
        self.fy = fy

    def _pay_tax(self):
        tax = max(0.0, self.fy_income) * TAX_RATE
        self.fy_income = 0.0
        if tax and self.daily:
            self.cash -= tax
            self.tax_paid += tax
            self.daily[-1]["tax"] += tax
            self.daily[-1]["end"] -= tax

    def run(self, calendar, days_by_date):
        for date in calendar:
            self.run_day(date, days_by_date.get(date, {}))
        self._pay_tax()
        return self


# ------------------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------------------
def trade_metrics(trades, stats):
    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    filled = stats.get("filled", 0)
    attempts = filled + stats.get("skipped_liquidity", 0) + stats.get("skipped_margin", 0)

    def r(x):
        return None if x is None else round(float(x), 2)

    return {
        "trades": len(pnls),
        "net_pnl": r(sum(pnls)),
        "total_charges": r(sum(t.charges for t in trades)),
        "expectancy_per_trade": r(np.mean(pnls)) if pnls else None,
        "profit_factor": r(sum(wins) / -sum(losses)) if sum(losses) < 0 else None,
        "win_rate_pct": r(len(wins) / len(pnls) * 100) if pnls else None,
        "avg_win": r(np.mean(wins)) if wins else None,
        "avg_loss": r(np.mean(losses)) if losses else None,
        "fill_rate_pct": r(filled / attempts * 100) if attempts else None,
        "filled": filled,
        "skipped_liquidity": stats.get("skipped_liquidity", 0),
        "skipped_margin": stats.get("skipped_margin", 0),
    }


def equity_metrics(daily):
    """Sharpe is excess over the 5.5% idle yield; tax debits are excluded from daily returns."""
    if not daily:
        return {}
    start = daily[0]["start"]
    end = daily[-1]["end"]
    idx = pd.to_datetime([d["date"] for d in daily])
    years = max((idx[-1] - idx[0]).days / 365.25, 1 / 365.25)
    ret = np.array([(d["trading"] + d["interest"]) / d["start"] for d in daily])
    excess = ret - LIQUID_YIELD / 252.0
    std = excess.std(ddof=1) if len(excess) > 1 else 0.0
    pre_tax = np.concatenate([[1.0], np.cumprod(1 + ret)])
    post_tax = np.array([start] + [d["end"] for d in daily])
    worst = min(daily, key=lambda d: d["trading"] / d["start"])
    return {
        "start_equity": round(start, 2),
        "end_equity": round(end, 2),
        "net_cagr_pct": round(((end / start) ** (1 / years) - 1) * 100, 2) if end > 0 else -100.0,
        "sharpe_excess": round(float(excess.mean() / std * math.sqrt(252)), 2) if std > 1e-12 else 0.0,
        "max_dd_pct": round(float((pre_tax / np.maximum.accumulate(pre_tax) - 1).min()) * 100, 2),
        "max_dd_incl_tax_debits_pct": round(float((post_tax / np.maximum.accumulate(post_tax) - 1).min()) * 100, 2),
        "worst_day": {"date": worst["date"], "rupees": round(worst["trading"], 2),
                      "pct": round(worst["trading"] / worst["start"] * 100, 2)},
        "worst_intraday_mtm": round(min(d["worst_mtm"] for d in daily), 2),
        "peak_margin_pct": round(max(d["peak_margin_pct"] for d in daily), 2),
        "trading_net_pnl": round(sum(d["trading"] for d in daily), 2),
        "idle_yield": round(sum(d["interest"] for d in daily), 2),
        "tax_paid": round(sum(d["tax"] for d in daily), 2),
    }


def half_of(date: str) -> str:
    return f"H{1 if date[5:7] <= '06' else 2}-{date[:4]}"


def summarize(engine: Engine):
    totals = {}
    for stats in engine.stats.values():
        for k, v in stats.items():
            totals[k] = totals.get(k, 0) + v
    totals["kill_switch_days"] = max((s.get("kill_switch_days", 0) for s in engine.stats.values()), default=0)
    out = {**equity_metrics(engine.daily), **trade_metrics(engine.trades, totals), "counters": totals}
    halves = {}
    for h in sorted({half_of(d["date"]) for d in engine.daily}, key=lambda x: (x[-4:], x[:2])):
        daily = [d for d in engine.daily if half_of(d["date"]) == h]
        if len(daily) < 20:  # stub period (first days of H2-2026): too short to annualise
            continue
        trades = [t for t in engine.trades if half_of(t.date) == h]
        halves[h] = {"trading_days": len(daily), **equity_metrics(daily),
                     **trade_metrics(trades, {"filled": len(trades)})}
        for k in ("fill_rate_pct", "filled", "skipped_liquidity", "skipped_margin"):
            del halves[h][k]
    out["half_years"] = halves
    if len(engine.strategies) > 1:
        out["by_strategy"] = {
            s: {**trade_metrics([t for t in engine.trades if t.strategy == s], engine.stats[s]),
                "counters": engine.stats[s]}
            for s in engine.strategies
        }
    else:
        out["counters"] = engine.stats[engine.strategies[0]]
    return out


def run_backtest(calendar, days_by_date, strategies, cfg=None) -> Engine:
    return Engine(strategies, cfg or Config()).run(calendar, days_by_date)


# ------------------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------------------
def _minute_index(df):
    ts = pd.to_datetime(df["timestamp"])
    df = df.assign(m=(ts.dt.hour - 9) * 60 + ts.dt.minute - 15, day=df["trading_day"].astype(str))
    return df[(df["m"] >= 0) & (df["m"] < N_BARS)]


def _bars(df, col, fill=np.nan):
    a = np.full(N_BARS, fill, dtype=float)
    a[df["m"].to_numpy()] = df[col].to_numpy()
    return a


def load_vix_prev():
    """date -> previous session's India VIX close."""
    path = os.path.join(DATA_DIR, "indices_close.pkl")
    if not os.path.exists(path):
        return pd.Series(dtype=float)
    s = pd.read_pickle(path)["^INDIAVIX"].dropna()
    s.index = s.index.strftime("%Y-%m-%d")
    return s


def load_market(start=START_DATE, end=END_DATE):
    """Returns (trading calendar, {date: {symbol: DayData}}, coverage)."""
    vix = load_vix_prev()
    calendar, days_by_date, coverage = set(), {}, {}
    for sym in ("NIFTY", "SENSEX"):
        spot = _minute_index(pd.read_parquet(os.path.join(DATA_1M_DIR, f"{sym}_spot.parquet")))
        groups = dict(tuple(spot.groupby("day", sort=True)))
        ordered = sorted(groups)
        calendar.update(d for d in ordered if start <= d <= end)
        loaded, empty = [], []
        for path in sorted(glob.glob(os.path.join(DATA_1M_DIR, sym, "*.parquet"))):
            date = os.path.basename(path)[: -len(".parquet")]
            if not start <= date <= end:
                continue
            df = pd.read_parquet(path)
            df = _minute_index(df[df["trading_day"].astype(str) == date])
            if df.empty or date not in groups:
                empty.append(date)
                continue
            g = groups[date]
            spot_c = _bars(g, "close")
            ref = last_finite(spot_c, 4)
            if not math.isfinite(ref):
                ref = float(g["close"].iloc[0])
            df = df[(df["strike"] - ref).abs() <= ref * 0.065]
            opt = {}
            for (k, ot), sub in df.groupby(["strike", "option_type"], sort=False):
                opt[(int(k), str(ot))] = OptionSeries(
                    _bars(sub, "open"), _bars(sub, "high"), _bars(sub, "low"), _bars(sub, "close"),
                    _bars(sub, "volume", 0.0))
            i = ordered.index(date)
            prior_vix = vix[vix.index < date]
            days_by_date.setdefault(date, {})[sym] = DayData(
                date, sym, _bars(g, "high"), _bars(g, "low"), spot_c, opt,
                prev_close=float(groups[ordered[i - 1]]["close"].iloc[-1]) if i else math.nan,
                vix_prev=float(prior_vix.iloc[-1]) if len(prior_vix) else math.nan)
            loaded.append(date)
        coverage[sym] = {"zero_dte_days": len(loaded), "first": loaded[0] if loaded else None,
                         "last": loaded[-1] if loaded else None, "expiry_files_without_expiry_day_bars": empty}
    return sorted(calendar), days_by_date, coverage


def dataset_fingerprint():
    files = sorted(glob.glob(os.path.join(DATA_1M_DIR, "**", "*.parquet"), recursive=True))
    digest = hashlib.sha256()
    for path in files:
        digest.update(os.path.relpath(path, DATA_1M_DIR).encode())
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    return {"file_count": len(files), "sha256": digest.hexdigest()}


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE_DIR, text=True).strip()
    except Exception:
        return "unknown"


def main():
    print("Loading 0-DTE chains...")
    calendar, days, coverage = load_market()
    portfolios = {name: [name] for name in STRATEGIES}
    portfolios["CLEAN_NO_920"] = ["SENSEX_1300", "NIFTY_PM_BO", "SENSEX_PM_BO"]
    portfolios["COMBINED"] = list(STRATEGIES)
    report = {
        "strategy_version": STRATEGY_VERSION,
        "git_commit": git_commit(),
        "git_note": "backtester file may be uncommitted relative to git_commit",
        "dataset": dataset_fingerprint(),
        "period": {"first": calendar[0], "last": calendar[-1], "trading_days": len(calendar)},
        "coverage": coverage,
        "assumptions": [
            "Margin per lot is fixed (NIFTY 95000, SENSEX 155000) and held in full while either short is open.",
            "Lot sizes are fixed at 2026 values for all years.",
            "Shock guard uses previous-day VIX close (no intraday VIX) and 1-min spot moves.",
            "2024-2025 budget/election/RBI MPC dates were added by the backtester; the daemon lists 2026+ only.",
            "Slippage is a model; the dataset has no bid/ask.",
            "Stops fill at max(open, stop) plus slippage (mirrored for longs); 5-second tick path is unknown.",
            "30% tax on positive FY trading plus yield income, no loss carry-forward.",
            "STT 0.15% on option sells applied to the whole period.",
            "Swing and equity sleeves are not modelled.",
        ],
        "idle_cash_only_benchmark": equity_metrics(run_backtest(calendar, {}, list(STRATEGIES)).daily),
        "scenarios": {},
    }
    for slip in (1.0, 2.0, 3.0):
        for cap in (0.04, 0.02):
            key = f"slip{slip:.0f}x_cap{int(cap * 100)}pct"
            report["scenarios"][key] = {
                name: summarize(run_backtest(calendar, days, strats, Config(slip_mult=slip, daily_loss_pct=cap)))
                for name, strats in portfolios.items()
            }
            print(f"\n{key}")
            print(f"  {'portfolio':14s} {'CAGR%':>7s} {'Sharpe':>7s} {'MaxDD%':>7s} {'Trades':>6s} {'Win%':>6s} {'PF':>5s} {'NetPnL':>10s} {'Fill%':>6s}")
            for name, r in report["scenarios"][key].items():
                print(f"  {name:14s} {r['net_cagr_pct']:7.2f} {r['sharpe_excess']:7.2f} {r['max_dd_pct']:7.2f} "
                      f"{r['trades']:6d} {r['win_rate_pct'] or 0:6.1f} {r['profit_factor'] or 0:5.2f} "
                      f"{r['net_pnl']:10.0f} {r['fill_rate_pct'] or 0:6.1f}")
    tmp = REPORT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    os.replace(tmp, REPORT_PATH)
    print(f"\nSaved {REPORT_PATH}")


if __name__ == "__main__":
    main()
