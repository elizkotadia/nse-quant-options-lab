"""
Programmatic Trading Backtest Engine for Indian Markets (NSE)
- Initial Capital: Rs. 2,00,000 (2 Lakhs)
- Execution: Signal on Close[t], Fill on Open[t+1] (no look-ahead bias), integer shares only
- Costs: Realistic Zerodha/Dhan CNC delivery charges (STT 0.1%, Stamp 0.015%, Exch+SEBI+GST, DP Rs.15.34/sell) + Slippage
- Taxes: Indian FY (Apr-Mar) FIFO STCG (20%) & LTCG (12.5% above Rs.1.25L exemption) with loss carry-forward, deducted from cash each FY
"""
import os
import math
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

NIFTY50_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "BAJFINANCE.NS", "HCLTECH.NS", "WIPRO.NS", "ULTRACEMCO.NS",
    "NTPC.NS", "POWERGRID.NS", "ONGC.NS", "M&M.NS", "TATASTEEL.NS",
    "JSWSTEEL.NS", "HINDALCO.NS", "COALINDIA.NS", "ADANIPORTS.NS", "ADANIENT.NS",
    "BAJAJFINSV.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS", "HEROMOTOCO.NS", "DRREDDY.NS",
    "CIPLA.NS", "DIVISLAB.NS", "APOLLOHOSP.NS", "TECHM.NS", "NESTLEIND.NS",
    "BRITANNIA.NS", "TATACONSUM.NS", "GRASIM.NS", "INDUSINDBK.NS", "SBILIFE.NS",
    "HDFCLIFE.NS", "BPCL.NS", "SHRIRAMFIN.NS", "TRENT.NS",
]

ETF_TICKERS = [
    "NIFTYBEES.NS", "JUNIORBEES.NS", "BANKBEES.NS", "GOLDBEES.NS",
    "CPSEETF.NS", "INFRABEES.NS", "PSUBNKBEES.NS", "ITBEES.NS",
    "PHARMABEES.NS", "MON100.NS",
]


def load_data():
    close = pd.read_pickle(os.path.join(DATA_DIR, "close.pkl"))
    open_ = pd.read_pickle(os.path.join(DATA_DIR, "open.pkl"))
    high = pd.read_pickle(os.path.join(DATA_DIR, "high.pkl"))
    low = pd.read_pickle(os.path.join(DATA_DIR, "low.pkl"))
    vol = pd.read_pickle(os.path.join(DATA_DIR, "volume.pkl"))
    # Forward fill minor missing days inside valid trading spans (never backfill before listing)
    close = close.ffill(limit=5)
    open_ = open_.ffill(limit=5)
    high = high.ffill(limit=5)
    low = low.ffill(limit=5)
    return close, open_, high, low, vol


def buy_cost(value: float) -> float:
    """Exact Indian CNC delivery buy charges (Zerodha/Dhan: Rs 0 brokerage)."""
    stt = value * 0.001
    exch = value * 0.0000297
    sebi = value * 0.000001
    gst = (exch + sebi) * 0.18
    stamp = value * 0.00015
    return stt + exch + sebi + gst + stamp


def sell_cost(value: float) -> float:
    """Exact Indian CNC delivery sell charges + Rs 15.34 DP charge per sell order."""
    if value <= 0:
        return 0.0
    stt = value * 0.001
    exch = value * 0.0000297
    sebi = value * 0.000001
    gst = (exch + sebi) * 0.18
    dp = 15.34  # Rs 13 + 18% GST CDSL DP charge
    return stt + exch + sebi + gst + dp


def get_fy(dt: pd.Timestamp) -> int:
    """Indian Financial Year ending year (e.g., Apr 2023 - Mar 2024 -> FY 2024)."""
    return dt.year + 1 if dt.month >= 4 else dt.year


class IndianPortfolio:
    def __init__(self, initial_capital=200_000.0, slippage=0.001):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.slippage = slippage
        # holdings[ticker] = list of FIFO lots: [qty, buy_price_with_cost, buy_date]
        self.holdings = {}
        self.total_costs = 0.0
        self.total_taxes = 0.0
        self.total_trades = 0
        self.win_trades = 0
        self.trade_pnls = []
        # FY tax tracking
        self.fy_stcg = 0.0
        self.fy_ltcg = 0.0
        self.cf_stcl = 0.0  # carried-forward short-term capital loss
        self.cf_ltcl = 0.0  # carried-forward long-term capital loss
        self.current_fy = None

    def qty(self, ticker: str) -> int:
        return sum(lot[0] for lot in self.holdings.get(ticker, []))

    def equity(self, prices: pd.Series) -> float:
        val = self.cash
        for t, lots in self.holdings.items():
            q = sum(l[0] for l in lots)
            if q > 0 and t in prices and pd.notna(prices[t]):
                val += q * prices[t]
        return val

    def buy(self, ticker: str, target_value: float, exec_price: float, dt: pd.Timestamp):
        if pd.isna(exec_price) or exec_price <= 0 or target_value <= 0:
            return
        fill_price = exec_price * (1.0 + self.slippage)
        # Estimate max affordable integer shares
        max_val = min(target_value, self.cash * 0.998)
        qty = int(max_val // fill_price)
        if qty <= 0:
            return
        gross = qty * fill_price
        cost = buy_cost(gross)
        while qty > 0 and (gross + cost) > self.cash:
            qty -= 1
            gross = qty * fill_price
            cost = buy_cost(gross)
        if qty <= 0:
            return
        self.cash -= (gross + cost)
        self.total_costs += cost + (qty * exec_price * self.slippage)
        eff_unit_cost = (gross + cost) / qty
        self.holdings.setdefault(ticker, []).append([qty, eff_unit_cost, dt])

    def sell(self, ticker: str, qty_to_sell: int, exec_price: float, dt: pd.Timestamp):
        if ticker not in self.holdings or qty_to_sell <= 0:
            return
        if pd.isna(exec_price) or exec_price <= 0:
            return
        held = self.qty(ticker)
        qty_to_sell = min(qty_to_sell, held)
        if qty_to_sell <= 0:
            return

        fill_price = exec_price * (1.0 - self.slippage)
        gross = qty_to_sell * fill_price
        cost = sell_cost(gross)
        net_proceeds = gross - cost
        self.cash += net_proceeds
        self.total_costs += cost + (qty_to_sell * exec_price * self.slippage)

        # FIFO lot matching for STCG / LTCG
        remaining = qty_to_sell
        eff_sell_price = net_proceeds / qty_to_sell
        trade_pnl = 0.0
        new_lots = []
        for lot in self.holdings[ticker]:
            l_qty, l_cost, l_dt = lot
            if remaining <= 0:
                new_lots.append(lot)
                continue
            take = min(l_qty, remaining)
            pnl = take * (eff_sell_price - l_cost)
            trade_pnl += pnl
            if (dt - l_dt).days >= 365:
                self.fy_ltcg += pnl
            else:
                self.fy_stcg += pnl
            remaining -= take
            if l_qty > take:
                new_lots.append([l_qty - take, l_cost, l_dt])
        if new_lots:
            self.holdings[ticker] = new_lots
        else:
            del self.holdings[ticker]

        self.total_trades += 1
        if trade_pnl > 0:
            self.win_trades += 1
        self.trade_pnls.append(trade_pnl)

    def sell_all(self, ticker: str, exec_price: float, dt: pd.Timestamp):
        q = self.qty(ticker)
        if q > 0:
            self.sell(ticker, q, exec_price, dt)

    def settle_fy_tax(self, prices: pd.Series, dt: pd.Timestamp):
        """Settle Indian STCG (20%) and LTCG (12.5% > Rs 1.25L) at FY end."""
        st = self.fy_stcg - self.cf_stcl
        lt = self.fy_ltcg - self.cf_ltcl

        # Reset carry-forwards and recompute
        self.cf_stcl = 0.0
        self.cf_ltcl = 0.0

        # STCL can offset LTCG
        if st < 0 and lt > 0:
            offset = min(-st, lt)
            st += offset
            lt -= offset
        if st < 0:
            self.cf_stcl = -st
            st = 0.0
        if lt < 0:
            self.cf_ltcl = -lt
            lt = 0.0

        st_tax = st * 0.20
        lt_tax = max(0.0, lt - 125_000.0) * 0.125
        tax = st_tax + lt_tax

        self.fy_stcg = 0.0
        self.fy_ltcg = 0.0

        if tax > 0:
            self.total_taxes += tax
            if self.cash >= tax:
                self.cash -= tax
            else:
                # Raise cash pro-rata from holdings
                shortfall = tax - self.cash
                self.cash = 0.0
                tickers = list(self.holdings.keys())
                total_h_val = sum(
                    self.qty(t) * prices[t]
                    for t in tickers
                    if t in prices and pd.notna(prices[t])
                )
                if total_h_val > 0:
                    for t in tickers:
                        if shortfall <= 0:
                            break
                        p = prices.get(t, np.nan)
                        if pd.isna(p) or p <= 0:
                            continue
                        w = (self.qty(t) * p) / total_h_val
                        q_sell = min(self.qty(t), int(math.ceil((shortfall * w) / p)) + 1)
                        if q_sell > 0:
                            self.sell(t, q_sell, p, dt)
                    self.cash = max(0.0, self.cash - shortfall)

    def check_fy_rollover(self, dt: pd.Timestamp, prices: pd.Series):
        fy = get_fy(dt)
        if self.current_fy is None:
            self.current_fy = fy
        elif fy != self.current_fy:
            self.settle_fy_tax(prices, dt)
            self.current_fy = fy


def compute_metrics(name: str, eq_series: pd.Series, pf: IndianPortfolio, final_prices: pd.Series):
    # Also compute final liquidation tax (post-tax net worth if cashed out today)
    eq = eq_series.dropna()
    start_val = eq.iloc[0]
    end_val = eq.iloc[-1]
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (end_val / start_val) ** (1.0 / years) - 1.0

    # Max drawdown
    roll_max = eq.cummax()
    dd = (eq / roll_max) - 1.0
    max_dd = dd.min()

    # Daily returns -> Sharpe & Sortino (using 6.5% India risk-free rate)
    rets = eq.pct_change().dropna()
    rf_daily = 0.065 / 252.0
    excess = rets - rf_daily
    sharpe = (excess.mean() / rets.std()) * np.sqrt(252) if rets.std() > 0 else 0.0
    downside = rets[rets < 0].std()
    sortino = (excess.mean() / downside) * np.sqrt(252) if downside > 0 else 0.0
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    # Calendar year returns
    yearly = eq.resample("YE").last().pct_change()
    first_yr_ret = (eq.resample("YE").last().iloc[0] / start_val) - 1.0
    yearly.iloc[0] = first_yr_ret

    win_rate = (pf.win_trades / pf.total_trades * 100.0) if pf.total_trades > 0 else 0.0
    return {
        "name": name,
        "start_val": start_val,
        "end_val": end_val,
        "years": years,
        "cagr": cagr * 100.0,
        "max_dd": max_dd * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "trades": pf.total_trades,
        "win_rate": win_rate,
        "total_costs": pf.total_costs,
        "total_taxes": pf.total_taxes,
        "eq": eq,
        "yearly": yearly * 100.0,
    }


def run_momentum_strategy(
    name,
    close,
    open_,
    universe,
    start_date="2016-04-01",
    top_n=6,
    exit_rank=15,
    rebal_freq="ME",  # 'ME' monthly, '2W' biweekly
    use_regime_filter=True,
    defensive_ticker="GOLDBEES.NS",
    trailing_stop_pct=None,
    slippage=0.001,
    initial_capital=200_000.0,
):
    """Volatility-Adjusted Dual Momentum Strategy."""
    valid_u = [t for t in universe if t in close.columns]
    c_u = close[valid_u]

    # Precompute indicators (all strictly backward-looking)
    dma200 = c_u.rolling(200, min_periods=180).mean()
    dma50 = c_u.rolling(50, min_periods=45).mean()
    ret6m = c_u.pct_change(126, fill_method=None)
    ret12m = c_u.pct_change(252, fill_method=None)
    daily_ret = c_u.pct_change(fill_method=None)
    vol6m = daily_ret.rolling(126, min_periods=100).std() * np.sqrt(252)
    vol12m = daily_ret.rolling(252, min_periods=200).std() * np.sqrt(252)
    min_1d_20 = daily_ret.rolling(20).min()

    # Composite risk-adjusted momentum score (Sharpe-style)
    score = 0.5 * (ret6m / vol6m.replace(0, np.nan)) + 0.5 * (ret12m / vol12m.replace(0, np.nan))

    nifty = close["^NSEI"]
    nifty_dma200 = nifty.rolling(200, min_periods=180).mean()
    gold = close[defensive_ticker] if defensive_ticker in close.columns else None
    gold_dma200 = gold.rolling(200, min_periods=180).mean() if gold is not None else None

    dates = close.index[close.index >= pd.Timestamp(start_date)]
    # Determine rebalance signal dates (last trading day of each period)
    if rebal_freq == "ME":
        rebal_dates = set(close.loc[dates].resample("ME").last().index)
        # Map resample dates to actual last trading day in that month
        rebal_dates = set(
            close.loc[dates].groupby([close.loc[dates].index.year, close.loc[dates].index.month]).apply(lambda x: x.index[-1])
        )
    elif rebal_freq == "2W":
        rebal_dates = set(dates[::10])
    else:
        rebal_dates = set(dates[::21])

    pf = IndianPortfolio(initial_capital=initial_capital, slippage=slippage)
    eq_curve = {}
    pending_orders = None  # tuple: (sell_list, buy_list_weights)
    peak_prices = {}  # for trailing stop

    for i, dt in enumerate(dates):
        o_prices = open_.loc[dt]
        c_prices = close.loc[dt]

        pf.check_fy_rollover(dt, o_prices)

        # 1. Execute any pending orders at today's Open (t+1 open after signal at t close)
        if pending_orders is not None:
            sells, target_allocs = pending_orders
            for t in sells:
                pf.sell_all(t, o_prices.get(t, c_prices.get(t, np.nan)), dt)
                peak_prices.pop(t, None)
            # Rebalance/buy target allocations
            if target_allocs:
                port_val = pf.equity(o_prices)
                # First trim overweight defensive or exited tickers
                for t in list(pf.holdings.keys()):
                    if t not in target_allocs:
                        pf.sell_all(t, o_prices.get(t, c_prices.get(t, np.nan)), dt)
                        peak_prices.pop(t, None)
                # Buy underweight / new tickers
                for t, w in target_allocs.items():
                    p = o_prices.get(t, c_prices.get(t, np.nan))
                    if pd.isna(p) or p <= 0:
                        continue
                    cur_val = pf.qty(t) * p
                    tgt_val = port_val * w
                    diff = tgt_val - cur_val
                    # Only trade if difference > 5% of slot or new position
                    if cur_val == 0 and diff > 5000:
                        pf.buy(t, diff, p, dt)
                        peak_prices[t] = p
                    elif diff > tgt_val * 0.25 and diff > 5000:
                        pf.buy(t, diff, p, dt)
                    elif diff < -tgt_val * 0.30 and abs(diff) > 5000:
                        q_sell = int(abs(diff) // p)
                        if q_sell > 0:
                            pf.sell(t, q_sell, p, dt)
            pending_orders = None

        # 2. Check daily trailing stop-loss (if enabled)
        stop_sells = []
        if trailing_stop_pct is not None:
            for t in list(pf.holdings.keys()):
                if t == defensive_ticker:
                    continue
                p = c_prices.get(t, np.nan)
                if pd.notna(p):
                    peak_prices[t] = max(peak_prices.get(t, p), p)
                    if p < peak_prices[t] * (1.0 - trailing_stop_pct):
                        stop_sells.append(t)

        # 3. Record end-of-day mark-to-market equity
        eq_curve[dt] = pf.equity(c_prices)

        # 4. Generate signals at Close[dt] for execution at Open[dt+1]
        if dt in rebal_dates:
            regime_bull = True
            if use_regime_filter:
                n_val = nifty.loc[dt]
                n_ma = nifty_dma200.loc[dt]
                if pd.notna(n_val) and pd.notna(n_ma) and n_val < n_ma:
                    regime_bull = False

            if not regime_bull:
                # Defensive mode: move to Gold if Gold > 200 DMA, else Cash
                sells = [t for t in pf.holdings.keys() if t != defensive_ticker]
                target_allocs = {}
                if gold is not None and pd.notna(gold.loc[dt]) and pd.notna(gold_dma200.loc[dt]):
                    if gold.loc[dt] > gold_dma200.loc[dt]:
                        target_allocs = {defensive_ticker: 0.98}
                pending_orders = (sells, target_allocs)
            else:
                # Rank universe
                s_row = score.loc[dt].dropna()
                # Eligibility filters: above 200 DMA, above 50 DMA, positive 6M return, no >15% 1d crash recently
                elig = []
                for t in s_row.index:
                    c_v = c_u.loc[dt, t]
                    d200 = dma200.loc[dt, t]
                    d50 = dma50.loc[dt, t]
                    r6 = ret6m.loc[dt, t]
                    m1d = min_1d_20.loc[dt, t]
                    if (
                        pd.notna(c_v) and pd.notna(d200) and pd.notna(d50)
                        and c_v > d200 and c_v > d50
                        and pd.notna(r6) and r6 > 0
                        and (pd.isna(m1d) or m1d > -0.15)
                    ):
                        elig.append((t, s_row[t]))
                elig.sort(key=lambda x: x[1], reverse=True)
                rank_map = {t: idx + 1 for idx, (t, _) in enumerate(elig)}

                # Hysteresis: keep existing equity holdings if still within exit_rank & above 200 DMA
                kept = []
                sells = []
                for t in list(pf.holdings.keys()):
                    if t == defensive_ticker:
                        sells.append(t)
                        continue
                    if t in stop_sells:
                        sells.append(t)
                        continue
                    if t in rank_map and rank_map[t] <= exit_rank:
                        kept.append(t)
                    else:
                        sells.append(t)

                # Fill remaining slots from top-ranked eligible stocks
                selected = list(kept)
                for t, _ in elig:
                    if len(selected) >= top_n:
                        break
                    if t not in selected:
                        selected.append(t)

                if selected:
                    w = 0.98 / top_n  # keep unused slots in cash if fewer than top_n qualify
                    target_allocs = {t: w for t in selected}
                    # Park unused slots in gold if gold > 200 DMA
                    unused_w = 0.98 - w * len(selected)
                    if unused_w > 0.15 and gold is not None and pd.notna(gold.loc[dt]) and pd.notna(gold_dma200.loc[dt]):
                        if gold.loc[dt] > gold_dma200.loc[dt]:
                            target_allocs[defensive_ticker] = unused_w
                else:
                    target_allocs = {}
                    if gold is not None and pd.notna(gold.loc[dt]) and pd.notna(gold_dma200.loc[dt]):
                        if gold.loc[dt] > gold_dma200.loc[dt]:
                            target_allocs = {defensive_ticker: 0.98}

                pending_orders = (sells, target_allocs)
        elif stop_sells:
            # Mid-month stop-loss exit only
            pending_orders = (stop_sells, None)

    # Settle final FY tax on realized gains
    pf.settle_fy_tax(close.loc[dates[-1]], dates[-1])
    eq_series = pd.Series(eq_curve)
    eq_series.iloc[-1] = pf.equity(close.loc[dates[-1]])
    return compute_metrics(name, eq_series, pf, close.loc[dates[-1]])


def run_pullback_strategy(
    name,
    close,
    open_,
    universe,
    start_date="2016-04-01",
    max_positions=5,
    slippage=0.001,
    initial_capital=200_000.0,
):
    """Systematic Mean-Reversion Pullback in Uptrend (Daily Swing Bot)."""
    valid_u = [t for t in universe if t in close.columns]
    c_u = close[valid_u]

    dma200 = c_u.rolling(200, min_periods=180).mean()
    ema10 = c_u.ewm(span=10, adjust=False).mean()
    ret6m = c_u.pct_change(126, fill_method=None)

    # 3-day RSI
    delta = c_u.diff()
    gain = delta.clip(lower=0).rolling(3).mean()
    loss = (-delta.clip(upper=0)).rolling(3).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi3 = 100.0 - (100.0 / (1.0 + rs))

    nifty = close["^NSEI"]
    nifty_dma200 = nifty.rolling(200, min_periods=180).mean()

    dates = close.index[close.index >= pd.Timestamp(start_date)]
    pf = IndianPortfolio(initial_capital=initial_capital, slippage=slippage)
    eq_curve = {}
    entry_info = {}  # ticker -> (entry_price, days_held)
    pending_sells = []
    pending_buys = []

    for dt in dates:
        o_prices = open_.loc[dt]
        c_prices = close.loc[dt]
        pf.check_fy_rollover(dt, o_prices)

        # Execute pending sells & buys at Open
        for t in pending_sells:
            pf.sell_all(t, o_prices.get(t, c_prices.get(t, np.nan)), dt)
            entry_info.pop(t, None)
        if pending_buys:
            port_val = pf.equity(o_prices)
            slot_val = (port_val * 0.98) / max_positions
            for t in pending_buys:
                if len(pf.holdings) >= max_positions:
                    break
                p = o_prices.get(t, c_prices.get(t, np.nan))
                if pd.notna(p) and p > 0:
                    pf.buy(t, slot_val, p, dt)
                    if pf.qty(t) > 0:
                        entry_info[t] = [p, 0]

        pending_sells = []
        pending_buys = []

        eq_curve[dt] = pf.equity(c_prices)

        # Evaluate exits at Close
        for t in list(pf.holdings.keys()):
            if t not in entry_info:
                continue
            entry_info[t][1] += 1
            ep, days = entry_info[t]
            cp = c_prices.get(t, np.nan)
            e10 = ema10.loc[dt, t]
            if pd.isna(cp):
                continue
            # Exit on bounce above 10 EMA, -8% stop, or 15 trading day time stop
            if (pd.notna(e10) and cp > e10) or (cp < ep * 0.92) or (days >= 15):
                pending_sells.append(t)

        # Evaluate new entries if slots free & Nifty > 200 DMA
        open_slots = max_positions - (len(pf.holdings) - len(pending_sells))
        if open_slots > 0 and pd.notna(nifty.loc[dt]) and pd.notna(nifty_dma200.loc[dt]):
            if nifty.loc[dt] > nifty_dma200.loc[dt]:
                r6 = ret6m.loc[dt].dropna()
                top30 = set(r6.nlargest(30).index)
                cands = []
                for t in top30:
                    if t in pf.holdings:
                        continue
                    cp = c_u.loc[dt, t]
                    d200 = dma200.loc[dt, t]
                    rv = rsi3.loc[dt, t]
                    if pd.notna(cp) and pd.notna(d200) and pd.notna(rv) and cp > d200 and rv < 25:
                        cands.append((t, rv))
                cands.sort(key=lambda x: x[1])  # most oversold first
                pending_buys = [t for t, _ in cands[:open_slots]]

    pf.settle_fy_tax(close.loc[dates[-1]], dates[-1])
    eq_series = pd.Series(eq_curve)
    eq_series.iloc[-1] = pf.equity(close.loc[dates[-1]])
    return compute_metrics(name, eq_series, pf, close.loc[dates[-1]])


def run_benchmark(close, start_date="2016-04-01", initial_capital=200_000.0):
    s = close["^NSEI"].loc[close.index >= pd.Timestamp(start_date)].dropna()
    eq = initial_capital * (s / s.iloc[0])
    # Deduct 12.5% LTCG above 1.25L at end for apples-to-apples post-tax comparison
    gain = eq.iloc[-1] - initial_capital
    tax = max(0.0, gain - 125_000.0) * 0.125
    eq_post = eq.copy()
    eq_post.iloc[-1] -= tax
    pf = IndianPortfolio(initial_capital=initial_capital)
    pf.total_taxes = tax
    pf.total_trades = 1
    pf.win_trades = 1
    return compute_metrics("Benchmark: Nifty 50 (Buy & Hold)", eq_post, pf, close.loc[s.index[-1]])


def main():
    close, open_, high, low, vol = load_data()
    all_equities = [c for c in close.columns if c not in ETF_TICKERS and c not in ["^NSEI", "LIQUIDBEES.NS"]]
    print(f"Loaded {len(all_equities)} equities, {len([t for t in ETF_TICKERS if t in close.columns])} ETFs.")
    print("Backtest Period: 2016-04-01 to", close.index[-1].date(), "| Starting Capital: Rs 2,00,000\n")

    results = []
    results.append(run_benchmark(close))

    # Strategy 1: Dual Momentum - Broad NSE 150 (Monthly, Top 6, Hysteresis 15)
    results.append(run_momentum_strategy(
        "1. Dual Momentum (NSE 150, Top 6, Monthly)",
        close, open_, all_equities, top_n=6, exit_rank=15, rebal_freq="ME",
        use_regime_filter=True, defensive_ticker="GOLDBEES.NS", slippage=0.001
    ))

    # Strategy 2: Large-Cap Only Dual Momentum (Nifty 50 only - Low Survivorship Bias)
    results.append(run_momentum_strategy(
        "2. Dual Momentum (Nifty 50 Only, Top 6, Monthly)",
        close, open_, NIFTY50_TICKERS, top_n=6, exit_rank=12, rebal_freq="ME",
        use_regime_filter=True, defensive_ticker="GOLDBEES.NS", slippage=0.001
    ))

    # Strategy 3: Concentrated Bi-Weekly Momentum + 12% Trailing Stop
    results.append(run_momentum_strategy(
        "3. Active Momentum + 12% TSL (NSE 150, Top 5, 2W)",
        close, open_, all_equities, top_n=5, exit_rank=12, rebal_freq="2W",
        use_regime_filter=True, defensive_ticker="GOLDBEES.NS", trailing_stop_pct=0.12, slippage=0.001
    ))

    # Strategy 4: Pure ETF Momentum Rotation (Zero Single-Stock Risk)
    results.append(run_momentum_strategy(
        "4. Pure NSE ETF Rotation (Top 3, Monthly)",
        close, open_, ETF_TICKERS, top_n=3, exit_rank=5, rebal_freq="ME",
        use_regime_filter=True, defensive_ticker="GOLDBEES.NS", slippage=0.001
    ))

    # Strategy 5: Daily Trend-Pullback Mean Reversion Swing Bot
    results.append(run_pullback_strategy(
        "5. Trend Pullback RSI(3) Swing Bot (Daily)",
        close, open_, all_equities, max_positions=5, slippage=0.001
    ))

    # Print comparison table
    header = f"{'Strategy':<50} | {'Post-Tax CAGR':>13} | {'Final Value':>12} | {'Max DD':>8} | {'Sharpe':>6} | {'Calmar':>6} | {'Trades':>6} | {'Costs+Tax':>11}"
    print(header)
    print("-" * len(header))
    for r in results:
        ct = r["total_costs"] + r["total_taxes"]
        print(
            f"{r['name']:<50} | {r['cagr']:>12.2f}% | Rs{r['end_val']:>9,.0f} | "
            f"{r['max_dd']:>7.2f}% | {r['sharpe']:>6.2f} | {r['calmar']:>6.2f} | "
            f"{r['trades']:>6d} | Rs{ct:>8,.0f}"
        )

    print("\n--- Calendar Year Post-Tax Returns (%) ---")
    yr_df = pd.DataFrame({r["name"].split(".")[0]: r["yearly"] for r in results})
    yr_df.index = yr_df.index.year
    print(yr_df.round(1).to_string())

    # Save equity curves for plotting & further stress testing
    eq_df = pd.DataFrame({r["name"]: r["eq"] for r in results})
    eq_df.to_pickle(os.path.join(DATA_DIR, "equity_curves.pkl"))


if __name__ == "__main__":
    main()
