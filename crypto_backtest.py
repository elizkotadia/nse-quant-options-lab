"""
Programmatic Crypto Futures Backtest for Indian Traders (Starting Capital: Rs 2,00,000)
Models FIU-Registered INR-Settled Crypto Futures (e.g., Delta Exchange India / CoinDCX Futures):
  - Fees: 0.05% taker fee + 0.05% slippage = 0.10%/leg (+ realistic 10% p.a. annualized funding drag on longs)
  - Tax Model A (INR-Settled Futures Business Income): 30% on net FY profits with loss carry-forward, 0% TDS
  - Tax Model B (Spot VDA Section 115BBH): 31.2% on EVERY winning trade with ZERO loss set-off + 1% TDS per sell!
  - Strict In-Sample (2018-2022) vs Blind Out-of-Sample (2022-2026) Split!
"""
import os
import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "USDINR=X"]


def backtest_crypto_trend(c_inr: pd.DataFrame, assets: list, mode="long_only", leverage=1.0, fast=20, slow=50, tax_regime="futures_30", start="2018-04-01", end="2026-12-31"):
    cu = c_inr[assets].ffill()
    ema_f = cu.ewm(span=fast, adjust=False).mean()
    ema_s = cu.ewm(span=slow, adjust=False).mean()
    dma200 = cu.rolling(200, min_periods=120).mean()
    hi20 = cu.rolling(20).max().shift(1)
    lo10 = cu.rolling(10).min().shift(1)
    vol20 = cu.pct_change(fill_method=None).rolling(20).std() * np.sqrt(365)

    mask = (cu.index >= pd.Timestamp(start)) & (cu.index <= pd.Timestamp(end))
    dates = cu.index[mask]

    eq = 200_000.0
    pos = {a: 0.0 for a in assets}  # signed INR notional
    entry_px = {a: 0.0 for a in assets}
    fy_pnl = 0.0
    cf_loss = 0.0
    vda_tax_due = 0.0
    cur_fy = dates[0].year + 1 if dates[0].month >= 4 else dates[0].year
    tot_costs = 0.0
    tot_tax = 0.0
    trades = 0
    wins = 0
    eq_curve = {}

    for i, dt in enumerate(dates):
        fy = dt.year + 1 if dt.month >= 4 else dt.year
        if fy != cur_fy:
            if tax_regime == "futures_30":
                net = fy_pnl - cf_loss
                if net > 0:
                    tax = net * 0.30
                    eq -= tax
                    tot_tax += tax
                    cf_loss = 0.0
                else:
                    cf_loss = -net
                fy_pnl = 0.0
            else:
                eq -= vda_tax_due
                tot_tax += vda_tax_due
                vda_tax_due = 0.0
            cur_fy = fy

        # Daily MTM + funding drag (~10% p.a. on long futures, +5% earned on shorts)
        if i > 0:
            prev_dt = dates[i - 1]
            for a in assets:
                if pos[a] != 0:
                    p0, p1 = cu.loc[prev_dt, a], cu.loc[dt, a]
                    if pd.notna(p0) and pd.notna(p1) and p0 > 0:
                        ret = (p1 / p0) - 1.0
                        funding = -(abs(pos[a]) * 0.10 / 365.0) if pos[a] > 0 else (abs(pos[a]) * 0.05 / 365.0)
                        pnl = pos[a] * ret + funding
                        eq += pnl
                        fy_pnl += pnl

        if eq < 15_000:
            eq_curve[dt] = max(1.0, eq)
            continue

        # Evaluate trend signals
        active_assets = [a for a in assets if pd.notna(cu.loc[dt, a]) and pd.notna(ema_s.loc[dt, a])]
        n_act = max(1, len(active_assets))

        for a in active_assets:
            cp = cu.loc[dt, a]
            ef, es = ema_f.loc[dt, a], ema_s.loc[dt, a]
            d200 = dma200.loc[dt, a]
            old_dir = 1 if pos[a] > 0 else (-1 if pos[a] < 0 else 0)
            new_dir = old_dir

            if mode == "long_only":
                new_dir = 1 if (ef > es and (pd.isna(d200) or cp > d200)) else 0
            elif mode == "long_short":
                if ef > es:
                    new_dir = 1
                elif ef < es and pd.notna(d200) and cp < d200:
                    new_dir = -1
                else:
                    new_dir = 0
            elif mode == "donchian_long":
                if old_dir == 0 and pd.notna(hi20.loc[dt, a]) and cp > hi20.loc[dt, a] and (pd.isna(d200) or cp > d200):
                    new_dir = 1
                elif old_dir == 1 and pd.notna(lo10.loc[dt, a]) and cp < lo10.loc[dt, a]:
                    new_dir = 0

            if new_dir != old_dir:
                if old_dir != 0:
                    notional = abs(pos[a])
                    fee_rate = 0.0010 if tax_regime == "futures_30" else 0.0120  # 1% TDS + 0.2% spot fee/slip
                    cost = notional * fee_rate
                    eq -= cost
                    fy_pnl -= cost
                    tot_costs += cost
                    trades += 1
                    tr_ret = ((cp / entry_px[a]) - 1.0) * old_dir
                    tr_pnl = notional * tr_ret - cost
                    if tr_pnl > 0:
                        wins += 1
                        if tax_regime == "spot_vda":
                            vda_tax_due += tr_pnl * 0.312  # 31.2% on EVERY winning trade, ZERO loss set-off!
                    pos[a] = 0.0
                if new_dir != 0:
                    slot = (eq * leverage) / n_act
                    # Vol-cap so wild altcoins don't blow up account
                    v = vol20.loc[dt, a]
                    if pd.notna(v) and v > 0.20:
                        slot = min(slot, (eq * 0.35 * leverage) / v)
                    cost = slot * (0.0010 if tax_regime == "futures_30" else 0.0020)
                    eq -= cost
                    fy_pnl -= cost
                    tot_costs += cost
                    pos[a] = new_dir * slot
                    entry_px[a] = cp

        eq_curve[dt] = max(1.0, eq)

    # Final FY settlement
    if tax_regime == "futures_30":
        net = fy_pnl - cf_loss
        if net > 0:
            eq -= net * 0.30
            tot_tax += net * 0.30
    else:
        eq -= vda_tax_due
        tot_tax += vda_tax_due

    s = pd.Series(eq_curve)
    s.iloc[-1] = max(1.0, eq)
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = ((s.iloc[-1] / 200_000.0) ** (1.0 / yrs) - 1.0) * 100.0
    dd = ((s / s.cummax()) - 1.0).min() * 100.0
    rets = s.pct_change().dropna()
    sh = ((rets.mean() - 0.065 / 365) / rets.std()) * np.sqrt(365) if rets.std() > 0 else 0.0
    wr = (wins / trades * 100.0) if trades else 0.0
    return cagr, dd, sh, wr, trades, s.iloc[-1], tot_costs + tot_tax


def main():
    print("Downloading 2017-2026 Crypto + USDINR data...")
    df = yf.download(TICKERS, start="2017-01-01", auto_adjust=True, progress=False)["Close"].ffill(limit=5)
    fx = df["USDINR=X"].ffill()
    assets = ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD"]
    c_inr = df[assets].multiply(fx, axis=0)
    print(f"Data range: {c_inr.index.min().date()} to {c_inr.index.max().date()} ({len(c_inr)} days)\n")

    hdr = f"{'Crypto Strategy (Rs 2L Start, INR-Converted)':<50} | {'Full CAGR':>9} | {'IS 18-22':>8} | {'OOS 22-26':>9} | {'Max DD':>7} | {'Sharpe':>6} | {'Final Value':>12}"
    print(hdr)
    print("-" * len(hdr))

    configs = [
        ("1. Spot Crypto Trend (VDA 31.2% No-Offset + 1% TDS)", dict(mode="long_only", leverage=1.0, tax_regime="spot_vda")),
        ("2. INR Futures Long-Only EMA 20/50 (1.0x, 30% Tax)", dict(mode="long_only", leverage=1.0, tax_regime="futures_30")),
        ("3. INR Futures Long/Short EMA 20/50 (1.0x, 30% Tax)", dict(mode="long_short", leverage=1.0, tax_regime="futures_30")),
        ("4. INR Futures Donchian 20/10 Long (1.0x, 30% Tax)", dict(mode="donchian_long", leverage=1.0, tax_regime="futures_30")),
        ("5. INR Futures Long-Only EMA 20/50 (1.5x, 30% Tax)", dict(mode="long_only", leverage=1.5, tax_regime="futures_30")),
        ("6. BTC+ETH Only Futures Donchian 20/10 (1.5x)", dict(mode="donchian_long", leverage=1.5, tax_regime="futures_30", sub=["BTC-USD", "ETH-USD"])),
    ]
    for name, kw in configs:
        sub = kw.pop("sub", assets)
        f = backtest_crypto_trend(c_inr, sub, start="2018-04-01", end="2026-12-31", **kw)
        p1 = backtest_crypto_trend(c_inr, sub, start="2018-04-01", end="2022-06-30", **kw)
        p2 = backtest_crypto_trend(c_inr, sub, start="2022-07-01", end="2026-12-31", **kw)
        print(f"{name:<50} | {f[0]:>8.2f}% | {p1[0]:>7.2f}% | {p2[0]:>8.2f}% | {f[1]:>6.1f}% | {f[2]:>6.2f} | Rs{f[5]:>9,.0f}")


if __name__ == "__main__":
    main()
