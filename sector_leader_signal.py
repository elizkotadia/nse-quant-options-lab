"""
T2 Sector-Leader Top-8 Monthly (Zero Gold) — standalone signal module.

Mirrors the validated backtest ("T2 Sector 8 mo (no gold)" in equity_diamonds_v3.py):
  * Sector score = equal-weight mean of 0.5*3m + 0.5*6m return over liquid members (>= 3 members).
    NOTE: no 5-day skip here. Skipping 5 days on the sector score cut blind OOS CAGR from
    25.99% to 17.83% in the same engine.
  * Top-3 sectors. Liquid = 20d median rupee volume >= Rs 5 Cr.
  * Stocks ranked by volatility-adjusted 6m + 12m momentum, both skipping 5 days.
  * Top-8, max 3 per sector, 12.5% each, keep a holding while rank <= 16.
  * Nifty 50 <= 200-DMA -> 100% LIQUIDBEES. No gold anywhere.

Usage: python sector_leader_signal.py   (writes docs/sector_leader_picks.json, embeds into data.json)
"""
import json
import math
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
DOCS_DIR = os.path.join(ROOT_DIR, "docs")
PICKS_JSON = os.path.join(DOCS_DIR, "sector_leader_picks.json")

STRATEGY = "T2 Sector-Leader Top-8 Monthly (Zero Gold)"
TOP_N, EXIT_RANK, SECTOR_CAP, TOP_SECTORS = 8, 16, 3, 3
MIN_TURNOVER = 5e7
MIN_LIQUID_STOCKS = 100  # fewer than this means the download is broken
CAPITALS = (300_000, 200_000)
LIQUID_SYM = "LIQUIDBEES"
DEMERGERS = {"VEDL.NS": "2026-04-30", "SKFINDIA.NS": "2025-10-15"}
IST = timezone(timedelta(hours=5, minutes=30))

SECTORS = {
    "Banking/Finance": """ABCAPITAL AXISBANK BAJAJFINSV BAJFINANCE BANDHANBNK BANKBARODA CANBK CHOLAFIN
        FEDERALBNK HDFCBANK HDFCLIFE ICICIBANK IDFCFIRSTB INDUSINDBK KOTAKBANK LICHSGFIN M&MFIN MANAPPURAM
        MUTHOOTFIN PFC PNB RBLBANK RECLTD SBILIFE SBIN SHRIRAMFIN YESBANK ANGELONE BSE CAMS CANFINHOME CDSL
        CREDITACC CUB EQUITASBNK HUDCO IEX IRFC J&KBANK KARURVYSYA KFINTECH MCX PNBHOUSING POONAWALLA
        SOUTHBANK SUNDARMFIN UJJIVANSFB""",
    "IT": """COFORGE HCLTECH INFY LTTS MPHASIS OFSS PERSISTENT TCS TECHM WIPRO AFFLE BSOFT CYIENT INTELLECT
        KPITTECH NEWGEN SONATSOFTW TANLA TATAELXSI ZENSARTECH""",
    "Auto": """ASHOKLEY BAJAJ-AUTO BHARATFORG BOSCHLTD EICHERMOT ESCORTS EXIDEIND HEROMOTOCO M&M MARUTI
        MOTHERSON TVSMOTOR CRAFTSMAN ENDURANCE SONACOMS STERTOOLS UNOMINDA""",
    "Pharma/Healthcare": """ALKEM APOLLOHOSP AUROPHARMA BIOCON CIPLA DIVISLAB DRREDDY LAURUSLABS LUPIN
        MAXHEALTH SUNPHARMA TORNTPHARM AJANTPHARM APLLTD FORTIS GLENMARK GRANULES IPCALAB KIMS LALPATHLAB
        METROPOLIS NATCOPHARM NH SYNGENE""",
    "Energy/Power": """BPCL GAIL HINDPETRO IOC NHPC NTPC ONGC PETRONET POWERGRID RELIANCE TATAPOWER
        TORNTPOWER ADANIENT CESC INOXWIND JPPOWER JSWENERGY NLCINDIA RELINFRA RPOWER SJVN SUZLON""",
    "Metals/Mining": """APLAPOLLO COALINDIA HINDALCO JINDALSTEL JSWSTEEL NATIONALUM NMDC SAIL TATASTEEL
        VEDL RATNAMANI""",
    "CapGoods/Defence/Infra": """ABB ADANIPORTS BEL BHEL CGPOWER CONCOR CUMMINSIND HAL LT POLYCAB SIEMENS
        SKFINDIA SOLARINDS THERMAX TIMKEN AIAENG APARINDS BDL CARBORUNIV COCHINSHIP ELGIEQUIP ENGINERSIN
        GRINDWELL GRSE IRCON JWL KEC KEI KNRCON KPIL MAZDOCK NBCC NCC PNCINFRA RITES RVNL SCHAEFFLER TIINDIA
        TITAGARH TRITURBINE""",
    "FMCG/Consumer": """ASIANPAINT BATAINDIA BLUESTARCO BRITANNIA COLPAL CROMPTON DABUR DIXON GODREJCP
        HAVELLS HINDUNILVR INDHOTEL INDIGO IRCTC ITC JUBLFOOD MARICO NESTLEIND PAGEIND TATACONSUM TITAN TRENT
        UBL UNITDSPR VBL VOLTAS WHIRLPOOL CERA KAJARIACER KALYANKJIL LUXIND METROBRAND PCJEWELLER RADICO
        RELAXO SAFARI TRIDENT VAIBHAVGBL VGUARD VIPIND CENTURYPLY""",
    "Chemicals/Materials": """AARTIIND ACC AMBUJACEM ASTRAL DALBHARAT DEEPAKNTR GRASIM NAVINFLUOR PIDILITIND
        PIIND RAMCOCEM SHREECEM SRF SUPREMEIND ULTRACEMCO ALOKINDS ATUL CHAMBLFERT CLEAN COROMANDEL
        DEEPAKFERT FACT FINEORG FLUOROCHEM GNFC RCF SUMICHEM VINATIORGA""",
    "Telecom/Media/Realty": """BHARTIARTL DLF GODREJPROP IDEA INDUSTOWER OBEROIRLTY PHOENIXLTD PRESTIGE ZEEL
        BRIGADE HFCL NAUKRI INDIAMART ROUTE SOBHA SUNTECK TTML DELTACORP""",
}
SECTOR_OF = {f"{t}.NS": s for s, names in SECTORS.items() for t in names.split()}


def _repair(c, v, o):
    """Same data repairs as the backtest loader: x10/x100 glitches, lone bad prints, demergers."""
    for t in c.columns:
        s = c[t].to_numpy().copy()
        i = 1
        while i < len(s):
            for k in (100.0, 10.0):
                if s[i - 1] > 0 and s[i] > 0 and 0.8 < s[i] * k / s[i - 1] < 1.25:
                    j = i
                    while j < len(s) and 0.8 < s[j] * k / s[i - 1] < 1.25:
                        j += 1
                    if j - i <= 3 and j < len(s):
                        s[i:j] *= k
                        i = j
                    break
            i += 1
        c[t] = s
    prev, nxt = c.shift(1), c.shift(-1)
    bad = ((c / prev - 1).abs() > 0.40) & ((nxt / prev - 1).abs() < 0.10)
    c, v = c.mask(bad), v.mask(bad)
    for t, d in DEMERGERS.items():
        d = pd.Timestamp(d)
        if t not in c or d not in c.index:
            continue
        i = c.index.get_loc(d)
        if i == 0:
            continue
        ratio = o[t].iloc[i] / c[t].iloc[i - 1]
        if pd.notna(ratio):
            c.iloc[:i, c.columns.get_loc(t)] *= ratio
    return c, v


def _clean(close, volume, opens):
    cols = [t for t in list(SECTOR_OF) + [f"{LIQUID_SYM}.NS", "^NSEI"] if t in close.columns]
    c = close[cols].astype(float)
    v = volume.reindex(columns=cols).astype(float)
    o = opens.reindex(columns=cols).astype(float)
    nifty = c["^NSEI"].dropna()
    keep = c.drop(columns="^NSEI").notna().sum(axis=1) >= 50
    c, v = _repair(c.loc[keep].copy(), v.loc[keep].copy(), o.reindex(c.index[keep]))
    c["^NSEI"] = nifty.reindex(c.index.union(nifty.index)).ffill().reindex(c.index)
    return c, v


def load_pickle_frames():
    close = pd.read_pickle(os.path.join(DATA_DIR, "close_250.pkl"))
    volume = pd.read_pickle(os.path.join(DATA_DIR, "volume_250.pkl"))
    opens = pd.read_pickle(os.path.join(DATA_DIR, "open_250.pkl"))
    return _clean(close, volume, opens)


def load_frames():
    """Fresh yfinance download, falling back to the local pickles. Drops an unfinished session."""
    try:
        import yfinance as yf

        tickers = sorted(SECTOR_OF) + [f"{LIQUID_SYM}.NS", "^NSEI"]
        df = yf.download(tickers, period="3y", auto_adjust=True, progress=False, threads=True)
        close, volume, opens = df["Close"].dropna(how="all"), df["Volume"], df["Open"]
        close.index = pd.DatetimeIndex(close.index).tz_localize(None)
        volume.index = pd.DatetimeIndex(volume.index).tz_localize(None)
        opens.index = pd.DatetimeIndex(opens.index).tz_localize(None)
        now = datetime.now(IST)
        if (now.hour, now.minute) < (15, 45):
            close = close[close.index < pd.Timestamp(now.date())]
        stocks = close.drop(columns="^NSEI")
        if len(close) < 300 or stocks.iloc[-1].notna().sum() < 0.8 * len(SECTOR_OF):
            raise RuntimeError(f"incomplete download ({stocks.iloc[-1].notna().sum()} names on last bar)")
        c, v = _clean(close, volume.reindex(close.index), opens.reindex(close.index))
        return c, v, "yfinance"
    except Exception as e:
        print(f"yfinance unavailable ({e}) — falling back to data/close_250.pkl")
        c, v = load_pickle_frames()
        return c, v, "data/close_250.pkl"


def compute_signal(close, volume, as_of=None):
    """Rank using rows <= as_of only. Returns sectors, regime, ordered candidates and prices."""
    if as_of is not None:
        close, volume = close.loc[:as_of], volume.loc[:as_of]
    cf = close.ffill()
    nifty = cf["^NSEI"]
    nifty_now = float(nifty.iloc[-1])
    nifty_200 = float(nifty.rolling(200, min_periods=200).mean().iloc[-1])
    if math.isnan(nifty_200):
        raise RuntimeError("need 200 Nifty closes for the regime filter")

    stocks = [t for t in close.columns if t in SECTOR_OF]
    c, s = close[stocks], cf[stocks]
    turnover = (c * volume[stocks]).rolling(20, min_periods=15).median().iloc[-1]
    liquid = (turnover >= MIN_TURNOVER) & c.iloc[-1].notna()
    if int(liquid.sum()) < MIN_LIQUID_STOCKS:
        raise RuntimeError(f"only {int(liquid.sum())} liquid stocks — data looks broken")

    sec_ret = 0.5 * (s.iloc[-1] / s.iloc[-64] - 1) + 0.5 * (s.iloc[-1] / s.iloc[-127] - 1)
    scores = {}
    for name in SECTORS:
        members = [t for t in stocks if SECTOR_OF[t] == name and liquid[t] and pd.notna(sec_ret[t])]
        if len(members) >= 3:
            scores[name] = float(sec_ret[members].mean())
    leaders = sorted(scores, key=lambda k: -scores[k])[:TOP_SECTORS]

    vol = s.pct_change(fill_method=None).rolling(126, min_periods=100).std().iloc[-1] * math.sqrt(252)
    r6 = s.iloc[-6] / s.iloc[-132] - 1
    r12 = s.iloc[-6] / s.iloc[-253] - 1
    mom = 0.5 * r6 / vol + 0.5 * r12 / vol
    pool = [t for t in stocks if liquid[t] and SECTOR_OF[t] in leaders and pd.notna(mom[t])]
    pool.sort(key=lambda t: -mom[t])

    prices = {t.replace(".NS", ""): float(cf[t].iloc[-1]) for t in close.columns
              if t != "^NSEI" and pd.notna(cf[t].iloc[-1])}
    return {
        "as_of": str(close.index[-1].date()),
        "regime": {"nifty": round(nifty_now, 1), "nifty_200": round(nifty_200, 1),
                   "bull": bool(nifty_now > nifty_200)},
        "leaders": [{"sector": k, "score_pct": round(scores[k] * 100, 1)} for k in leaders],
        "ranked": [{"rank": i + 1, "ticker": t.replace(".NS", ""), "sector": SECTOR_OF[t],
                    "ret6m": round(float(r6[t]) * 100, 1), "mom_score": round(float(mom[t]), 3)}
                   for i, t in enumerate(pool)],
        "prices": prices,
    }


def select_entries(ranked, kept, top_n=TOP_N, cap=SECTOR_CAP):
    """New buys, best rank first, honouring the per-sector cap across kept + new names."""
    held = {}
    for t in kept:
        sec = SECTOR_OF.get(f"{t}.NS")
        held[sec] = held.get(sec, 0) + 1
    picks = []
    for r in ranked:
        if len(picks) >= top_n - len(kept):
            break
        if r["ticker"] in kept or held.get(r["sector"], 0) >= cap:
            continue
        held[r["sector"]] = held.get(r["sector"], 0) + 1
        picks.append(r)
    return picks


def build_payload(close, volume, source, today=None):
    today = today or datetime.now(IST).date()
    month_start = pd.Timestamp(today.replace(day=1))
    # Days 1-7 are the rebalance window: rank on the previous month-end close, as backtested.
    as_of = close.index[close.index < month_start][-1] if today.day <= 7 else None
    sig = compute_signal(close, volume, as_of)
    ltp = close.ffill().iloc[-1]
    price_date = str(close.index[-1].date())

    if sig["regime"]["bull"]:
        targets = select_entries(sig["ranked"], [])
        weight = 1.0 / TOP_N
    else:
        targets = [{"rank": 0, "ticker": LIQUID_SYM, "sector": "Liquid (bear shield)",
                    "ret6m": None, "mom_score": None}]
        weight = 1.0
    picks = []
    for p in targets:
        px = float(ltp[f"{p['ticker']}.NS"])
        row = dict(p, price=round(px, 2), weight=weight)
        for cap in CAPITALS:
            qty = int((cap * weight) // px)
            row[f"qty_{cap // 1000}k"] = qty
            row[f"amt_{cap // 1000}k"] = round(qty * px, 2)
        picks.append(row)

    chosen = {p["ticker"] for p in picks}
    return {
        "strategy": STRATEGY,
        "generated_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
        "as_of": sig["as_of"],
        "price_date": price_date,
        "data_source": source,
        "rebalance_signal": as_of is not None,
        "default_capital": CAPITALS[0],
        "top_n": TOP_N,
        "exit_rank": EXIT_RANK,
        "regime": sig["regime"],
        "leaders": sig["leaders"],
        "picks": picks,
        "buffer": [r for r in sig["ranked"][:EXIT_RANK] if r["ticker"] not in chosen],
    }


def embed_in_dashboard(payload):
    """Write the picks file and add live.sector_leader to data.json / data.js (other keys untouched)."""
    with open(PICKS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    data_path = os.path.join(DOCS_DIR, "data.json")
    if not os.path.exists(data_path):
        return
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("live", {})["sector_leader"] = payload
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    with open(os.path.join(DOCS_DIR, "data.js"), "w", encoding="utf-8") as f:
        f.write("window.__PRELOADED_DATA__ = ")
        json.dump(data, f)
        f.write(";\n")


def main():
    close, volume, source = load_frames()
    p = build_payload(close, volume, source)
    embed_in_dashboard(p)
    r = p["regime"]
    print(f"\n{p['strategy']}\nSignal close {p['as_of']} | prices {p['price_date']} | source {p['data_source']}")
    print(f"Nifty {r['nifty']} vs 200-DMA {r['nifty_200']} -> {'BULL' if r['bull'] else 'BEAR (LIQUIDBEES)'}")
    print("Top-3 sectors: " + ", ".join(f"{x['sector']} ({x['score_pct']:+.1f}%)" for x in p["leaders"]))
    print(f"\n{'Rank':>4} {'Symbol':<12} {'Sector':<24} {'6m%':>7} {'LTP':>10} {'Qty3L':>6} {'Amt3L':>9} {'Qty2L':>6} {'Amt2L':>9}")
    for x in p["picks"]:
        r6 = "-" if x["ret6m"] is None else f"{x['ret6m']:+.1f}"
        print(f"{x['rank']:>4} {x['ticker']:<12} {x['sector']:<24} {r6:>7} {x['price']:>10,.2f} "
              f"{x['qty_300k']:>6} {x['amt_300k']:>9,.0f} {x['qty_200k']:>6} {x['amt_200k']:>9,.0f}")
    for cap in CAPITALS:
        key = f"amt_{cap // 1000}k"
        print(f"Rs {cap:,}: invested {sum(x[key] for x in p['picks']):,.0f}")
    print(f"Saved {PICKS_JSON}")


if __name__ == "__main__":
    main()
