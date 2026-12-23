"""
fetch_nse_option_chain.py
-------------------------
Downloads 5 FULL YEARS (2022-01-01 to latest) of OFFICIAL NSE F&O Bhavcopy
archives directly from nsearchives.nseindia.com (both Legacy 2022-Jul 2024
and UDiFF Jul 2024-Dec 2026 formats).

Extracts every NIFTY and BANKNIFTY Option & Future contract (all weekly &
monthly expiries, all strikes) with exact OHLC, Close, Settlement, Underlying
Spot, Open Interest (OI), Change in OI, Volume, and Lot Size.

Saves compact DataFrame to: data/nse_fo_2022_2026.pkl
"""

import os
import time
import zipfile
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_PKL = os.path.join(DATA_DIR, "nse_fo_2022_2026.pkl")
CACHE_DIR = os.path.join(DATA_DIR, "fo_daily_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
}

UDIFF_START = pd.Timestamp("2024-07-08")


def make_session():
    s = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    s.mount("https://", adapter)
    s.headers.update(HEADERS)
    return s


def parse_udiff(raw_bytes, dt_ts):
    with zipfile.ZipFile(BytesIO(raw_bytes)) as z:
        fname = z.namelist()[0]
        usecols = [
            "FinInstrmTp", "TckrSymb", "XpryDt", "StrkPric", "OptnTp",
            "OpnPric", "HghPric", "LwPric", "ClsPric", "SttlmPric",
            "UndrlygPric", "OpnIntrst", "ChngInOpnIntrst", "TtlTradgVol",
            "NewBrdLotQty",
        ]
        df = pd.read_csv(z.open(fname), usecols=lambda c: c in usecols, low_memory=False)
    df = df[
        df["TckrSymb"].isin(["NIFTY", "BANKNIFTY"])
        & df["FinInstrmTp"].isin(["IDO", "IDF"])
    ].copy()
    if df.empty:
        return None
    out = pd.DataFrame({
        "date": dt_ts,
        "symbol": df["TckrSymb"].astype(str).str.strip(),
        "inst_type": df["FinInstrmTp"].map({"IDO": "OPTIDX", "IDF": "FUTIDX"}),
        "expiry": pd.to_datetime(df["XpryDt"], errors="coerce"),
        "strike": pd.to_numeric(df["StrkPric"], errors="coerce").fillna(0.0),
        "opt_type": df["OptnTp"].fillna("XX").astype(str).str.strip(),
        "open": pd.to_numeric(df["OpnPric"], errors="coerce"),
        "high": pd.to_numeric(df["HghPric"], errors="coerce"),
        "low": pd.to_numeric(df["LwPric"], errors="coerce"),
        "close": pd.to_numeric(df["ClsPric"], errors="coerce"),
        "settle": pd.to_numeric(df["SttlmPric"], errors="coerce"),
        "spot": pd.to_numeric(df.get("UndrlygPric", np.nan), errors="coerce"),
        "oi": pd.to_numeric(df["OpnIntrst"], errors="coerce").fillna(0.0),
        "chg_oi": pd.to_numeric(df["ChngInOpnIntrst"], errors="coerce").fillna(0.0),
        "volume": pd.to_numeric(df["TtlTradgVol"], errors="coerce").fillna(0.0),
        "lot_size": pd.to_numeric(df.get("NewBrdLotQty", np.nan), errors="coerce"),
    })
    return out


def parse_legacy(raw_bytes, dt_ts):
    with zipfile.ZipFile(BytesIO(raw_bytes)) as z:
        fname = z.namelist()[0]
        df = pd.read_csv(z.open(fname), low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df = df[
        df["SYMBOL"].astype(str).str.strip().isin(["NIFTY", "BANKNIFTY"])
        & df["INSTRUMENT"].astype(str).str.strip().isin(["OPTIDX", "FUTIDX"])
    ].copy()
    if df.empty:
        return None
    # Historical NSE lot sizes before UDiFF
    def legacy_lot(sym):
        if sym == "NIFTY":
            return 25.0 if dt_ts >= pd.Timestamp("2024-04-26") else 50.0
        else:
            return 15.0 if dt_ts >= pd.Timestamp("2023-07-01") else 25.0

    lots = df["SYMBOL"].astype(str).str.strip().map(legacy_lot)
    contracts = pd.to_numeric(df["CONTRACTS"], errors="coerce").fillna(0.0)
    out = pd.DataFrame({
        "date": dt_ts,
        "symbol": df["SYMBOL"].astype(str).str.strip(),
        "inst_type": df["INSTRUMENT"].astype(str).str.strip(),
        "expiry": pd.to_datetime(df["EXPIRY_DT"], errors="coerce"),
        "strike": pd.to_numeric(df["STRIKE_PR"], errors="coerce").fillna(0.0),
        "opt_type": df["OPTION_TYP"].fillna("XX").astype(str).str.strip(),
        "open": pd.to_numeric(df["OPEN"], errors="coerce"),
        "high": pd.to_numeric(df["HIGH"], errors="coerce"),
        "low": pd.to_numeric(df["LOW"], errors="coerce"),
        "close": pd.to_numeric(df["CLOSE"], errors="coerce"),
        "settle": pd.to_numeric(df["SETTLE_PR"], errors="coerce"),
        "spot": np.nan,  # Will merge exact ^NSEI / ^NSEBANK close afterwards
        "oi": pd.to_numeric(df["OPEN_INT"], errors="coerce").fillna(0.0),
        "chg_oi": pd.to_numeric(df["CHG_IN_OI"], errors="coerce").fillna(0.0),
        "volume": contracts * lots,
        "lot_size": lots,
    })
    return out


def fetch_one_day(dt_ts, session):
    dstr = dt_ts.strftime("%Y%m%d")
    cache_path = os.path.join(CACHE_DIR, f"{dstr}.pkl")
    if os.path.exists(cache_path):
        try:
            return dstr, "cached", pd.read_pickle(cache_path)
        except Exception:
            pass

    udiff_url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{dstr}_F_0000.csv.zip"
    mon = dt_ts.strftime("%b").upper()
    dd = dt_ts.strftime("%d")
    yyyy = dt_ts.strftime("%Y")
    legacy_url = f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{yyyy}/{mon}/fo{dd}{mon}{yyyy}bhav.csv.zip"

    attempts = (
        [("udiff", udiff_url), ("legacy", legacy_url)]
        if dt_ts >= UDIFF_START
        else [("legacy", legacy_url), ("udiff", udiff_url)]
    )

    for mode, url in attempts:
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200 and len(r.content) > 1000:
                df = parse_udiff(r.content, dt_ts) if mode == "udiff" else parse_legacy(r.content, dt_ts)
                if df is not None and not df.empty:
                    # Keep only contracts with OI > 0 or Volume > 0 (cuts junk far-OTM zero rows by 70%)
                    df = df[(df["oi"] > 0) | (df["volume"] > 0) | (df["inst_type"] == "FUTIDX")].copy()
                    # Downcast for compact memory/disk
                    for col in ["strike", "open", "high", "low", "close", "settle", "spot", "oi", "chg_oi", "volume", "lot_size"]:
                        df[col] = df[col].astype("float32")
                    df.to_pickle(cache_path)
                    return dstr, mode, df
        except Exception:
            continue

    return dstr, "miss", None


def main():
    t0 = time.time()
    idx_path = os.path.join(DATA_DIR, "indices_close.pkl")
    idx = pd.read_pickle(idx_path)
    dates = [pd.Timestamp(d) for d in idx.index if pd.Timestamp(d) >= pd.Timestamp("2022-01-01")]
    print(f"Target NSE trading days (2022-2026): {len(dates)} ({dates[0].date()} to {dates[-1].date()})")

    session = make_session()
    results = []
    counts = {"udiff": 0, "legacy": 0, "cached": 0, "miss": 0}
    missed_dates = []

    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(fetch_one_day, d, session): d for d in dates}
        done = 0
        for f in as_completed(futs):
            dstr, status, df = f.result()
            counts[status] += 1
            if df is not None:
                results.append(df)
            else:
                missed_dates.append(dstr)
            done += 1
            if done % 100 == 0 or done == len(dates):
                elapsed = time.time() - t0
                print(
                    f"  Progress: {done}/{len(dates)} ({elapsed:.1f}s) | "
                    f"udiff={counts['udiff']} legacy={counts['legacy']} "
                    f"cached={counts['cached']} miss={counts['miss']}",
                    flush=True,
                )

    if not results:
        raise RuntimeError("No F&O Bhavcopy files downloaded!")

    full = pd.concat(results, ignore_index=True)

    # Backfill missing 'spot' on legacy days from exact ^NSEI / ^NSEBANK closes
    spot_map = {}
    if "^NSEI" in idx.columns:
        for dt, val in idx["^NSEI"].items():
            if pd.notna(val):
                spot_map[(pd.Timestamp(dt), "NIFTY")] = float(val)
    if "^NSEBANK" in idx.columns:
        for dt, val in idx["^NSEBANK"].items():
            if pd.notna(val):
                spot_map[(pd.Timestamp(dt), "BANKNIFTY")] = float(val)

    # Build vectorized fill for missing spots
    mask_na = full["spot"].isna() | (full["spot"] <= 0)
    if mask_na.any():
        keys = list(zip(full.loc[mask_na, "date"], full.loc[mask_na, "symbol"]))
        full.loc[mask_na, "spot"] = [spot_map.get(k, np.nan) for k in keys]
        full["spot"] = full["spot"].astype("float32")

    full["symbol"] = full["symbol"].astype("category")
    full["inst_type"] = full["inst_type"].astype("category")
    full["opt_type"] = full["opt_type"].astype("category")
    full.sort_values(["date", "symbol", "expiry", "strike", "opt_type"], inplace=True)
    full.reset_index(drop=True, inplace=True)
    full.to_pickle(OUT_PKL)

    size_mb = os.path.getsize(OUT_PKL) / (1024 * 1024)
    print(f"\nDONE in {time.time() - t0:.1f}s!")
    print(f"Saved: {OUT_PKL} ({size_mb:.1f} MB)")
    print(f"Total rows: {len(full):,} | Unique trading dates: {full['date'].nunique()}")
    print(f"Date range: {full['date'].min().date()} -> {full['date'].max().date()}")
    if missed_dates:
        print(f"Missed {len(missed_dates)} dates (likely holidays/special sessions): {sorted(missed_dates)[:15]}")


if __name__ == "__main__":
    main()
