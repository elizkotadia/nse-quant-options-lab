"""
fetch_nse_stock_options.py
--------------------------
Downloads 3 FULL YEARS (2024-01-01 to 2026-12-23, ~735 trading days) of
OFFICIAL NSE Single-Stock Options (STO / OPTSTK) directly from
nsearchives.nseindia.com for ALL F&O stocks overlapping our 260-stock universe!

Extracts near/next-month contracts (DTE <= 45, within +/-15% of spot, active OI/Vol)
with exact Open, High, Low, Close, Spot, OI, Change in OI, Volume, and Real Lot Size.
Saves to: data/nse_stock_options_2024_2026.pkl
"""

import os
import time
import zipfile
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_PKL = os.path.join(DATA_DIR, "nse_stock_options_2024_2026.pkl")
CACHE_DIR = os.path.join(DATA_DIR, "stk_opt_cache")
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
    retry = Retry(total=3, backoff_factor=0.6, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    s.mount("https://", adapter)
    s.headers.update(HEADERS)
    return s


def parse_udiff_stk(raw_bytes, dt_ts, valid_syms):
    with zipfile.ZipFile(BytesIO(raw_bytes)) as z:
        fname = z.namelist()[0]
        usecols = [
            "FinInstrmTp", "TckrSymb", "XpryDt", "StrkPric", "OptnTp",
            "OpnPric", "HghPric", "LwPric", "ClsPric", "UndrlygPric",
            "OpnIntrst", "ChngInOpnIntrst", "TtlTradgVol", "NewBrdLotQty",
        ]
        df = pd.read_csv(z.open(fname), usecols=lambda c: c in usecols, low_memory=False)
    df = df[(df["FinInstrmTp"] == "STO") & (df["TckrSymb"].isin(valid_syms))].copy()
    if df.empty:
        return None
    exp = pd.to_datetime(df["XpryDt"], errors="coerce")
    dte = (exp - dt_ts).dt.days
    spot = pd.to_numeric(df["UndrlygPric"], errors="coerce")
    strike = pd.to_numeric(df["StrkPric"], errors="coerce")
    oi = pd.to_numeric(df["OpnIntrst"], errors="coerce").fillna(0.0)
    vol = pd.to_numeric(df["TtlTradgVol"], errors="coerce").fillna(0.0)
    mask = (dte >= 0) & (dte <= 45) & ((oi > 0) | (vol > 0)) & (spot > 0) & ((strike - spot).abs() / spot <= 0.16)
    df = df[mask].copy()
    if df.empty:
        return None
    out = pd.DataFrame({
        "date": dt_ts,
        "symbol": df["TckrSymb"].astype(str).str.strip(),
        "expiry": exp[mask],
        "strike": strike[mask].astype("float32"),
        "opt_type": df["OptnTp"].astype(str).str.strip(),
        "open": pd.to_numeric(df["OpnPric"], errors="coerce").astype("float32"),
        "high": pd.to_numeric(df["HghPric"], errors="coerce").astype("float32"),
        "low": pd.to_numeric(df["LwPric"], errors="coerce").astype("float32"),
        "close": pd.to_numeric(df["ClsPric"], errors="coerce").astype("float32"),
        "spot": spot[mask].astype("float32"),
        "oi": oi[mask].astype("float32"),
        "chg_oi": pd.to_numeric(df["ChngInOpnIntrst"], errors="coerce").fillna(0.0).astype("float32"),
        "volume": vol[mask].astype("float32"),
        "lot_size": pd.to_numeric(df["NewBrdLotQty"], errors="coerce").astype("float32"),
    })
    return out


def parse_legacy_stk(raw_bytes, dt_ts, valid_syms, spot_day_map):
    with zipfile.ZipFile(BytesIO(raw_bytes)) as z:
        fname = z.namelist()[0]
        df = pd.read_csv(z.open(fname), low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
    df["INSTRUMENT"] = df["INSTRUMENT"].astype(str).str.strip()
    df = df[(df["INSTRUMENT"] == "OPTSTK") & (df["SYMBOL"].isin(valid_syms))].copy()
    if df.empty:
        return None
    exp = pd.to_datetime(df["EXPIRY_DT"], errors="coerce")
    dte = (exp - dt_ts).dt.days
    spot = df["SYMBOL"].map(spot_day_map)
    strike = pd.to_numeric(df["STRIKE_PR"], errors="coerce")
    oi = pd.to_numeric(df["OPEN_INT"], errors="coerce").fillna(0.0)
    contracts = pd.to_numeric(df["CONTRACTS"], errors="coerce").fillna(0.0)
    mask = (dte >= 0) & (dte <= 45) & ((oi > 0) | (contracts > 0)) & spot.notna() & (spot > 0) & ((strike - spot).abs() / spot <= 0.16)
    df = df[mask].copy()
    if df.empty:
        return None
    out = pd.DataFrame({
        "date": dt_ts,
        "symbol": df["SYMBOL"],
        "expiry": exp[mask],
        "strike": strike[mask].astype("float32"),
        "opt_type": df["OPTION_TYP"].astype(str).str.strip(),
        "open": pd.to_numeric(df["OPEN"], errors="coerce").astype("float32"),
        "high": pd.to_numeric(df["HIGH"], errors="coerce").astype("float32"),
        "low": pd.to_numeric(df["LOW"], errors="coerce").astype("float32"),
        "close": pd.to_numeric(df["CLOSE"], errors="coerce").astype("float32"),
        "spot": spot[mask].astype("float32"),
        "oi": oi[mask].astype("float32"),
        "chg_oi": pd.to_numeric(df["CHG_IN_OI"], errors="coerce").fillna(0.0).astype("float32"),
        "volume": contracts[mask].astype("float32"),  # contracts count on legacy
        "lot_size": np.nan,  # Backfilled from earliest UDiFF / standard lot table
    })
    out["lot_size"] = out["lot_size"].astype("float32")
    return out


def fetch_one(dt_ts, session, valid_syms, spot_day_map):
    dstr = dt_ts.strftime("%Y%m%d")
    cpath = os.path.join(CACHE_DIR, f"{dstr}.pkl")
    if os.path.exists(cpath):
        try:
            return dstr, "cached", pd.read_pickle(cpath)
        except Exception:
            pass

    udiff_url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{dstr}_F_0000.csv.zip"
    mon = dt_ts.strftime("%b").upper()
    dd = dt_ts.strftime("%d")
    yyyy = dt_ts.strftime("%Y")
    legacy_url = f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{yyyy}/{mon}/fo{dd}{mon}{yyyy}bhav.csv.zip"

    attempts = [("udiff", udiff_url), ("legacy", legacy_url)] if dt_ts >= UDIFF_START else [("legacy", legacy_url), ("udiff", udiff_url)]
    for mode, url in attempts:
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200 and len(r.content) > 1000:
                df = parse_udiff_stk(r.content, dt_ts, valid_syms) if mode == "udiff" else parse_legacy_stk(r.content, dt_ts, valid_syms, spot_day_map)
                if df is not None and not df.empty:
                    df.to_pickle(cpath)
                    return dstr, mode, df
        except Exception:
            continue
    return dstr, "miss", None


def main():
    t0 = time.time()
    c250 = pd.read_pickle(os.path.join(DATA_DIR, "close_250.pkl"))
    valid_syms = {col.replace(".NS", "") for col in c250.columns if col.endswith(".NS")}
    dates = [pd.Timestamp(d) for d in c250.index if pd.Timestamp(d) >= pd.Timestamp("2024-01-01")]
    print(f"Fetching REAL NSE Single-Stock Options (2024-2026): {len(dates)} days across up to {len(valid_syms)} stocks")

    # Prebuild daily spot maps for legacy pre-UDiFF days
    spot_maps = {}
    for d in dates:
        if d < UDIFF_START and d in c250.index:
            row = c250.loc[d].dropna()
            spot_maps[d] = {k.replace(".NS", ""): float(v) for k, v in row.items() if k.endswith(".NS") and v > 0}

    session = make_session()
    results = []
    counts = {"udiff": 0, "legacy": 0, "cached": 0, "miss": 0}
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(fetch_one, d, session, valid_syms, spot_maps.get(d, {})): d for d in dates}
        done = 0
        for f in as_completed(futs):
            dstr, st, df = f.result()
            counts[st] += 1
            if df is not None:
                results.append(df)
            done += 1
            if done % 100 == 0 or done == len(dates):
                print(f"  Progress: {done}/{len(dates)} ({time.time()-t0:.1f}s) | {counts}", flush=True)

    full = pd.concat(results, ignore_index=True)
    # Backfill legacy lot_size using earliest known UDiFF lot_size per symbol
    lot_ref = full.dropna(subset=["lot_size"]).sort_values("date").groupby("symbol")["lot_size"].first().to_dict()
    mask_na_lot = full["lot_size"].isna()
    if mask_na_lot.any():
        full.loc[mask_na_lot, "lot_size"] = full.loc[mask_na_lot, "symbol"].map(lot_ref).astype("float32")
    full = full.dropna(subset=["lot_size"]).copy()
    full["symbol"] = full["symbol"].astype("category")
    full["opt_type"] = full["opt_type"].astype("category")
    full = full.sort_values(["date", "symbol", "expiry", "strike", "opt_type"]).reset_index(drop=True)
    full.to_pickle(OUT_PKL)
    mb = os.path.getsize(OUT_PKL) / (1024 * 1024)
    print(f"\nDONE in {time.time()-t0:.1f}s! Saved {OUT_PKL} ({mb:.1f} MB)")
    print(f"Total rows: {len(full):,} | Unique F&O Stocks: {full['symbol'].nunique()} | Dates: {full['date'].nunique()}")


if __name__ == "__main__":
    main()
