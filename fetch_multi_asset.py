"""Download global commodity futures + USDINR (for INR MCX-equivalent prices) and 60d 15m NSE intraday data."""
import os
import pandas as pd
import yfinance as yf

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

COMMODITY_TICKERS = ["GC=F", "SI=F", "CL=F", "NG=F", "HG=F", "USDINR=X"]
INTRADAY_TICKERS = [
    "^NSEI", "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS",
    "INFY.NS", "TCS.NS", "AXISBANK.NS", "LT.NS", "M&M.NS", "BAJFINANCE.NS",
    "TATASTEEL.NS", "HAL.NS", "BEL.NS", "TRENT.NS", "SUNPHARMA.NS",
]

def main():
    print("Downloading 10+ year Commodity Futures + USDINR...")
    comm = yf.download(COMMODITY_TICKERS, start="2015-01-01", auto_adjust=True, progress=False)
    comm_close = comm["Close"].dropna(how="all").ffill(limit=5)
    comm_open = comm["Open"].dropna(how="all").ffill(limit=5)
    comm_high = comm["High"].dropna(how="all").ffill(limit=5)
    comm_low = comm["Low"].dropna(how="all").ffill(limit=5)

    comm_close.to_pickle(os.path.join(DATA_DIR, "comm_close.pkl"))
    comm_open.to_pickle(os.path.join(DATA_DIR, "comm_open.pkl"))
    comm_high.to_pickle(os.path.join(DATA_DIR, "comm_high.pkl"))
    comm_low.to_pickle(os.path.join(DATA_DIR, "comm_low.pkl"))
    print(f"Commodities saved: {list(comm_close.columns)} ({comm_close.index.min().date()} to {comm_close.index.max().date()})")

    print("Downloading 60-day 15-minute NSE intraday data...")
    intra = yf.download(INTRADAY_TICKERS, period="60d", interval="15m", auto_adjust=True, progress=False)
    intra.to_pickle(os.path.join(DATA_DIR, "intra_15m.pkl"))
    print(f"Intraday 15m saved: shape={intra.shape}, range={intra.index.min()} to {intra.index.max()}")

if __name__ == "__main__":
    main()
