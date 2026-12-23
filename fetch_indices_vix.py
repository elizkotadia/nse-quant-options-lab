"""Fetch 10+ years of India VIX (^INDIAVIX) and BankNifty (^NSEBANK) for realistic Indian options backtesting."""
import os
import pandas as pd
import yfinance as yf

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

def main():
    tickers = ["^NSEI", "^NSEBANK", "^INDIAVIX"]
    print(f"Downloading {tickers} from 2015-01-01...")
    df = yf.download(tickers, start="2015-01-01", auto_adjust=True, progress=False)
    for field in ["Close", "Open", "High", "Low"]:
        sub = df[field].dropna(how="all").ffill(limit=5)
        sub.to_pickle(os.path.join(DATA_DIR, f"indices_{field.lower()}.pkl"))
    c = df["Close"].dropna(how="all")
    for t in tickers:
        s = c[t].dropna()
        print(f"  {t}: {len(s)} days | {s.index.min().date()} to {s.index.max().date()} | last={s.iloc[-1]:.2f} | min={s.min():.2f} | max={s.max():.2f}")

if __name__ == "__main__":
    main()
