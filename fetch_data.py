"""Download and cache historical NSE daily OHLCV data for backtesting."""
import os
import pandas as pd
import yfinance as yf

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# Broad liquid NSE Nifty 100 / Midcap 150 universe (including historical laggards to reduce survivorship bias)
EQUITY_TICKERS = [
    # Nifty 50 & Large Caps
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "BAJFINANCE.NS", "HCLTECH.NS", "WIPRO.NS", "ULTRACEMCO.NS",
    "NTPC.NS", "POWERGRID.NS", "ONGC.NS", "M&M.NS", "TATAMOTORS.NS",
    "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "COALINDIA.NS", "ADANIPORTS.NS",
    "ADANIENT.NS", "BAJAJFINSV.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS", "HEROMOTOCO.NS",
    "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS", "APOLLOHOSP.NS", "TECHM.NS",
    "NESTLEIND.NS", "BRITANNIA.NS", "TATACONSUM.NS", "GRASIM.NS", "INDUSINDBK.NS",
    "SBILIFE.NS", "HDFCLIFE.NS", "BPCL.NS", "SHRIRAMFIN.NS", "TRENT.NS",
    # Nifty Next 50 & Liquid Midcaps (mix of winners and historical laggards)
    "HAL.NS", "BEL.NS", "BHEL.NS", "PFC.NS", "RECLTD.NS",
    "SIEMENS.NS", "ABB.NS", "CUMMINSIND.NS", "CGPOWER.NS", "POLYCAB.NS",
    "HAVELLS.NS", "PIDILITIND.NS", "SRF.NS", "PIIND.NS", "AARTIIND.NS",
    "DEEPAKNTR.NS", "NAVINFLUOR.NS", "AUROPHARMA.NS", "LUPIN.NS", "TORNTPHARM.NS",
    "ALKEM.NS", "BIOCON.NS", "LAURUSLABS.NS", "MAXHEALTH.NS", "PERSISTENT.NS",
    "COFORGE.NS", "MPHASIS.NS", "LTTS.NS", "LTIM.NS", "OFSS.NS",
    "DIXON.NS", "VOLTAS.NS", "BLUESTARCO.NS", "CROMPTON.NS", "WHIRLPOOL.NS",
    "TVSMOTOR.NS", "ASHOKLEY.NS", "BHARATFORG.NS", "MOTHERSON.NS", "BOSCHLTD.NS",
    "BANKBARODA.NS", "PNB.NS", "CANBK.NS", "FEDERALBNK.NS", "IDFCFIRSTB.NS",
    "BANDHANBNK.NS", "YESBANK.NS", "RBLBANK.NS", "CHOLAFIN.NS", "MUTHOOTFIN.NS",
    "MANAPPURAM.NS", "LICHSGFIN.NS", "M&MFIN.NS", "ABCAPITAL.NS", "PEL.NS",
    "DLF.NS", "GODREJPROP.NS", "OBEROIRLTY.NS", "PRESTIGE.NS", "PHOENIXLTD.NS",
    "INDHOTEL.NS", "IRCTC.NS", "CONCOR.NS", "INDIGO.NS", "GMRINFRA.NS",
    "TATAPOWER.NS", "TORNTPOWER.NS", "NHPC.NS", "GAIL.NS", "IOC.NS",
    "HINDPETRO.NS", "PETRONET.NS", "SAIL.NS", "NMDC.NS", "VEDL.NS",
    "JINDALSTEL.NS", "NATIONALUM.NS", "SHREECEM.NS", "AMBUJACEM.NS", "ACC.NS",
    "DALBHARAT.NS", "RAMCOCEM.NS", "DABUR.NS", "GODREJCP.NS", "MARICO.NS",
    "COLPAL.NS", "UBL.NS", "UNITDSPR.NS", "VBL.NS", "JUBLFOOD.NS",
    "PAGEIND.NS", "BATAINDIA.NS", "ZEEL.NS", "IDEA.NS", "INDUSTOWER.NS",
    "EXIDEIND.NS", "AMARAJABAT.NS", "ASTRAL.NS", "SUPREMEIND.NS", "APLAPOLLO.NS",
    "ESCORTS.NS", "SOLARINDS.NS", "THERMAX.NS", "TIMKEN.NS", "SKFINDIA.NS",
]

ETF_TICKERS = [
    "NIFTYBEES.NS", "JUNIORBEES.NS", "BANKBEES.NS", "GOLDBEES.NS",
    "LIQUIDBEES.NS", "CPSEETF.NS", "INFRABEES.NS", "PSUBNKBEES.NS",
    "ITBEES.NS", "PHARMABEES.NS", "MON100.NS",
]

BENCHMARK_TICKERS = ["^NSEI"]

ALL_TICKERS = sorted(set(EQUITY_TICKERS + ETF_TICKERS + BENCHMARK_TICKERS))

def main():
    print(f"Downloading {len(ALL_TICKERS)} tickers from 2015-01-01 to present...")
    df = yf.download(
        ALL_TICKERS,
        start="2015-01-01",
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    close = df["Close"].dropna(how="all")
    open_ = df["Open"].dropna(how="all")
    high = df["High"].dropna(how="all")
    low = df["Low"].dropna(how="all")
    vol = df["Volume"].dropna(how="all")

    # Drop tickers with almost no data
    valid_cols = [c for c in close.columns if close[c].notna().sum() > 250]
    close = close[valid_cols]
    open_ = open_[valid_cols]
    high = high[valid_cols]
    low = low[valid_cols]
    vol = vol[valid_cols]

    close.to_pickle(os.path.join(DATA_DIR, "close.pkl"))
    open_.to_pickle(os.path.join(DATA_DIR, "open.pkl"))
    high.to_pickle(os.path.join(DATA_DIR, "high.pkl"))
    low.to_pickle(os.path.join(DATA_DIR, "low.pkl"))
    vol.to_pickle(os.path.join(DATA_DIR, "volume.pkl"))

    print(f"Saved {len(valid_cols)} valid tickers.")
    print(f"Date range: {close.index.min().date()} to {close.index.max().date()} ({len(close)} trading days)")
    missing = set(ALL_TICKERS) - set(valid_cols)
    if missing:
        print(f"Dropped/missing tickers ({len(missing)}): {sorted(missing)}")

if __name__ == "__main__":
    main()
