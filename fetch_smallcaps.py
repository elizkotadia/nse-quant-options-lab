"""Fetch ~100 additional liquid NSE Midcap/Smallcap tickers (mix of winners & laggards) to expand universe to ~250 stocks."""
import os
import pandas as pd
import yfinance as yf

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

SMALLCAP_TICKERS = [
    # Capital Goods, Defense, Railways, EMS, Infra
    "MAZDOCK.NS", "COCHINSHIP.NS", "BDL.NS", "GRSE.NS", "RVNL.NS",
    "IRCON.NS", "RITES.NS", "TITAGARH.NS", "JWL.NS", "KEI.NS",
    "APARINDS.NS", "TRITURBINE.NS", "ELGIEQUIP.NS", "GRINDWELL.NS", "CARBORUNIV.NS",
    "SCHAEFFLER.NS", "AIAENG.NS", "RATNAMANI.NS", "KNRCON.NS", "PNCINFRA.NS",
    "NCC.NS", "NBCC.NS", "ENGINERSIN.NS", "HUDCO.NS", "IRFC.NS",
    "SUZLON.NS", "INOXWIND.NS", "SJVN.NS", "CESC.NS", "JSWENERGY.NS",
    "NLCINDIA.NS", "KPIL.NS", "KEC.NS", "KALPATPOWR.NS", "HFCL.NS",
    # Tech, Fintech, Exchanges, Brokers
    "KPITTECH.NS", "TATAELXSI.NS", "CYIENT.NS", "SONATSOFTW.NS", "BSOFT.NS",
    "ZENSARTECH.NS", "FIRSTSOURCE.NS", "TANLA.NS", "INTELLECT.NS", "NEWGEN.NS",
    "AFFLE.NS", "INDIAMART.NS", "NAUKRI.NS", "CDSL.NS", "BSE.NS",
    "MCX.NS", "ANGELONE.NS", "IEX.NS", "CAMS.NS", "KFINTECH.NS",
    # Pharma, Healthcare, Chemicals
    "JBCHEPHARM.NS", "NATCOPHARM.NS", "GLENMARK.NS", "AJANTPHARM.NS", "GRANULES.NS",
    "IPCALAB.NS", "SYNGENE.NS", "LALPATHLAB.NS", "METROPOLIS.NS", "NH.NS",
    "KIMS.NS", "FORTIS.NS", "APLLTD.NS", "ATUL.NS", "VINATIORGA.NS",
    "CLEAN.NS", "FINEORG.NS", "FLUOROCHEM.NS", "GNFC.NS", "CHAMBLFERT.NS",
    "COROMANDEL.NS", "FACT.NS", "RCF.NS", "DEEPAKFERT.NS", "SUMICHEM.NS",
    # Consumer, Auto Anc, Finance, Real Estate & Historical Laggards/Blowups
    "KALYANKJIL.NS", "RADICO.NS", "VGUARD.NS", "KAJARIACER.NS", "CERA.NS",
    "CENTURYPLY.NS", "RELAXO.NS", "METROBRAND.NS", "VIPIND.NS", "SAFARI.NS",
    "SONACOMS.NS", "ENDURANCE.NS", "UNO-MINDA.NS", "UNOMINDA.NS", "CRAFTSMAN.NS",
    "TIINDIA.NS", "SUNDARMFIN.NS", "POONAWALLA.NS", "CREDITACC.NS", "CANFINHOME.NS",
    "PNBHOUSING.NS", "KARURVYSYA.NS", "CUB.NS", "SOUTHBANK.NS", "J&KBANK.NS",
    "EQUITASBNK.NS", "UJJIVANSFB.NS", "BRIGADE.NS", "SOBHA.NS", "SUNTECK.NS",
    # Deliberate historical underperformers / blowups to counter survivorship bias
    "DELTACORP.NS", "TRIDENT.NS", "ALOKINDS.NS", "RPOWER.NS", "RELINFRA.NS",
    "JPPOWER.NS", "TTML.NS", "STERTOOLS.NS", "SPICEJET.NS", "PCJEWELLER.NS",
    "DHANI.NS", "IBULHSGFIN.NS", "LUXIND.NS", "VAIBHAVGBL.NS", "ROUTE.NS",
]

def main():
    c_old = pd.read_pickle(os.path.join(DATA_DIR, "close.pkl"))
    o_old = pd.read_pickle(os.path.join(DATA_DIR, "open.pkl"))
    h_old = pd.read_pickle(os.path.join(DATA_DIR, "high.pkl"))
    l_old = pd.read_pickle(os.path.join(DATA_DIR, "low.pkl"))
    v_old = pd.read_pickle(os.path.join(DATA_DIR, "volume.pkl"))

    new_tickers = sorted(set(SMALLCAP_TICKERS) - set(c_old.columns))
    print(f"Downloading {len(new_tickers)} additional smallcap/midcap tickers...")
    df = yf.download(new_tickers, start="2015-01-01", auto_adjust=True, progress=False, threads=True)

    c_new = df["Close"].dropna(how="all")
    o_new = df["Open"].dropna(how="all")
    h_new = df["High"].dropna(how="all")
    l_new = df["Low"].dropna(how="all")
    v_new = df["Volume"].dropna(how="all")

    valid = [col for col in c_new.columns if c_new[col].notna().sum() > 250]
    print(f"Valid new tickers: {len(valid)}")

    c_all = pd.concat([c_old, c_new[valid]], axis=1).sort_index()
    o_all = pd.concat([o_old, o_new[valid]], axis=1).sort_index()
    h_all = pd.concat([h_old, h_new[valid]], axis=1).sort_index()
    l_all = pd.concat([l_old, l_new[valid]], axis=1).sort_index()
    v_all = pd.concat([v_old, v_new[valid]], axis=1).sort_index()

    c_all.to_pickle(os.path.join(DATA_DIR, "close_250.pkl"))
    o_all.to_pickle(os.path.join(DATA_DIR, "open_250.pkl"))
    h_all.to_pickle(os.path.join(DATA_DIR, "high_250.pkl"))
    l_all.to_pickle(os.path.join(DATA_DIR, "low_250.pkl"))
    v_all.to_pickle(os.path.join(DATA_DIR, "volume_250.pkl"))
    print(f"Total expanded universe saved: {c_all.shape[1]} tickers, {len(c_all)} trading days.")

if __name__ == "__main__":
    main()
