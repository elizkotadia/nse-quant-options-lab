"""
build_option_chain_features.py
------------------------------
Processes 5 years (2022-2026) of OFFICIAL NSE F&O Bhavcopy option chains
(data/nse_fo_2022_2026.pkl) into daily Option-Chain Microstructure Features
for NIFTY and BANKNIFTY:

  1. OI Support & Resistance Walls (Max Put OI, Max Call OI, Chg in OI)
  2. Put-Call Ratios (PCR OI near/all, PCR Volume, Net OI Flow)
  3. Exact Expiry Max Pain & Distance-to-Max-Pain
  4. Exact Real Implied Volatility (IV) inverted from REAL NSE option closes:
     - ATM IV (near & far), Term-Structure Slope (Backwardation vs Contango)
     - 25-delta Put IV, 25-delta Call IV, Real Put-Call IV Skew
     - Real Volatility Risk Premium (Real ATM IV - 10D Realized Vol)
  5. Dealer Gamma Exposure (GEX: Net Call-Put GEX & Total Gamma Concentration)
  6. Futures Basis % (Cost of Carry / Institutional Positioning)

Saves:
  - data/nifty_chain_features.pkl
  - data/banknifty_chain_features.pkl
"""

import os
import math
import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FO_PKL = os.path.join(DATA_DIR, "nse_fo_2022_2026.pkl")
IDX_PKL = os.path.join(DATA_DIR, "indices_close.pkl")

R_FREE = 0.065  # India 91-day T-bill risk-free rate


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_price_and_gamma(S, K, T, sigma, opt_type, r=R_FREE):
    if T <= 1e-6 or sigma <= 1e-4 or S <= 0 or K <= 0:
        intr = max(0.0, S - K) if opt_type == "CE" else max(0.0, K - S)
        return intr, 0.0
    sqrtT = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    disc = math.exp(-r * T)
    if opt_type == "CE":
        price = S * norm_cdf(d1) - K * disc * norm_cdf(d2)
    else:
        price = K * disc * norm_cdf(-d2) - S * norm_cdf(-d1)
    gamma = norm_pdf(d1) / (S * sigma * sqrtT)
    return price, gamma


def implied_vol(market_price, S, K, T, opt_type, r=R_FREE):
    """Fast robust bisection + Newton-Raphson IV inversion from real NSE option close."""
    if T <= 1e-4 or S <= 0 or K <= 0 or market_price <= 0.1:
        return np.nan
    disc = math.exp(-r * T)
    intr = max(0.0, S - K * disc) if opt_type == "CE" else max(0.0, K * disc - S)
    if market_price <= intr + 0.05:
        return np.nan
    lo, hi = 0.03, 1.80
    p_lo, _ = bs_price_and_gamma(S, K, T, lo, opt_type, r)
    p_hi, _ = bs_price_and_gamma(S, K, T, hi, opt_type, r)
    if market_price < p_lo or market_price > p_hi:
        return np.nan
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        p_mid, _ = bs_price_and_gamma(S, K, T, mid, opt_type, r)
        if abs(p_mid - market_price) < 0.02:
            return mid
        if p_mid < market_price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_max_pain(sub_df):
    """Strike that minimizes total intrinsic payout to option buyers at expiry."""
    if sub_df.empty:
        return np.nan
    ce = sub_df[sub_df["opt_type"] == "CE"]
    pe = sub_df[sub_df["opt_type"] == "PE"]
    strikes = np.sort(sub_df["strike"].unique())
    if len(strikes) == 0:
        return np.nan
    ce_k = ce["strike"].values
    ce_oi = ce["oi"].values
    pe_k = pe["strike"].values
    pe_oi = pe["oi"].values
    best_k = strikes[0]
    best_pain = float("inf")
    for s in strikes:
        pain_ce = np.sum(np.maximum(0.0, s - ce_k) * ce_oi)
        pain_pe = np.sum(np.maximum(0.0, pe_k - s) * pe_oi)
        tot = pain_ce + pain_pe
        if tot < best_pain:
            best_pain = tot
            best_k = s
    return float(best_k)


def build_features_for_symbol(fo_sym, symbol, vix_series, spot_series):
    t0 = time.time()
    step = 50.0 if symbol == "NIFTY" else 100.0
    rows = []

    for dt, day_df in fo_sym.groupby("date", sort=True):
        # 1. Exact spot price
        spot_vals = day_df["spot"].dropna()
        spot_vals = spot_vals[spot_vals > 0]
        if len(spot_vals) > 0:
            spot = float(spot_vals.median())
        elif dt in spot_series.index and pd.notna(spot_series.loc[dt]):
            spot = float(spot_series.loc[dt])
        else:
            continue

        # 2. Futures basis & OI
        futs = day_df[day_df["inst_type"] == "FUTIDX"].sort_values("expiry")
        fut_close = np.nan
        fut_basis_pct = np.nan
        fut_oi = np.nan
        fut_chg_oi = np.nan
        if not futs.empty:
            f0 = futs.iloc[0]
            fut_close = float(f0["close"])
            if spot > 0 and fut_close > 0:
                fut_basis_pct = (fut_close - spot) / spot * 100.0
            fut_oi = float(futs["oi"].sum())
            fut_chg_oi = float(futs["chg_oi"].sum())

        opts = day_df[day_df["inst_type"] == "OPTIDX"].copy()
        if opts.empty:
            continue
        opts["dte"] = (opts["expiry"] - dt).dt.days
        opts = opts[opts["dte"] >= 0]
        if opts.empty:
            continue

        expiries = sorted(opts["expiry"].unique())
        # Pick primary active near-term expiry (prefer DTE >= 2 so expiry-day noise doesn't distort walls)
        near_cands = [e for e in expiries if 2 <= (e - dt).days <= 16]
        if not near_cands:
            near_cands = [e for e in expiries if 1 <= (e - dt).days <= 35]
        if not near_cands:
            continue
        near_exp = near_cands[0]
        near_dte = int((near_exp - dt).days)

        # Far / next expiry (~15-40 DTE, strictly after near_exp)
        far_cands = [e for e in expiries if e > near_exp and 12 <= (e - dt).days <= 45]
        far_exp = far_cands[0] if far_cands else None
        far_dte = int((far_exp - dt).days) if far_exp is not None else np.nan

        # Also identify immediate expiry (including 0-1 DTE) for Max Pain expiry-pinning tests
        imm_exp = expiries[0]
        imm_dte = int((imm_exp - dt).days)

        near_df = opts[opts["expiry"] == near_exp]
        near_ce = near_df[near_df["opt_type"] == "CE"]
        near_pe = near_df[near_df["opt_type"] == "PE"]

        # 3. Put-Call Ratios
        tot_pe_oi_near = float(near_pe["oi"].sum())
        tot_ce_oi_near = float(near_ce["oi"].sum())
        pcr_oi_near = tot_pe_oi_near / tot_ce_oi_near if tot_ce_oi_near > 0 else np.nan

        all_45 = opts[opts["dte"] <= 45]
        tot_pe_oi_all = float(all_45[all_45["opt_type"] == "PE"]["oi"].sum())
        tot_ce_oi_all = float(all_45[all_45["opt_type"] == "CE"]["oi"].sum())
        pcr_oi_all = tot_pe_oi_all / tot_ce_oi_all if tot_ce_oi_all > 0 else np.nan

        tot_pe_vol = float(near_pe["volume"].sum())
        tot_ce_vol = float(near_ce["volume"].sum())
        pcr_vol_near = tot_pe_vol / tot_ce_vol if tot_ce_vol > 0 else np.nan

        pe_chg_oi = float(near_pe["chg_oi"].sum())
        ce_chg_oi = float(near_ce["chg_oi"].sum())
        denom_oi = tot_pe_oi_near + tot_ce_oi_near
        net_oi_flow = (pe_chg_oi - ce_chg_oi) / denom_oi if denom_oi > 0 else np.nan

        # 4. OI Support Wall (Max Put OI <= Spot + 1 step) & Resistance Wall (Max Call OI >= Spot - 1 step)
        pe_support = near_pe[(near_pe["strike"] <= spot + step) & (near_pe["strike"] >= spot * 0.90)]
        ce_resist = near_ce[(near_ce["strike"] >= spot - step) & (near_ce["strike"] <= spot * 1.10)]

        if not pe_support.empty and pe_support["oi"].max() > 0:
            pw_row = pe_support.loc[pe_support["oi"].idxmax()]
            put_wall = float(pw_row["strike"])
            put_wall_oi = float(pw_row["oi"])
            put_wall_chg = float(pw_row["chg_oi"])
            put_wall_dist = (spot - put_wall) / spot * 100.0
        else:
            put_wall = put_wall_oi = put_wall_chg = put_wall_dist = np.nan

        if not ce_resist.empty and ce_resist["oi"].max() > 0:
            cw_row = ce_resist.loc[ce_resist["oi"].idxmax()]
            call_wall = float(cw_row["strike"])
            call_wall_oi = float(cw_row["oi"])
            call_wall_chg = float(cw_row["chg_oi"])
            call_wall_dist = (call_wall - spot) / spot * 100.0
        else:
            call_wall = call_wall_oi = call_wall_chg = call_wall_dist = np.nan

        wall_asym = (
            (put_wall_oi - call_wall_oi) / (put_wall_oi + call_wall_oi)
            if pd.notna(put_wall_oi) and pd.notna(call_wall_oi) and (put_wall_oi + call_wall_oi) > 0
            else np.nan
        )

        # 5. Max Pain (on immediate expiry if DTE >= 1 else near_exp)
        mp_df = opts[opts["expiry"] == imm_exp] if imm_dte >= 1 else near_df
        max_pain = compute_max_pain(mp_df[(mp_df["strike"] >= spot * 0.90) & (mp_df["strike"] <= spot * 1.10)])
        max_pain_dist = (max_pain - spot) / spot * 100.0 if pd.notna(max_pain) else np.nan

        # 6. Real Market Implied Volatility (ATM, 25D Put ~-2.5% OTM, 25D Call ~+2.5% OTM, Far ATM)
        T_near = max(near_dte, 1) / 365.0
        atm_k = round(spot / step) * step

        def get_strike_iv(df_sub, target_k, otype, T_yr):
            c = df_sub[(df_sub["opt_type"] == otype) & (df_sub["strike"] == target_k)]
            if c.empty:
                return np.nan
            px = float(c["close"].iloc[0])
            return implied_vol(px, spot, target_k, T_yr, otype)

        atm_ce_iv = get_strike_iv(near_df, atm_k, "CE", T_near)
        atm_pe_iv = get_strike_iv(near_df, atm_k, "PE", T_near)
        ivs = [x for x in [atm_ce_iv, atm_pe_iv] if pd.notna(x)]
        atm_iv_near = float(np.mean(ivs)) * 100.0 if ivs else np.nan

        # ~2.5% OTM Put & Call (~25 delta on 7-14 DTE)
        put_otm_k = round((spot * 0.975) / step) * step
        call_otm_k = round((spot * 1.025) / step) * step
        put_25d_iv = get_strike_iv(near_df, put_otm_k, "PE", T_near)
        call_25d_iv = get_strike_iv(near_df, call_otm_k, "CE", T_near)
        put_25d_iv = put_25d_iv * 100.0 if pd.notna(put_25d_iv) else np.nan
        call_25d_iv = call_25d_iv * 100.0 if pd.notna(call_25d_iv) else np.nan
        iv_skew = put_25d_iv - call_25d_iv if pd.notna(put_25d_iv) and pd.notna(call_25d_iv) else np.nan
        put_skew_vs_atm = put_25d_iv - atm_iv_near if pd.notna(put_25d_iv) and pd.notna(atm_iv_near) else np.nan

        # Far expiry ATM IV -> Term structure
        atm_iv_far = np.nan
        if far_exp is not None:
            far_df = opts[opts["expiry"] == far_exp]
            T_far = max(far_dte, 1) / 365.0
            f_ce = get_strike_iv(far_df, atm_k, "CE", T_far)
            f_pe = get_strike_iv(far_df, atm_k, "PE", T_far)
            f_ivs = [x for x in [f_ce, f_pe] if pd.notna(x)]
            if f_ivs:
                atm_iv_far = float(np.mean(f_ivs)) * 100.0
        iv_term_slope = atm_iv_near - atm_iv_far if pd.notna(atm_iv_near) and pd.notna(atm_iv_far) else np.nan

        # 7. Real Dealer Gamma Exposure (GEX) across near +/- 6% strikes
        sigma_gex = (atm_iv_near / 100.0) if pd.notna(atm_iv_near) else 0.14
        band = near_df[(near_df["strike"] >= spot * 0.94) & (near_df["strike"] <= spot * 1.06)]
        gex_net = 0.0
        gex_abs = 0.0
        for row_k, row_ot, row_oi in zip(band["strike"].values, band["opt_type"].values, band["oi"].values):
            if row_oi <= 0:
                continue
            _, g = bs_price_and_gamma(spot, float(row_k), T_near, sigma_gex, row_ot)
            # Dollar/Rupee gamma per 1% spot move (in Rs Crores)
            g_cr = g * float(row_oi) * (spot * spot) * 0.01 / 1e7
            gex_abs += g_cr
            gex_net += g_cr if row_ot == "CE" else -g_cr

        vix_val = float(vix_series.loc[dt]) if dt in vix_series.index and pd.notna(vix_series.loc[dt]) else np.nan

        rows.append({
            "date": dt,
            "spot": spot,
            "vix": vix_val,
            "fut_close": fut_close,
            "fut_basis_pct": fut_basis_pct,
            "fut_oi": fut_oi,
            "fut_chg_oi": fut_chg_oi,
            "near_expiry": near_exp,
            "near_dte": near_dte,
            "imm_expiry": imm_exp,
            "imm_dte": imm_dte,
            "pcr_oi_near": pcr_oi_near,
            "pcr_oi_all": pcr_oi_all,
            "pcr_vol_near": pcr_vol_near,
            "net_oi_flow": net_oi_flow,
            "put_wall": put_wall,
            "put_wall_oi": put_wall_oi,
            "put_wall_chg": put_wall_chg,
            "put_wall_dist": put_wall_dist,
            "call_wall": call_wall,
            "call_wall_oi": call_wall_oi,
            "call_wall_chg": call_wall_chg,
            "call_wall_dist": call_wall_dist,
            "wall_asym": wall_asym,
            "max_pain": max_pain,
            "max_pain_dist": max_pain_dist,
            "atm_iv_near": atm_iv_near,
            "atm_iv_far": atm_iv_far,
            "iv_term_slope": iv_term_slope,
            "put_25d_iv": put_25d_iv,
            "call_25d_iv": call_25d_iv,
            "iv_skew": iv_skew,
            "put_skew_vs_atm": put_skew_vs_atm,
            "gex_net_cr": gex_net,
            "gex_abs_cr": gex_abs,
        })

    feat = pd.DataFrame(rows).set_index("date").sort_index()
    # Add backward-looking realized vol & technical context (strictly causal)
    ret = feat["spot"].pct_change()
    feat["rv_10d"] = ret.rolling(10).std() * math.sqrt(252) * 100.0
    feat["rv_20d"] = ret.rolling(20).std() * math.sqrt(252) * 100.0
    feat["vrp_real"] = feat["atm_iv_near"] - feat["rv_10d"]
    feat["ema10"] = feat["spot"].ewm(span=10, adjust=False).mean()
    feat["ema20"] = feat["spot"].ewm(span=20, adjust=False).mean()
    feat["ema50"] = feat["spot"].ewm(span=50, adjust=False).mean()
    feat["high10"] = feat["spot"].rolling(10).max()
    feat["pcr_z20"] = (feat["pcr_oi_near"] - feat["pcr_oi_near"].rolling(20).mean()) / feat["pcr_oi_near"].rolling(20).std()
    feat["skew_z20"] = (feat["iv_skew"] - feat["iv_skew"].rolling(20).mean()) / feat["iv_skew"].rolling(20).std()
    feat["gex_pct_rank"] = feat["gex_net_cr"].rolling(60).rank(pct=True)

    print(f"[{symbol}] Built {len(feat)} daily real option-chain feature rows in {time.time()-t0:.1f}s")
    print(f"  Valid ATM IV: {feat['atm_iv_near'].notna().sum()} | Valid IV Skew: {feat['iv_skew'].notna().sum()} | Valid PCR: {feat['pcr_oi_near'].notna().sum()}")
    return feat


def main():
    fo = pd.read_pickle(FO_PKL)
    idx = pd.read_pickle(IDX_PKL)
    vix = idx["^INDIAVIX"] if "^INDIAVIX" in idx.columns else pd.Series(dtype=float)

    for sym, idx_col, fname in [
        ("NIFTY", "^NSEI", "nifty_chain_features.pkl"),
        ("BANKNIFTY", "^NSEBANK", "banknifty_chain_features.pkl"),
    ]:
        fo_sym = fo[fo["symbol"] == sym]
        spot_s = idx[idx_col] if idx_col in idx.columns else pd.Series(dtype=float)
        feat = build_features_for_symbol(fo_sym, sym, vix, spot_s)
        out_path = os.path.join(DATA_DIR, fname)
        feat.to_pickle(out_path)
        print(f"  Saved -> {out_path}")


if __name__ == "__main__":
    main()
