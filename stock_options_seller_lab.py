"""
stock_options_seller_lab.py
---------------------------
Takes the OPPOSITE SIDE of retail single-stock option buyers across 7.04M REAL NSE
F&O stock-option rows (197 stocks, 2024-2026):
  - SS1: Weak-Stock Bear Call Credit Spreads (opposite of retail FOMO call buyers)
  - SS2: QA-63 Wide 6% OTM Bull Put Credit Spreads (higher probability than 4% OTM)
  - SS3: Market-Neutral Dispersion (Top QA63 Bull Puts + Bottom Weak Bear Calls!)
  - SS4: High-IV Range-Bound Stock Iron Condors (+/- 7% OTM)
  - SS5: Top-Quartile Richest-IV Liquid Stock Iron Condors (+/- 8% OTM)
  - SS6: Post-News/Earnings Spike (>5% 1D move) IV-Crush Iron Condor (+/- 7% OTM)
  - SS7: Post-Euphoria (+5% 1D jump) Call-IV Crush Bear Call Spread (+5% OTM)
  - SS8: Post-Panic (-5% 1D drop above 200DMA) Put-IV Crush Bull Put Spread (-5% OTM)

All priced on 100% REAL NSE Bhavcopy closes, realistic 1.5%+Rs0.5/leg slippage (+2x stress!),
exact Apr-2026 F&O charges, 30% FY tax, DTE<=4 exit (zero physical delivery risk),
strict Rs 2L lot affordability, and IS (2024-H1 2025) vs Blind OOS (H2 2025-2026)!
"""

import os
import time
import numpy as np
import pandas as pd

from stock_options_alpha_lab import (
    STK_OPT_PKL, DATA_DIR, RealStockOptionDB, run_stock_options_sim,
)
from alpha_research import load_250
from test_quiet_accum_audit import make_quiet_accum


def main():
    t0 = time.time()
    df_stk = pd.read_pickle(STK_OPT_PKL)
    db = RealStockOptionDB(df_stk)
    print(f"Loaded {len(df_stk):,} real stock option rows ({len(db.symbols)} stocks) in {time.time()-t0:.1f}s")

    c, o, v, equities = load_250()
    h = pd.read_pickle(os.path.join(DATA_DIR, "high_250.pkl")).reindex(index=c.index, columns=c.columns)
    l = pd.read_pickle(os.path.join(DATA_DIR, "low_250.pkl")).reindex(index=c.index, columns=c.columns)

    fno_cols = [f"{s}.NS" for s in db.symbols if f"{s}.NS" in equities]
    qa63 = make_quiet_accum(c[fno_cols], h[fno_cols], l[fno_cols], v[fno_cols], lb=63)
    ret1 = c[fno_cols].pct_change(1, fill_method=None)
    ret20 = c[fno_cols].pct_change(20, fill_method=None)
    dma50 = c[fno_cols].rolling(50).mean()
    dma200 = c[fno_cols].rolling(200).mean()
    breadth50 = (c[fno_cols] > dma50).mean(axis=1)
    nifty = c["^NSEI"]
    nifty_e50 = nifty.ewm(span=50, adjust=False).mean()

    dates = [pd.Timestamp(d) for d in sorted(set(df_stk["date"].unique()).intersection(set(c.index)))]

    def make_bull_put(dt, sym, sell_m=0.94, buy_m=0.88):
        p_s = db.find_contract(dt, sym, "PE", sell_m, min_dte=14, max_dte=36)
        if p_s is None: return None
        p_b = db.find_contract(dt, sym, "PE", buy_m, min_dte=14, max_dte=36)
        if p_b is None or p_b[0] != p_s[0] or p_b[1] >= p_s[1]: return None
        w_val = (p_s[1] - p_b[1]) * p_s[7]
        return {"sym": sym, "exp": p_s[0], "margin_per_lot": max(55_000.0, w_val), "legs": [
            (p_s[1], "PE", "SELL", p_s[2], p_s[7]),
            (p_b[1], "PE", "BUY", p_b[2], p_b[7]),
        ]}

    def make_bear_call(dt, sym, sell_m=1.06, buy_m=1.12):
        c_s = db.find_contract(dt, sym, "CE", sell_m, min_dte=14, max_dte=36)
        if c_s is None: return None
        c_b = db.find_contract(dt, sym, "CE", buy_m, min_dte=14, max_dte=36)
        if c_b is None or c_b[0] != c_s[0] or c_b[1] <= c_s[1]: return None
        w_val = (c_b[1] - c_s[1]) * c_s[7]
        return {"sym": sym, "exp": c_s[0], "margin_per_lot": max(55_000.0, w_val), "legs": [
            (c_s[1], "CE", "SELL", c_s[2], c_s[7]),
            (c_b[1], "CE", "BUY", c_b[2], c_b[7]),
        ]}

    def make_iron_condor(dt, sym, otm=0.07, wing=0.05):
        p_s = db.find_contract(dt, sym, "PE", 1.0 - otm, min_dte=14, max_dte=36)
        c_s = db.find_contract(dt, sym, "CE", 1.0 + otm, min_dte=14, max_dte=36)
        if p_s is None or c_s is None or p_s[0] != c_s[0]: return None
        p_b = db.find_contract(dt, sym, "PE", 1.0 - otm - wing, min_dte=14, max_dte=36)
        c_b = db.find_contract(dt, sym, "CE", 1.0 + otm + wing, min_dte=14, max_dte=36)
        if p_b is None or c_b is None or p_b[0] != p_s[0] or c_b[0] != c_s[0]: return None
        if p_b[1] >= p_s[1] or c_b[1] <= c_s[1]: return None
        w_val = max(p_s[1] - p_b[1], c_b[1] - c_s[1]) * p_s[7]
        return {"sym": sym, "exp": p_s[0], "margin_per_lot": max(65_000.0, w_val), "legs": [
            (p_s[1], "PE", "SELL", p_s[2], p_s[7]),
            (p_b[1], "PE", "BUY", p_b[2], p_b[7]),
            (c_s[1], "CE", "SELL", c_s[2], c_s[7]),
            (c_b[1], "CE", "BUY", c_b[2], c_b[7]),
        ]}

    # SS1: Weak-Stock Bear Call Credit Spreads (close < 50DMA & worst ret20)
    def pick_ss1(dt, i, open_syms):
        cond = (c[fno_cols].loc[dt] < dma50.loc[dt]) & (ret20.loc[dt] < -0.04)
        sc = ret20.loc[dt][cond.fillna(False)].dropna().sort_values(ascending=True)
        out = []
        for col in sc.head(15).index:
            sym = col.replace(".NS", "")
            if sym in open_syms: continue
            t = make_bear_call(dt, sym, 1.05, 1.11)
            if t: out.append(t)
        return out

    # SS2: QA-63 Wide 6% OTM Bull Put Credit Spreads
    def pick_ss2(dt, i, open_syms):
        if nifty.loc[dt] < nifty_e50.loc[dt] or breadth50.loc[dt] < 0.40: return []
        cond = (c[fno_cols].loc[dt] > dma50.loc[dt]) & (c[fno_cols].loc[dt] > dma200.loc[dt])
        sc = qa63.loc[dt][cond.fillna(False)].dropna().sort_values(ascending=False)
        out = []
        for col in sc.head(15).index:
            sym = col.replace(".NS", "")
            if sym in open_syms: continue
            t = make_bull_put(dt, sym, 0.94, 0.88)
            if t: out.append(t)
        return out

    # SS3: Market-Neutral Dispersion (2 Bull Puts on Top QA63 + 2 Bear Calls on Weakest!)
    def pick_ss3(dt, i, open_syms):
        out = []
        cond_b = (c[fno_cols].loc[dt] > dma50.loc[dt]) & (c[fno_cols].loc[dt] > dma200.loc[dt])
        sc_b = qa63.loc[dt][cond_b.fillna(False)].dropna().sort_values(ascending=False)
        cond_w = (c[fno_cols].loc[dt] < dma50.loc[dt]) & (ret20.loc[dt] < -0.04)
        sc_w = ret20.loc[dt][cond_w.fillna(False)].dropna().sort_values(ascending=True)
        for col_b, col_w in zip(sc_b.head(8).index, sc_w.head(8).index):
            sb, sw = col_b.replace(".NS", ""), col_w.replace(".NS", "")
            if sb not in open_syms:
                t = make_bull_put(dt, sb, 0.94, 0.88)
                if t: out.append(t)
            if sw not in open_syms:
                t = make_bear_call(dt, sw, 1.06, 1.12)
                if t: out.append(t)
        return out

    # SS4: Range-Bound High-IV Stock Iron Condors (|ret20| < 3.5%, +/-7% OTM)
    def pick_ss4(dt, i, open_syms):
        cond = ret20.loc[dt].abs() < 0.035
        cands = ret20.loc[dt][cond.fillna(False)].index
        scored = []
        for col in cands:
            sym = col.replace(".NS", "")
            if sym in open_syms: continue
            atm = db.find_contract(dt, sym, "CE", 1.00, min_dte=14, max_dte=36)
            if atm is not None and atm[3] > 0:
                iv_proxy = atm[2] / atm[3]  # ATM option price / spot = direct real IV proxy!
                if iv_proxy > 0.030:
                    scored.append((iv_proxy, sym))
        scored.sort(reverse=True)
        out = []
        for _, sym in scored[:12]:
            t = make_iron_condor(dt, sym, otm=0.07, wing=0.05)
            if t: out.append(t)
        return out

    # SS5: Top-Quartile Richest-IV Stock Iron Condors (+/-8% OTM)
    def pick_ss5(dt, i, open_syms):
        scored = []
        for sym in db.symbols:
            if sym in open_syms: continue
            atm = db.find_contract(dt, sym, "CE", 1.00, min_dte=14, max_dte=36, min_oi=50000)
            if atm is not None and atm[3] > 0:
                iv_proxy = atm[2] / atm[3]
                if iv_proxy > 0.040:
                    scored.append((iv_proxy, sym))
        scored.sort(reverse=True)
        out = []
        for _, sym in scored[:12]:
            t = make_iron_condor(dt, sym, otm=0.08, wing=0.05)
            if t: out.append(t)
        return out

    # SS6: Post-News/Earnings Spike (>5% 1-day move) IV-Crush Iron Condor (+/-7% OTM)
    def pick_ss6(dt, i, open_syms):
        r = ret1.loc[dt].dropna()
        big = r[r.abs() >= 0.05].abs().sort_values(ascending=False)
        out = []
        for col in big.head(12).index:
            sym = col.replace(".NS", "")
            if sym in open_syms: continue
            t = make_iron_condor(dt, sym, otm=0.07, wing=0.05)
            if t: out.append(t)
        return out

    # SS7: Post-Euphoria (+5% 1D jump) Call-IV Crush Bear Call Spread (+5% OTM)
    def pick_ss7(dt, i, open_syms):
        r = ret1.loc[dt].dropna()
        big_up = r[r >= 0.05].sort_values(ascending=False)
        out = []
        for col in big_up.head(12).index:
            sym = col.replace(".NS", "")
            if sym in open_syms: continue
            t = make_bear_call(dt, sym, 1.05, 1.11)
            if t: out.append(t)
        return out

    # SS8: Post-Panic (-5% 1D drop while > 200DMA) Put-IV Crush Bull Put Spread (-5% OTM)
    def pick_ss8(dt, i, open_syms):
        r = ret1.loc[dt].dropna()
        cond = (r <= -0.045) & (c[fno_cols].loc[dt] > dma200.loc[dt])
        big_dn = r[cond.fillna(False)].sort_values(ascending=True)
        out = []
        for col in big_dn.head(12).index:
            sym = col.replace(".NS", "")
            if sym in open_syms: continue
            t = make_bull_put(dt, sym, 0.95, 0.89)
            if t: out.append(t)
        return out

    tests = [
        ("SS1_WeakStock_BearCall_5OTM",   pick_ss1, 3, 0.28, 0.55, 1.20, 22),
        ("SS2_QA63_Wide6OTM_BullPut",     pick_ss2, 3, 0.28, 0.55, 1.20, 22),
        ("SS3_MktNeutral_Dispersion",     pick_ss3, 4, 0.22, 0.55, 1.20, 22),
        ("SS4_RangeHighIV_IronCondor",    pick_ss4, 3, 0.28, 0.50, 1.20, 22),
        ("SS5_RichestIV_8OTM_Condor",     pick_ss5, 3, 0.28, 0.50, 1.20, 22),
        ("SS6_Post5%Spike_IVCrush_IC",    pick_ss6, 3, 0.28, 0.50, 1.20, 20),
        ("SS7_Post5%Jump_BearCall",       pick_ss7, 3, 0.28, 0.55, 1.20, 20),
        ("SS8_Post5%Drop_BullPut_200D",   pick_ss8, 3, 0.28, 0.55, 1.20, 20),
    ]

    hdr = f"{'Single-Stock Short-IV Strategy':<33} | {'Mo%':>6} | {'Full%':>8} | {'IS%':>8} | {'OOS%':>8} | {'Shrp':>5} | {'MaxDD':>7} | {'Trds':>4} | {'Win':>4} | {'+Mo':>4} | {'2xSlip%':>8}"
    sep = "-" * len(hdr)
    print("\n" + "=" * len(hdr))
    print("SINGLE-STOCK SHORT-IV, DISPERSION & POST-EARNINGS IV-CRUSH LAB (197 F&O STOCKS, 2024-2026 REAL PRICES)")
    print("  IS = Jan 2024 - Jun 2025  |  Blind OOS = Jul 2025 - Dec 2026  |  1.5%+Rs0.5/leg Slip & 30% Tax")
    print("=" * len(hdr))
    print(hdr); print(sep)

    for nm, fn, ms, alloc, tp, sl, mh in tests:
        r = run_stock_options_sim(db, dates, fn, nm, ms, alloc, tp, sl, mh, is_credit=True, slip_mult=1.0)
        r2 = run_stock_options_sim(db, dates, fn, nm, ms, alloc, tp, sl, mh, is_credit=True, slip_mult=2.0)
        star = " ★" if (r["is"] > 15 and r["oos"] > 15 and r2["full"] > 10) else ""
        print(
            f"{nm:<33} | {r['mo']:>+5.2f}% | {r['full']:>+7.2f}% | {r['is']:>+7.2f}% | {r['oos']:>+7.2f}% | "
            f"{r['sharpe']:>5.2f} | {r['dd']:>+6.1f}% | {r['trades']:>4} | {r['win']:>3.0f}% | "
            f"{r['pos_mo']:>3.0f}% | {r2['full']:>+7.2f}%{star}"
        )

    print(f"\nCompleted Single-Stock Short-IV Lab in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
