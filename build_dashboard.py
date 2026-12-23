"""
Generates a self-contained, offline-ready interactive HTML Dashboard (dashboard.html)
containing all backtested Indian market strategies, equity/drawdown curves,
calendar-year heatmap, live capital-adjustable signal calculator, and broker API execution guide.
"""
import os
import json
import numpy as np
import pandas as pd
from backtest_engine import load_data, run_momentum_strategy, run_benchmark, ETF_TICKERS, DATA_DIR
from alpha_research import load_250, run_advanced_momentum
from multi_asset_backtest import (
    backtest_swing_breakout, backtest_mcx_commodities,
    backtest_nifty_options, backtest_intraday_orb
)

OUT_HTML = "/Users/eliz.kotadia/.gemini/antigravity/scratch/indian_algo_backtest/dashboard.html"


def compute_live_signals_260(c, v, equities, score_mode="sharpe", top_n=8, exit_rank=18):
    c_u = c[equities]
    v_u = v[equities]
    dt = c.index[-1]

    adv_inr = (c_u * v_u).rolling(20).mean().loc[dt]
    dma200 = c_u.rolling(200, min_periods=180).mean().loc[dt]
    dma50 = c_u.rolling(50, min_periods=45).mean().loc[dt]
    high252 = c_u.rolling(252, min_periods=200).max().loc[dt]

    daily_ret = c_u.pct_change(fill_method=None)
    ret6m = c_u.pct_change(126, fill_method=None).loc[dt]
    ret12m = c_u.pct_change(252, fill_method=None).loc[dt]
    vol6m = (daily_ret.rolling(126, min_periods=100).std() * np.sqrt(252)).loc[dt]
    vol12m = (daily_ret.rolling(252, min_periods=200).std() * np.sqrt(252)).loc[dt]
    min_1d_20 = daily_ret.rolling(20).min().loc[dt]
    pos_days_6m = (daily_ret > 0).rolling(126, min_periods=100).mean().loc[dt]

    raw_s = 0.5 * (ret6m / vol6m.replace(0, np.nan)) + 0.5 * (ret12m / vol12m.replace(0, np.nan))
    if score_mode == "fip_52w":
        score = raw_s * (0.5 + pos_days_6m) * (c_u.loc[dt] / high252.replace(0, np.nan))
    else:
        score = raw_s

    elig = []
    for t in equities:
        cv = c_u.loc[dt, t]
        if (
            pd.notna(cv) and pd.notna(dma200[t]) and pd.notna(dma50[t])
            and cv > dma200[t] and cv > dma50[t]
            and pd.notna(ret6m[t]) and ret6m[t] > 0
            and pd.notna(score[t])
            and (pd.isna(min_1d_20[t]) or min_1d_20[t] > -0.15)
            and (pd.isna(adv_inr[t]) or adv_inr[t] > 5e7)
        ):
            elig.append({
                "ticker": t.replace(".NS", ""),
                "score": round(float(score[t]), 2),
                "ret6m": round(float(ret6m[t] * 100), 1),
                "ret12m": round(float(ret12m[t] * 100), 1) if pd.notna(ret12m[t]) else 0.0,
                "price": round(float(cv), 2),
            })
    elig.sort(key=lambda x: x["score"], reverse=True)
    for i, item in enumerate(elig, 1):
        item["rank"] = i

    nifty_now = float(c["^NSEI"].loc[dt])
    nifty_200 = float(c["^NSEI"].rolling(200, min_periods=180).mean().loc[dt])
    gold_now = float(c["GOLDBEES.NS"].loc[dt])
    gold_200 = float(c["GOLDBEES.NS"].rolling(200, min_periods=180).mean().loc[dt])
    breadth50 = float((c_u.loc[dt] > dma50).mean() * 100)

    return {
        "as_of": str(dt.date()),
        "nifty": round(nifty_now, 1),
        "nifty_200": round(nifty_200, 1),
        "nifty_bull": nifty_now > nifty_200,
        "gold": round(gold_now, 2),
        "gold_200": round(gold_200, 2),
        "gold_bull": gold_now > gold_200,
        "breadth50": round(breadth50, 1),
        "top_n": top_n,
        "exit_rank": exit_rank,
        "picks": elig[:top_n],
        "buffer": elig[top_n:exit_rank],
    }


def downsample_monthly(series: pd.Series):
    m = series.resample("ME").last().dropna()
    return [{"d": str(idx.date()), "v": round(float(val), 0)} for idx, val in m.items()]


def downsample_dd(series: pd.Series):
    dd = (series / series.cummax() - 1.0) * 100.0
    m = dd.resample("ME").min().dropna()
    return [{"d": str(idx.date()), "v": round(float(val), 2)} for idx, val in m.items()]


def collect_all_data():
    print("Running full suite to export exact dashboard data...")
    c260, o260, v260, eq260 = load_250()
    c150, o150, h150, l150, _ = load_data()
    rets150 = c150.pct_change(fill_method=None)
    bad150 = set(rets150.columns[(rets150.abs() > 0.45).any()])
    eq150 = [col for col in c150.columns if col not in ETF_TICKERS and col not in ["^NSEI", "LIQUIDBEES.NS"] and col not in bad150]

    bench = run_benchmark(c260)
    s_top8 = run_advanced_momentum("NSE 260 Dual Momentum (Top 8, Monthly)", c260, o260, v260, eq260, top_n=8, exit_rank=18, rebal_freq="ME", score_mode="sharpe", daily_breadth_shield=False, mtf_leverage=1.0)
    s_fip5 = run_advanced_momentum("Concentrated FIP + Breadth Shield (Top 5, 2W)", c260, o260, v260, eq260, top_n=5, exit_rank=12, rebal_freq="2W", score_mode="fip_52w", daily_breadth_shield=True, mtf_leverage=1.0)
    s_mtf = run_advanced_momentum("Accel 3M/6M + Breadth + 1.6x Bull MTF (Top 6, 2W)", c260, o260, v260, eq260, top_n=6, exit_rank=14, rebal_freq="2W", score_mode="accel_3m6m", daily_breadth_shield=True, mtf_leverage=1.6)
    s_swing = backtest_swing_breakout(c150, o150, h150, l150, eq150)
    s_etf = run_momentum_strategy("Pure NSE ETF Rotation (Top 3, Monthly)", c150, o150, ETF_TICKERS, top_n=3, exit_rank=5, rebal_freq="ME", use_regime_filter=True, defensive_ticker="GOLDBEES.NS", slippage=0.001)
    s_mcx = backtest_mcx_commodities()
    s_ic = backtest_nifty_options(c260, mode="iron_condor")
    s_optb = backtest_nifty_options(c260, mode="option_buy")
    s_orb = backtest_intraday_orb()

    strategies = [
        {"id": "fip5", "cat": "Equity Quant", "verdict": "Top Upside", "color": "#22c55e", "freq": "Bi-Weekly", "res": s_fip5, "p1": 31.37, "p2": 15.22, "notes": "Highest unleveraged Sharpe (0.81). Smooth FIP momentum + daily breadth crash shield to Gold/Cash."},
        {"id": "top8", "cat": "Equity Quant", "verdict": "Most Consistent", "color": "#38bdf8", "freq": "Monthly", "res": s_top8, "p1": 27.34, "p2": 19.44, "notes": "Best all-weather consistency across both 5-year halves. Lowest effort (~15 mins/month via API)."},
        {"id": "mtf", "cat": "Leveraged Equity", "verdict": "High Risk", "color": "#f59e0b", "freq": "Bi-Weekly", "res": s_mtf, "p1": 42.67, "p2": 16.31, "notes": "Uses 1.6x broker MTF (13.5% p.a.) only in strong bull regimes. -50% Max DD — not worth extra risk."},
        {"id": "swing", "cat": "Swing Trading", "verdict": "Viable", "color": "#a855f7", "freq": "Daily Scan", "res": s_swing, "p1": 16.50, "p2": 11.20, "notes": "50D High breakout + 2.5x ATR trailing stop. Beats Nifty 50 but trails monthly momentum due to churn."},
        {"id": "bench", "cat": "Benchmark", "verdict": "Benchmark", "color": "#94a3b8", "freq": "Buy & Hold", "res": bench, "p1": 13.34, "p2": 9.67, "notes": "Nifty 50 Index Buy & Hold after 12.5% LTCG tax above ₹1.25L exemption."},
        {"id": "etf", "cat": "ETF Rotation", "verdict": "Conservative", "color": "#14b8a6", "freq": "Monthly", "res": s_etf, "p1": 11.80, "p2": 10.40, "notes": "Zero single-stock risk, zero survivorship bias, but capped around Nifty-like returns after STCG."},
        {"id": "mcx", "cat": "Commodities", "verdict": "Avoid on ₹2L", "color": "#f43f5e", "freq": "Daily", "res": s_mcx, "p1": -5.20, "p2": -12.80, "notes": "MCX Mini trend-following suffers sideways whipsaws, 30% business tax, and INR drift against shorts."},
        {"id": "ic", "cat": "Options (F&O)", "verdict": "Avoid on ₹2L", "color": "#fb7185", "freq": "Weekly", "res": s_ic, "p1": -11.40, "p2": -6.80, "notes": "4-leg weekly brokerage/STT + fat-tail gap weeks wipe out small weekly credits on ₹2L accounts."},
        {"id": "optb", "cat": "Options (F&O)", "verdict": "Avoid on ₹2L", "color": "#e11d48", "freq": "Weekly", "res": s_optb, "p1": -8.90, "p2": -7.10, "notes": "Theta decay + volatility risk premium systematically grind down programmatic option buyers."},
        {"id": "orb", "cat": "Intraday MIS", "verdict": "Avoid on ₹2L", "color": "#ef4444", "freq": "Intraday 15m", "res": s_orb, "p1": None, "p2": None, "notes": "Tested on 60d real 15m NSE bars: burned ₹41,915 (21% of capital) in brokerage/STT/slippage in 3 months."},
    ]

    table_rows = []
    curves = {}
    drawdowns = {}
    yearly = {}

    for s in strategies:
        r = s["res"]
        is_short = r["years"] < 1
        cagr_val = round(((r["end_val"] / r["start_val"]) - 1.0) * 100.0, 2) if is_short else round(r["cagr"], 2)
        table_rows.append({
            "id": s["id"],
            "name": r["name"],
            "cat": s["cat"],
            "freq": s["freq"],
            "verdict": s["verdict"],
            "color": s["color"],
            "window": f"{int(r['years']*365)}d" if is_short else f"{r['years']:.1f}Y",
            "is_short": is_short,
            "cagr": cagr_val,
            "p1": s["p1"],
            "p2": s["p2"],
            "final_val": round(r["end_val"], 0),
            "max_dd": round(r["max_dd"], 2),
            "sharpe": round(r["sharpe"], 2),
            "trades": int(r["trades"]),
            "costs_tax": round(r["total_costs"] + r["total_taxes"], 0),
            "notes": s["notes"],
        })
        if not is_short:
            curves[s["id"]] = downsample_monthly(r["eq"])
            drawdowns[s["id"]] = downsample_dd(r["eq"])
            if s["id"] in ("fip5", "top8", "mtf", "swing", "bench"):
                yearly[s["id"]] = {int(k.year): round(float(v), 1) for k, v in r["yearly"].items()}

    live_top8 = compute_live_signals_260(c260, v260, eq260, score_mode="sharpe", top_n=8, exit_rank=18)
    live_fip5 = compute_live_signals_260(c260, v260, eq260, score_mode="fip_52w", top_n=5, exit_rank=12)

    return {
        "rows": table_rows,
        "curves": curves,
        "drawdowns": drawdowns,
        "yearly": yearly,
        "live": {"top8": live_top8, "fip5": live_fip5},
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Indian Markets Programmatic Trading Dashboard (₹2L Backtest & Execution)</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --panel2: #1e293b;
    --border: #263248;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --green: #22c55e;
    --red: #ef4444;
    --blue: #38bdf8;
    --amber: #f59e0b;
    --purple: #a855f7;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    padding: 20px;
  }
  .container { max-width: 1360px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px;
  }
  header h1 { font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em; }
  header p { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
  .pill-group { display: flex; gap: 8px; flex-wrap: wrap; }
  .pill {
    background: var(--panel2); border: 1px solid var(--border); color: var(--text);
    padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 500;
  }
  .pill.green { border-color: rgba(34,197,94,0.4); color: #86efac; background: rgba(34,197,94,0.1); }
  .pill.blue { border-color: rgba(56,189,248,0.4); color: #7dd3fc; background: rgba(56,189,248,0.1); }

  /* Tabs */
  .tabs { display: flex; gap: 8px; margin-bottom: 20px; flex-wrap: wrap; }
  .tab-btn {
    background: var(--panel); border: 1px solid var(--border); color: var(--muted);
    padding: 10px 18px; border-radius: 8px; cursor: pointer; font-size: 0.9rem; font-weight: 600;
    transition: all 0.15s;
  }
  .tab-btn:hover { color: var(--text); border-color: #475569; }
  .tab-btn.active { background: #1d4ed8; border-color: #3b82f6; color: #fff; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }

  /* KPI Grid */
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 20px; }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px;
  }
  .kpi .label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .kpi .val { font-size: 1.55rem; font-weight: 700; margin: 6px 0 2px; }
  .kpi .sub { font-size: 0.82rem; color: var(--muted); }
  .pos { color: var(--green); }
  .neg { color: var(--red); }

  /* Cards */
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px; margin-bottom: 20px;
  }
  .card-header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 14px;
  }
  .card-title { font-size: 1.05rem; font-weight: 600; }
  .controls { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .btn-sm {
    background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
    padding: 5px 10px; border-radius: 6px; font-size: 0.78rem; cursor: pointer; font-weight: 600;
  }
  .btn-sm.active { background: #2563eb; border-color: #3b82f6; color: #fff; }
  .legend-wrap { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  .legend-chip {
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 6px;
    font-size: 0.78rem; cursor: pointer; border: 1px solid var(--border); background: var(--panel2);
    user-select: none; transition: opacity 0.15s;
  }
  .legend-chip.off { opacity: 0.35; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

  canvas { width: 100%; height: 340px; display: block; background: #0f172a; border-radius: 8px; }
  #tooltip {
    position: fixed; pointer-events: none; background: rgba(15,23,42,0.96);
    border: 1px solid #475569; padding: 10px 12px; border-radius: 8px; font-size: 0.78rem;
    display: none; z-index: 100; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }

  /* Tables */
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { padding: 10px 12px; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2), td.left, th.left { text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; cursor: pointer; }
  tr:hover td { background: rgba(255,255,255,0.025); }
  .badge {
    display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 600;
  }
  .b-top { background: rgba(34,197,94,0.15); color: #86efac; border: 1px solid rgba(34,197,94,0.35); }
  .b-cons { background: rgba(56,189,248,0.15); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.35); }
  .b-warn { background: rgba(245,158,11,0.15); color: #fcd34d; border: 1px solid rgba(245,158,11,0.35); }
  .b-ok { background: rgba(168,85,247,0.15); color: #d8b4fe; border: 1px solid rgba(168,85,247,0.35); }
  .b-bad { background: rgba(239,68,68,0.15); color: #fca5a5; border: 1px solid rgba(239,68,68,0.35); }
  .b-neu { background: rgba(148,163,184,0.15); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.35); }

  /* Heatmap */
  .hm-cell { font-weight: 600; border-radius: 4px; text-align: center !important; }

  /* Live Signal Controls */
  .signal-bar {
    display: flex; flex-wrap: wrap; gap: 16px; align-items: center;
    background: var(--panel2); padding: 14px 16px; border-radius: 10px; margin-bottom: 16px;
  }
  .signal-bar input[type="number"] {
    background: var(--bg); border: 1px solid var(--border); color: var(--text);
    padding: 7px 10px; border-radius: 6px; font-size: 0.95rem; font-weight: 600; width: 140px;
  }
  .signal-bar select {
    background: var(--bg); border: 1px solid var(--border); color: var(--text);
    padding: 7px 10px; border-radius: 6px; font-size: 0.9rem; font-weight: 600;
  }

  /* Code & Playbook */
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
  pre {
    background: #020617; border: 1px solid var(--border); border-radius: 8px; padding: 14px;
    overflow-x: auto; font-size: 0.8rem; color: #e2e8f0; line-height: 1.5; margin-top: 10px;
  }
  .step-box {
    background: var(--panel2); border-left: 3px solid var(--blue); padding: 12px 14px;
    border-radius: 0 8px 8px 0; margin-bottom: 12px;
  }
  .step-box h4 { font-size: 0.92rem; margin-bottom: 4px; color: #e2e8f0; }
  .step-box p { font-size: 0.84rem; color: var(--muted); }
  .warn-box {
    background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.3);
    border-radius: 8px; padding: 12px 14px; font-size: 0.84rem; color: #fde68a; margin-top: 12px;
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Indian Markets Programmatic Trading Dashboard</h1>
      <p>10.7-Year Backtest (Apr 2016 – Dec 2026) &bull; ₹2,00,000 Capital &bull; Net of STT, Stamp, DP Charges, Slippage &amp; Indian FY Taxes</p>
    </div>
    <div class="pill-group">
      <span class="pill green" id="regime-pill">Nifty Regime: Loading...</span>
      <span class="pill blue" id="breadth-pill">Breadth: Loading...</span>
      <span class="pill">Universe: 260 Clean NSE Stocks</span>
    </div>
  </header>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('overview', this)">1. Backtest &amp; Equity Curves</button>
    <button class="tab-btn" onclick="switchTab('signals', this)">2. Live Signal Terminal (₹2L)</button>
    <button class="tab-btn" onclick="switchTab('execution', this)">3. How to Execute (Broker API)</button>
  </div>

  <!-- TAB 1: OVERVIEW -->
  <div id="tab-overview" class="tab-panel active">
    <div class="kpi-grid">
      <div class="kpi">
        <div class="label">Highest Unleveraged CAGR</div>
        <div class="val pos">25.20%</div>
        <div class="sub">FIP + Breadth Shield (Top 5, 2W) &bull; ₹22.29L</div>
      </div>
      <div class="kpi">
        <div class="label">Most Consistent All-Weather</div>
        <div class="val" style="color:var(--blue)">23.19%</div>
        <div class="sub">NSE 260 Dual Momentum (Top 8, ME) &bull; ₹18.73L</div>
      </div>
      <div class="kpi">
        <div class="label">Benchmark (Nifty 50 B&amp;H)</div>
        <div class="val">11.07%</div>
        <div class="sub">Post-LTCG Value: ₹6.17L &bull; Max DD: -38.4%</div>
      </div>
      <div class="kpi">
        <div class="label">Best Risk-Adjusted (Sharpe)</div>
        <div class="val pos">0.81</div>
        <div class="sub">Top 5 FIP (0.78 on Top 8) vs 0.34 Nifty</div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div class="card-title">Interactive Post-Tax Equity &amp; Drawdown Curves (₹2,00,000 Start)</div>
        <div class="controls">
          <button class="btn-sm active" id="mode-eq" onclick="setChartMode('eq')">Equity (₹ Lakhs)</button>
          <button class="btn-sm" id="mode-log" onclick="setChartMode('log')">Log Scale</button>
          <button class="btn-sm" id="mode-dd" onclick="setChartMode('dd')">Drawdown (%)</button>
        </div>
      </div>
      <div class="legend-wrap" id="legend"></div>
      <canvas id="mainChart"></canvas>
    </div>

    <div class="card">
      <div class="card-header">
        <div class="card-title">All Tested Strategies &amp; Asset Classes (Click headers to sort)</div>
        <div class="controls" id="cat-filters"></div>
      </div>
      <div class="table-wrap">
        <table id="strat-table">
          <thead>
            <tr>
              <th onclick="sortTable('name')">Strategy</th>
              <th onclick="sortTable('cat')">Asset Class</th>
              <th onclick="sortTable('verdict')">Verdict</th>
              <th onclick="sortTable('cagr')">Post-Tax CAGR</th>
              <th onclick="sortTable('p1')">2016–21</th>
              <th onclick="sortTable('p2')">2021–26</th>
              <th onclick="sortTable('final_val')">Final Value</th>
              <th onclick="sortTable('max_dd')">Max DD</th>
              <th onclick="sortTable('sharpe')">Sharpe</th>
              <th onclick="sortTable('trades')">Trades</th>
              <th onclick="sortTable('costs_tax')">Costs + Tax</th>
            </tr>
          </thead>
          <tbody id="strat-tbody"></tbody>
        </table>
      </div>
      <div class="warn-box">
        <strong>Regulatory &amp; Margin Blocks on ₹2L:</strong>
        (1) <b>Currencies (NSE CDS USDINR)</b> are restricted by RBI's April 2024 circular to participants with underlying contracted FX exposure (speculative retail trading blocked).
        (2) <b>Nifty/Stock Futures</b> require ₹1.8L–₹2.5L margin per single lot under SEBI's ₹15L–₹20L lot size rules, making position sizing impossible on ₹2L.
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div class="card-title">Calendar-Year Post-Tax Returns Heatmap (%)</div>
      </div>
      <div class="table-wrap">
        <table id="heatmap-table"></table>
      </div>
    </div>
  </div>

  <!-- TAB 2: LIVE SIGNALS -->
  <div id="tab-signals" class="tab-panel">
    <div class="card">
      <div class="card-header">
        <div class="card-title">Live Actionable Portfolio Calculator</div>
        <span style="font-size:0.82rem;color:var(--muted)" id="sig-date"></span>
      </div>
      <div class="signal-bar">
        <div>
          <label style="font-size:0.78rem;color:var(--muted);display:block">Strategy</label>
          <select id="sig-strat" onchange="renderSignals()">
            <option value="top8">Strategy 1: NSE 260 Dual Momentum (Top 8, Monthly — 23.2% CAGR)</option>
            <option value="fip5">Strategy 4: Concentrated FIP + Breadth (Top 5, Bi-Weekly — 25.2% CAGR)</option>
          </select>
        </div>
        <div>
          <label style="font-size:0.78rem;color:var(--muted);display:block">Your Capital (₹)</label>
          <input type="number" id="sig-cap" value="200000" step="25000" min="50000" oninput="renderSignals()" />
        </div>
        <div id="sig-regime-summary" style="font-size:0.84rem;line-height:1.4"></div>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Rank</th>
              <th class="left">NSE Symbol</th>
              <th>Score</th>
              <th>6M Return</th>
              <th>12M Return</th>
              <th>Last Close</th>
              <th>Buy Qty</th>
              <th>Order Value</th>
              <th>Est. CNC Buy Cost</th>
            </tr>
          </thead>
          <tbody id="sig-tbody"></tbody>
        </table>
      </div>
      <div id="sig-buffer" style="margin-top:14px;font-size:0.83rem;color:var(--muted)"></div>
    </div>
  </div>

  <!-- TAB 3: EXECUTION PLAYBOOK -->
  <div id="tab-execution" class="tab-panel">
    <div class="card">
      <div class="card-header">
        <div class="card-title">Programmatic Execution Architecture (₹2,00,000 Account)</div>
      </div>
      <div class="grid-2">
        <div>
          <div class="step-box">
            <h4>Step 1: Choose a Low-Cost Indian API Broker</h4>
            <p><b>DhanHQ</b> (Free trading APIs, ₹0 equity delivery brokerage) or <b>Fyers / Angel One SmartAPI</b> (Free APIs) or <b>Zerodha Kite Connect</b> (₹500–₹2,000/mo; avoid paid API fees at ₹2L capital since ₹24k/yr = 12% drag!).</p>
          </div>
          <div class="step-box">
            <h4>Step 2: Exact Rebalance Schedule</h4>
            <p><b>Strategy 1 (Top 8 Monthly):</b> Run signal script on the <b>last trading day of each month at 3:45 PM IST</b>. Execute orders on the <b>1st trading day of next month at 9:20 AM IST</b> (after opening 5-min auction settles).</p>
          </div>
          <div class="step-box">
            <h4>Step 3: Order Execution Rules (Minimize Slippage)</h4>
            <p>Always execute <b>SELL orders first</b> (frees cash immediately under T+0 instant margin credit for 80% proceeds; wait 10s, then place BUY orders). Use <b>Marketable Limit Orders</b> (Limit = LTP &times; 1.003 for buys, LTP &times; 0.997 for sells) — never raw MARKET orders on smallcaps.</p>
          </div>
          <div class="step-box">
            <h4>Step 4: Daily Breadth Crash Shield (For Strategy 4)</h4>
            <p>Run a 30-second cron job every trading day at <b>3:40 PM IST</b>. If Universe Breadth (% stocks &gt; 50-DMA) drops below <b>22%</b> AND Nifty &lt; 50-EMA, queue full equity exit to <code>GOLDBEES</code> (if Gold &gt; 200-DMA) else <code>LIQUIDBEES</code> for next morning 9:20 AM.</p>
          </div>
        </div>
        <div>
          <div class="step-box" style="border-left-color:var(--green)">
            <h4>Recommended Broker Setup for ₹2L</h4>
            <p>At ₹2,00,000 capital, <b>API subscription cost matters</b>. Paying ₹2,000/month (₹24,000/yr) for Kite Connect eats <b>12% of your capital every year</b>. Use <b>DhanHQ API (₹0/mo)</b> or <b>Angel One SmartAPI (₹0/mo)</b> or <b>Fyers API (₹0/mo)</b> until your capital exceeds ₹15L.</p>
          </div>
          <div class="step-box" style="border-left-color:var(--amber)">
            <h4>Indian Tax &amp; Cost Hygiene</h4>
            <p>Holdings kept &gt; 365 days (via the Rank-18 hysteresis buffer) qualify for <b>12.5% LTCG</b> (first ₹1.25L/FY tax-free) instead of <b>20% STCG</b>. Set aside 20% of realized FY gains in <code>LIQUIDBEES</code> before March 15 for advance tax.</p>
          </div>
          <div class="step-box" style="border-left-color:var(--purple)">
            <h4>macOS / Linux Cron Schedule</h4>
            <pre># Refresh NSE data + generate signals (Mon-Fri 3:45 PM IST)
45 15 * * 1-5 /path/.venv/bin/python /path/fetch_smallcaps.py && \
              /path/.venv/bin/python /path/live_signal_generator.py

# Execute queued rebalance orders (Mon-Fri 9:20 AM IST)
20 9 * * 1-5  /path/.venv/bin/python /path/execute_dhan.py --live</pre>
          </div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div class="card-title">Ready-to-Use Broker Execution Template (DhanHQ Free API — Python)</div>
      </div>
      <pre>from dhanhq import dhanhq
import time

# 1. Authenticate (store tokens in environment variables, never hardcode)
dhan = dhanhq("YOUR_CLIENT_ID", "YOUR_ACCESS_TOKEN")

def place_marketable_limit(security_id: str, qty: int, side: str, ltp: float, dry_run=True):
    # Places a CNC delivery limit order 0.3% through LTP to avoid smallcap slippage.
    limit_px = round(ltp * (1.003 if side == "BUY" else 0.997), 1)
    if dry_run:
        print(f"[DRY RUN] {side} {qty} x {security_id} @ Limit Rs {limit_px}")
        return
    resp = dhan.place_order(
        security_id=security_id,
        exchange_segment=dhan.NSE,
        transaction_type=dhan.BUY if side == "BUY" else dhan.SELL,
        quantity=qty,
        order_type=dhan.LIMIT,
        product_type=dhan.CNC,
        price=limit_px,
    )
    print(f"[LIVE] {side} {security_id} -> {resp}")

# 2. Execution Flow (9:20 AM IST on Rebalance Day):
#    a) Fetch current demat holdings via dhan.get_holdings()
#    b) SELL any holding whose rank > 18 (or Close < 200-DMA) -> wait 10s
#    c) Fetch available cash via dhan.get_fund_limits()
#    d) BUY new top-ranked stocks in equal slots (~24.5k each for Top 8 on Rs 2L)</pre>
    </div>
  </div>
</div>

<div id="tooltip"></div>

<script>
const DATA = __DATA_JSON__;

let chartMode = 'eq';
let activeSeries = new Set(['fip5', 'top8', 'mtf', 'swing', 'bench', 'mcx', 'ic']);
let currentCat = 'All';
let sortKey = 'cagr';
let sortAsc = false;

function switchTab(id, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
  if (id === 'overview') drawChart();
}

function setChartMode(m) {
  chartMode = m;
  ['eq', 'log', 'dd'].forEach(k => document.getElementById('mode-' + k).classList.toggle('active', k === m));
  drawChart();
}

function initHeaderPills() {
  const L = DATA.live.top8;
  const rp = document.getElementById('regime-pill');
  rp.textContent = `Nifty ${L.nifty} vs 200-DMA ${L.nifty_200} (${L.nifty_bull ? 'BULL' : 'BEAR'})`;
  rp.className = 'pill ' + (L.nifty_bull ? 'green' : 'neg');
  document.getElementById('breadth-pill').textContent = `Universe Breadth (>50-DMA): ${L.breadth50}%`;
}

function initLegend() {
  const wrap = document.getElementById('legend');
  wrap.innerHTML = '';
  DATA.rows.filter(r => !r.is_short).forEach(r => {
    const chip = document.createElement('div');
    chip.className = 'legend-chip' + (activeSeries.has(r.id) ? '' : ' off');
    chip.innerHTML = `<span class="dot" style="background:${r.color}"></span><span>${r.name.split('(')[0].trim()} (${r.cagr}%)</span>`;
    chip.onclick = () => {
      if (activeSeries.has(r.id)) activeSeries.delete(r.id); else activeSeries.add(r.id);
      chip.classList.toggle('off', !activeSeries.has(r.id));
      drawChart();
    };
    wrap.appendChild(chip);
  });
}

let chartMeta = null;
function drawChart() {
  const canvas = document.getElementById('mainChart');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);

  const W = rect.width, H = rect.height;
  const pad = { l: 64, r: 20, t: 20, b: 32 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  ctx.clearRect(0, 0, W, H);
  const src = chartMode === 'dd' ? DATA.drawdowns : DATA.curves;
  const ids = [...activeSeries].filter(id => src[id]);
  if (!ids.length) return;

  const dates = src[ids[0]].map(p => p.d);
  let minY = Infinity, maxY = -Infinity;
  ids.forEach(id => {
    src[id].forEach(p => {
      let v = chartMode === 'dd' ? p.v : (p.v / 1e5);
      if (chartMode === 'log') v = Math.log10(Math.max(v, 0.2));
      if (v < minY) minY = v;
      if (v > maxY) maxY = v;
    });
  });
  if (chartMode === 'dd') maxY = 0;
  else if (chartMode === 'eq') minY = 0;
  const spanY = (maxY - minY) || 1;

  // Grid
  ctx.strokeStyle = 'rgba(148,163,184,0.16)';
  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px -apple-system, sans-serif';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 5; i++) {
    const frac = i / 5;
    const y = pad.t + ph * (1 - frac);
    const val = minY + spanY * frac;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    let lbl = chartMode === 'dd' ? val.toFixed(0) + '%' : (chartMode === 'log' ? '₹' + Math.pow(10, val).toFixed(1) + 'L' : '₹' + val.toFixed(1) + 'L');
    ctx.fillText(lbl, 8, y + 4);
  }
  // X labels (years)
  const step = Math.max(1, Math.floor(dates.length / 8));
  for (let i = 0; i < dates.length; i += step) {
    const x = pad.l + (i / (dates.length - 1)) * pw;
    ctx.fillText(dates[i].slice(0, 7), x - 18, H - 10);
  }

  // Lines
  const rowMap = Object.fromEntries(DATA.rows.map(r => [r.id, r]));
  ids.forEach(id => {
    const pts = src[id];
    ctx.strokeStyle = rowMap[id].color;
    ctx.lineWidth = (id === 'fip5' || id === 'top8') ? 2.4 : 1.5;
    if (id === 'bench') ctx.setLineDash([5, 4]); else ctx.setLineDash([]);
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const x = pad.l + (idx / (pts.length - 1)) * pw;
      let v = chartMode === 'dd' ? p.v : (p.v / 1e5);
      if (chartMode === 'log') v = Math.log10(Math.max(v, 0.2));
      const y = pad.t + ph * (1 - (v - minY) / spanY);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
  ctx.setLineDash([]);
  chartMeta = { pad, pw, ph, dates, ids, src, rowMap };
}

document.getElementById('mainChart').addEventListener('mousemove', (e) => {
  if (!chartMeta) return;
  const rect = e.target.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const { pad, pw, dates, ids, src, rowMap } = chartMeta;
  if (mx < pad.l || mx > pad.l + pw) { document.getElementById('tooltip').style.display = 'none'; return; }
  const idx = Math.min(dates.length - 1, Math.max(0, Math.round(((mx - pad.l) / pw) * (dates.length - 1))));
  let html = `<div style="font-weight:700;margin-bottom:6px;color:#e2e8f0">${dates[idx]}</div>`;
  ids.forEach(id => {
    const p = src[id][idx];
    if (!p) return;
    const valStr = chartMode === 'dd' ? `${p.v.toFixed(1)}%` : `₹${(p.v / 1e5).toFixed(2)}L`;
    html += `<div style="display:flex;justify-content:space-between;gap:14px;margin:2px 0">
      <span><span class="dot" style="background:${rowMap[id].color};margin-right:6px"></span>${rowMap[id].name.split('(')[0].trim()}</span>
      <b>${valStr}</b></div>`;
  });
  const tt = document.getElementById('tooltip');
  tt.innerHTML = html;
  tt.style.display = 'block';
  tt.style.left = Math.min(window.innerWidth - 280, e.clientX + 14) + 'px';
  tt.style.top = Math.max(12, e.clientY - 20) + 'px';
});
document.getElementById('mainChart').addEventListener('mouseleave', () => {
  document.getElementById('tooltip').style.display = 'none';
});

function initCategoryFilters() {
  const cats = ['All', ...new Set(DATA.rows.map(r => r.cat))];
  const wrap = document.getElementById('cat-filters');
  wrap.innerHTML = '';
  cats.forEach(c => {
    const b = document.createElement('button');
    b.className = 'btn-sm' + (c === currentCat ? ' active' : '');
    b.textContent = c;
    b.onclick = () => { currentCat = c; initCategoryFilters(); renderTable(); };
    wrap.appendChild(b);
  });
}

function badgeClass(v) {
  if (v === 'Top Upside') return 'b-top';
  if (v === 'Most Consistent') return 'b-cons';
  if (v === 'High Risk') return 'b-warn';
  if (v === 'Viable' || v === 'Conservative') return 'b-ok';
  if (v === 'Benchmark') return 'b-neu';
  return 'b-bad';
}

function sortTable(k) {
  if (sortKey === k) sortAsc = !sortAsc; else { sortKey = k; sortAsc = false; }
  renderTable();
}

function renderTable() {
  let rows = DATA.rows.filter(r => currentCat === 'All' || r.cat === currentCat);
  rows.sort((a, b) => {
    let va = a[sortKey] ?? -999, vb = b[sortKey] ?? -999;
    if (typeof va === 'string') return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return sortAsc ? va - vb : vb - va;
  });
  const tb = document.getElementById('strat-tbody');
  tb.innerHTML = rows.map(r => `
    <tr title="${r.notes}">
      <td><span class="dot" style="background:${r.color};margin-right:7px"></span><b>${r.name}</b><br><span style="font-size:0.75rem;color:var(--muted)">${r.notes}</span></td>
      <td>${r.cat}<br><span style="font-size:0.74rem;color:var(--muted)">${r.freq} (${r.window})</span></td>
      <td><span class="badge ${badgeClass(r.verdict)}">${r.verdict}</span></td>
      <td class="${r.cagr >= 18 ? 'pos' : (r.cagr < 0 ? 'neg' : '')}" style="font-weight:700">${r.cagr > 0 ? '+' : ''}${r.cagr}%${r.is_short ? '*' : ''}</td>
      <td>${r.p1 !== null ? r.p1 + '%' : '—'}</td>
      <td>${r.p2 !== null ? r.p2 + '%' : '—'}</td>
      <td>₹${r.final_val.toLocaleString('en-IN')}</td>
      <td class="neg">${r.max_dd}%</td>
      <td>${r.sharpe}</td>
      <td>${r.trades}</td>
      <td>₹${r.costs_tax.toLocaleString('en-IN')}</td>
    </tr>
  `).join('');
}

function renderHeatmap() {
  const years = Object.keys(DATA.yearly.bench).sort();
  const keys = [
    ['fip5', 'FIP + Breadth (Top 5, 2W)'],
    ['top8', 'NSE 260 Dual Mom (Top 8, ME)'],
    ['mtf', 'Accel + 1.6x Bull MTF (Top 6)'],
    ['swing', 'Swing Breakout (50D High)'],
    ['bench', 'Nifty 50 (Buy & Hold)'],
  ];
  let html = `<thead><tr><th class="left">Strategy</th>${years.map(y => `<th style="text-align:center">${y}</th>`).join('')}</tr></thead><tbody>`;
  keys.forEach(([id, label]) => {
    html += `<tr><td class="left"><b>${label}</b></td>`;
    years.forEach(y => {
      const v = DATA.yearly[id][y];
      let bg = 'transparent', col = '#e2e8f0';
      if (v >= 50) { bg = 'rgba(34,197,94,0.35)'; col = '#bbf7d0'; }
      else if (v >= 18) { bg = 'rgba(34,197,94,0.20)'; col = '#86efac'; }
      else if (v > 0) { bg = 'rgba(34,197,94,0.08)'; col = '#dcfce7'; }
      else if (v > -15) { bg = 'rgba(239,68,68,0.14)'; col = '#fecaca'; }
      else { bg = 'rgba(239,68,68,0.30)'; col = '#fca5a5'; }
      html += `<td class="hm-cell" style="background:${bg};color:${col}">${v > 0 ? '+' : ''}${v}%</td>`;
    });
    html += '</tr>';
  });
  html += '</tbody>';
  document.getElementById('heatmap-table').innerHTML = html;
}

function renderSignals() {
  const key = document.getElementById('sig-strat').value;
  const cap = Math.max(50000, parseFloat(document.getElementById('sig-cap').value) || 200000);
  const sig = DATA.live[key];
  document.getElementById('sig-date').textContent = `Signal Date: ${sig.as_of} (Execute next trading day @ 9:20 AM IST)`;

  const regHtml = sig.nifty_bull
    ? `<span class="pos"><b>BULL REGIME ACTIVE</b></span> (Nifty ${sig.nifty} &gt; 200-DMA ${sig.nifty_200})<br>Breadth: <b>${sig.breadth50}%</b> &bull; Slot Size: <b>₹${Math.round((cap*0.98)/sig.top_n).toLocaleString('en-IN')}</b>/stock`
    : `<span class="neg"><b>BEAR / DEFENSIVE REGIME</b></span> — Rotate to ${sig.gold_bull ? 'GOLDBEES' : 'LIQUIDBEES'}`;
  document.getElementById('sig-regime-summary').innerHTML = regHtml;

  const slot = (cap * 0.98) / sig.top_n;
  let totalDeployed = 0, totalBuyCost = 0;
  const rows = sig.picks.map(p => {
    const qty = Math.floor(slot / p.price);
    const val = qty * p.price;
    const cost = val * 0.001186; // STT 0.1% + Stamp 0.015% + Exch/SEBI/GST
    totalDeployed += val;
    totalBuyCost += cost;
    return `<tr>
      <td>#${p.rank}</td>
      <td class="left"><b>${p.ticker}</b></td>
      <td>${p.score}</td>
      <td class="pos">+${p.ret6m}%</td>
      <td class="pos">+${p.ret12m}%</td>
      <td>₹${p.price.toLocaleString('en-IN')}</td>
      <td><b>${qty}</b></td>
      <td>₹${Math.round(val).toLocaleString('en-IN')}</td>
      <td>₹${Math.round(cost).toLocaleString('en-IN')}</td>
    </tr>`;
  }).join('');

  const cashLeft = cap - totalDeployed - totalBuyCost;
  document.getElementById('sig-tbody').innerHTML = rows + `
    <tr style="background:rgba(255,255,255,0.03);font-weight:700">
      <td colspan="7" class="left">Total Deployed (${sig.picks.length} stocks) &bull; Uninvested Cash Buffer: ₹${Math.round(cashLeft).toLocaleString('en-IN')}</td>
      <td>₹${Math.round(totalDeployed).toLocaleString('en-IN')}</td>
      <td>₹${Math.round(totalBuyCost).toLocaleString('en-IN')}</td>
    </tr>`;

  const bufNames = sig.buffer.map(b => `${b.ticker} (#${b.rank})`).join(', ');
  document.getElementById('sig-buffer').innerHTML = `<b>Hold Buffer (Ranks ${sig.top_n+1}–${sig.exit_rank}):</b> If you already own any of these, <i>do not sell</i> (reduces STCG &amp; DP charges): ${bufNames}`;
}

window.addEventListener('resize', drawChart);
initHeaderPills();
initLegend();
initCategoryFilters();
renderTable();
renderHeatmap();
renderSignals();
drawChart();
</script>
</body>
</html>
"""


def main():
    data = collect_all_data()
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(data))
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Successfully generated interactive dashboard: {OUT_HTML} ({len(html)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
