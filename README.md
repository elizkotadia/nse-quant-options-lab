# Indian Markets Programmatic Trading & Options Quant Terminal (₹2L Backtest)

**Live Dashboard:** https://elizkotadia.github.io/nse-quant-options-lab/

Live, interactive quantitative trading dashboard & backtesting suite built specifically for **Indian NSE Markets (₹2,00,000 capital)**, net of exact Indian CNC/F&O brokerage, STT, stamp duty, CDSL DP charges, bid-ask slippage, and Indian FY taxes (20% STCG / 12.5% LTCG / 30% F&O Business Income Tax).

## Features
- **19 Backtested Strategies (10.7 Years, 2016–2026):** Equity Quant Momentum (260 NSE stocks), Swing Breakout, Sector ETF Rotation, MCX Commodities, Intraday 15m ORB, and **11 Real India VIX-Calibrated Options Strategies** (Deep-ITM Trend Riders, Debit Spreads, Weekly/Monthly Credit Spreads, VIX-Filtered Iron Condors, Pullback Put Spreads, Ratio Backspreads, and Collateral-Pledged Hybrids).
- **Interactive Options Quant Lab:** Real-time Black-Scholes Payoff + Greeks Visualizer and Directional Hit-Rate Edge Simulator.
- **Live Signal Terminal:** Daily NSE Equity Momentum picks + Live Nifty Options strikes sized for your exact capital.
- **Zero-Cost Auto-Updating GitHub Pages:** Includes `.github/workflows/update-data.yml` to refresh NSE & India VIX data every weekday at 4:00 PM IST automatically.

## Host Live on GitHub Pages (3 Steps)
```bash
git init
git add .
git commit -m "Initial Indian Quant Terminal & Options Lab"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```
Then on GitHub:
1. Go to **Settings → Pages → Build and deployment → Source: Deploy from a branch**.
2. Select branch **`main`** and folder **`/docs`**, then click **Save**.
3. Go to **Actions** tab and enable workflows — your dashboard will now auto-update with fresh NSE & India VIX signals every weekday at 4:00 PM IST!
