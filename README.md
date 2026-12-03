# MarketPilot AI

**MarketPilot AI** is a modular algorithmic trading research and **PAPER-TRADING ONLY** platform built in Python for Windows 11.

> **IMPORTANT COMPLIANCE & SAFETY ARCHITECTURE**
> - **Two Strictly Isolated Paths:**
>   - **Path A — Personal Market Analysis (`run_personal_analysis_cycle`):** Read-only technical & options research across `DemoMarketData`, `HistoricalCSVMarketData`, `UserProvidedMarketData`, `ZerodhaAnalysisAdapter`, `MCXMarketData`, and `CoinDCXMarketData`. **Never calls `PaperBroker.open()`.**
>   - **Path B — Historical / Demo Paper Trading (`run_paper_trading_cycle`):** Simulated order execution via `PaperBroker` strictly limited to `DEMO DATA` and authorized `HISTORICAL DATA` / `USER PROVIDED` CSV datasets. Any attempt to pass Zerodha live data or restricted live feeds into `PaperBroker` is rejected, audited in SQLite, and never falls back silently.
> - **No Live Real-Money Execution:** `DisabledLiveExecutionAdapter` permanently blocks live broker order placement.
> - **No Profit Guarantees:** Indicator confidence scores and AI/ML outputs summarize historical patterns only and are **not** probabilities of profit.

---

## Zerodha Kite Connect Compliance Rules

Per Zerodha Kite Connect API Terms & Conditions (`https://www.kite.trade/terms/`, `https://kite.trade/docs/connect/v3/`):
- Zerodha does **not** offer a sandbox / virtual paper-trading environment, and using live Kite market data in virtual/mock/paper-trading applications or redistributing live exchange feeds is restricted.
- Therefore `ZerodhaAnalysisAdapter` sets `paper_trading_permitted = False`, requires `ZERODHA_PERSONAL_ANALYSIS_ONLY=true` alongside valid `KITE_API_KEY` and `KITE_ACCESS_TOKEN` for personal read-only analysis, and is **architecturally barred from `PaperBroker`**.
- Live Kite `/quote` responses provide LTP, depth, volume, and OI—**not** IV, Greeks, or OI change. Unavailable fields remain `None` and are never fabricated.

---

## Markets & Adapters

| Adapter | Data Status | Markets | PaperBroker Permitted | Notes |
|---|---|---|---|---|
| `DemoMarketData` | `DEMO DATA` | NIFTY 50, SENSEX, MCX Crude Oil, BTC/INR | Yes | Deterministic synthetic candles & indicative options |
| `HistoricalCSVMarketData` | `HISTORICAL DATA` | All 4 markets (`data/samples/`) | Yes | Batch historical OHLCV CSVs |
| `UserProvidedMarketData` | `HISTORICAL DATA` | User CSVs (`data/imports/`) | Yes | User-supplied CSV exports |
| `ZerodhaAnalysisAdapter` | `LIVE DATA` / `ACCESS RESTRICTED` | NIFTY 50, SENSEX | **No** | Personal analysis only; requires Kite creds & ack |
| `MCXMarketData` | `LIVE DATA` / `ACCESS RESTRICTED` | MCX `CRUDEOIL` (100 bbl) / `CRUDEOILM` (10 bbl) | **No** | Never substitutes WTI/Brent benchmarks |
| `CoinDCXMarketData` | `LIVE DATA` | Bitcoin (`BTCINR` / `I-BTC_INR`) | **No** | Public ticker, candles, `/market_data/orderbook`, optional read-only balances (withdrawals disabled) |

---

## 14-Section Streamlit Dashboard

1. **Market Overview** (separate Path A analysis vs Path B paper KPIs)
2. **NIFTY 50 Analysis** (`Nifty50Analyzer`)
3. **SENSEX Analysis** (`SensexAnalyzer`)
4. **Indian Options Research** (`IndianOptionsResearcher`: PCR, Max Pain, OI clusters, Greeks/IV non-fabrication)
5. **MCX Crude Oil** (`MCXMarketData` contract metadata & hours)
6. **Bitcoin** (`CoinDCXMarketData` & orderbook depth)
7. **AI Market Intelligence** (Regime, trend, vol forecast, pattern similarity, walk-forward validation)
8. **Historical Backtesting** (Strictly causal bar-by-bar simulator with costs & slippage)
9. **Paper Trading** (Source-gated `PaperBroker`)
10. **Portfolio Analytics** (Win rate, profit factor, max drawdown, avg R:R, daily & strategy reports)
11. **Telegram Alerts** (Source & mode-labelled alerts + test command)
12. **Data Source Status** (Provenance, permissions, freshness, & error matrix)
13. **Risk Monitor** (0.5% risk/trade, 2% daily kill switch, max 2 open, 1:2 R:R, anti-tilt, audit log)
14. **System Health** (Safety lock verification & feed status)

---

## Quick Start on Windows 11

### One-Click Startup & Shutdown
1. Double-click **`start_marketpilot.bat`** (or run `.\scripts\start_marketpilot.ps1`).
2. Open **http://localhost:8501**.
3. Double-click **`stop_marketpilot.bat`** (or run `.\scripts\stop_marketpilot.ps1`) to shut down cleanly.

### Windows PowerShell Commands
```powershell
cd "d:\AI Bot"
.\.venv\Scripts\python.exe -m marketpilot.app export-samples
.\.venv\Scripts\python.exe -m marketpilot.app health
.\.venv\Scripts\python.exe -m marketpilot.app analyze --mode DEMO
.\.venv\Scripts\python.exe -m marketpilot.app scan --mode DEMO
.\.venv\Scripts\python.exe -m marketpilot.app backtest --instrument BTCINR --mode DEMO
.\.venv\Scripts\python.exe -m streamlit run marketpilot\dashboard\app.py
```

### Run Automated Tests
```powershell
cd "d:\AI Bot"
.\.venv\Scripts\python.exe -m pytest -v tests\
```

---

## Deploy on Render

This repository includes [render.yaml](render.yaml), [.streamlit/config.toml](.streamlit/config.toml), and [.python-version](.python-version) for deploying the Streamlit dashboard on Render.

### Option A: Blueprint Deploy (Recommended)
1. Push this project to a GitHub or GitLab repository (ensure `.env` is **not** committed; `.gitignore` excludes it).
2. In the Render Dashboard, click **New -> Blueprint** and select your repository.
3. Render automatically reads `render.yaml`, installs `requirements.txt` on Python `3.12.8`, probes `/_stcore/health`, and launches Streamlit bound to `0.0.0.0:$PORT`.

### Option B: Manual Web Service Settings
- **Runtime:** `Python 3` (`PYTHON_VERSION=3.12.8`)
- **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
- **Start Command:** `streamlit run marketpilot/dashboard/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false`
- **Health Check Path:** `/_stcore/health`

### Important Render Notes
- **Compliance on Public URLs:** Do **not** enable `ZERODHA_PERSONAL_ANALYSIS_ONLY=true` or put `KITE_*` credentials on a public Render URL—Zerodha Kite Connect terms forbid redistributing live exchange data to public/multi-user websites. Keep Render in `DEMO` or `HISTORICAL_CSV` mode unless hosted strictly privately for personal use.
- **SQLite Persistence:** Render's **Free** tier uses an ephemeral filesystem (simulated trades in `data/marketpilot.db` reset on redeploy/sleep). On **Starter+** paid plans, uncomment the `disk` block in `render.yaml` (`mountPath: /var/data`) and set `MARKETPILOT_DB_PATH=/var/data/marketpilot.db`.

---

## API & Telegram Setup Instructions

1. **Telegram:** Create a bot via `@BotFather`, copy `.env.example` to `.env`, set `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, and `TELEGRAM_ENABLED=true`, then run `.\scripts\test_telegram.ps1`.
2. **CoinDCX (Public Read-Only):** Public ticker, candles, and orderbook depth work without API keys. Optional balance inspection requires `COINDCX_API_KEY` & `COINDCX_API_SECRET` with read-only permissions (never enable withdrawal or trading).
3. **Zerodha Kite Connect (Personal Analysis Only):** Requires paid Kite Connect subscription (`KITE_API_KEY`, daily `KITE_ACCESS_TOKEN`) and setting `ZERODHA_PERSONAL_ANALYSIS_ONLY=true` in `.env`. Never commit `.env` or share secrets/OTPs/PINs.

---

## Compliance Limitations & Known Issues

1. **No Zerodha Paper Trading:** Live Zerodha Kite feeds are strictly barred from `PaperBroker` under Kite Connect terms; use `DEMO DATA` or authorized `HISTORICAL DATA` CSVs for simulated trading.
2. **No Live Greeks/OI-Change in Kite `/quote`:** Live option chains from Kite omit IV/Greeks/OI change; those remain `None` unless an authorized calculation source is added.
3. **MCX Crude Oil Live Access:** Requires authorized MCX feed access; WTI/Brent benchmarks are never substituted.
4. **CoinDCX Spot Shorting:** CoinDCX spot supports buying `BTCINR`; `SHORT` signals are research/simulation only.
5. **Capital ₹10,000–₹50,000 vs Lot Sizes:** Strict `0.5%` max risk per trade rejects fixed-lot F&O trades whose 1-lot SL exceeds `₹50–₹250`, whereas fractional BTC/INR fits within the risk budget.
