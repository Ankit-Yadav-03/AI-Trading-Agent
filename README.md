# AI Trading Agent

A locally-hosted, human-in-the-loop AI trading agent for Indian equity markets (NSE). Built for paper trading via Upstox sandbox while validation is in progress, designed for live trading after sufficient track record.

---

## Regulatory and Risk Notice

> **This software does not guarantee profits or any particular investment result.** Trading and investing involve substantial risk, including the possible loss of the entire capital invested. Signals, analyses, theses, and risk rules produced or enforced by this software may be wrong, incomplete, delayed, or unsuitable for a particular person or market condition.

This project is an experimental research and software tool for personal, educational, and paper-trading use. It is **not** a SEBI-registered investment adviser or research analyst, and it does not by itself constitute a recommendation to buy, sell, or hold a security or investment product. Do not market or present this software as a guaranteed-return, assured-profit, or “advisory” service. If you or a service based on this software provides investment advice or research to others for consideration, solicits clients, or otherwise carries out a regulated activity, obtain appropriate SEBI registration and legal/compliance advice before doing so. SEBI’s public guidance states that acting as an investment adviser without registration is illegal.

Before using the software for real capital:

- Understand the risks, applicable account charges, taxes, exchange and broker rules, and your own financial circumstances.
- Verify all outputs independently and make every investment decision yourself.
- Use only SEBI-recognised market infrastructure and SEBI-registered intermediaries, and do not share credentials or account-control information.
- Do not claim or imply assured/consistent returns, risk-free investing, or performance that has not been independently and accurately verified.
- Comply with broker authorization, consent, data, privacy, cybersecurity, and applicable securities-market requirements.
- Obtain professional legal/tax advice for commercial deployment or publication of signals, recommendations, performance claims, or user-facing services.

SEBI guidance used for this repository notice:

- [SEBI Caution to Investor](https://investor.sebi.gov.in/cautiontoinvestor.html) — including cautions on guaranteed returns, investment advisers, and unregistered entities.
- [SEBI Investor Charter](https://investor.sebi.gov.in/Investor-charter.html) — investor rights, responsibilities, risks, and due diligence.
- [SEBI Legal and Regulations](https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=6&smid=0) — use SEBI's official search/listing to locate the latest consolidated/amended Investment Advisers and Research Analysts regulations.

This section summarizes public guidance for repository users and is not legal advice. Regulations and official guidance can change; consult SEBI publications and qualified counsel for current requirements.

---

## Honest Status

This system is currently in Phase 0 — live validation. It has never executed a trade with real capital. The pipeline runs, LLM signals generate, theses are produced, and Upstox sandbox orders can be placed. None of this guarantees profitability.

---

## What It Does

- Fetches OHLCV data for NSE equity tickers via Upstox API
- Runs three specialist LLM analysis agents (technical, fundamental, macro) using local Ollama models
- Synthesizes signals into a trade thesis via an orchestrator LLM (NVIDIA NIM or Gemini)
- Validates the thesis against hard risk rules (position size, R:R, sector concentration, daily loss limit)
- Presents approved theses to the user for manual approval via a web dashboard
- Places limit + stop-loss orders on Upstox sandbox after human approval
- Reviews closed trades and stores critique in ChromaDB for future RAG retrieval
- Runs automatically on a scheduler during NSE market hours (09:15–15:30 IST)

---

## Architecture

```
DataIngestionAgent
  └─ UpstoxData (OHLCV, fundamentals, sector data)
       ↓
AnalysisAgent × 3  (sequential, never parallel)
  ├─ technical    → qwen2.5:7b via Ollama (Tier 1)
  ├─ fundamental  → qwen2.5:7b via Ollama (Tier 1)
  └─ macro        → llama3.1:8b via Ollama (Tier 1)
       ↓
OrchestratorAgent  → NVIDIA NIM → Gemini Flash → Azure (Tier 2/3)
  └─ RAG from ChromaDB (market-filtered: India only)
  └─ ATR-based price computation (no LLM price hallucination)
       ↓
RiskAgent (pure Python, no LLM)
  └─ conviction gate, position sizing, R:R, sector concentration
       ↓
[Human approves or rejects via dashboard]
       ↓
ExecutionAgent → UpstoxBroker (sandbox or live)
  └─ limit order + SL-M stop order
       ↓
ReviewAgent → ChromaDB memory store
```

**LLM tier routing (verified):**
- Tier 1 (Ollama): technical, fundamental, macro analysis, trade review
- Tier 2a (NVIDIA NIM DeepSeek-R1): orchestrator synthesis
- Tier 2b (Gemini 3.8 Flash): Tier 2a overflow
- Tier 3 (Azure GPT-4o): escalation only — logged with reason on every call

---

## Known Limitations

1. **Signal quality is low.** Technical indicators on daily OHLCV + headline news = weak edge. This is a Phase 1 problem. The LLM wraps weak signals in confident language.
2. **No backtesting.** You have no historical validation of this system's performance. Fix this in Phase 3.
3. **yfinance removed** — Upstox API is the only data source. If access token expires, the system produces no signals.
4. **Access token expires at 3:30 AM IST daily.** Run `generate_token.py` every night before market open.
5. **Sandbox fills are simulated.** Upstox sandbox does not guarantee realistic slippage or fill rates.
6. **LLM hallucination on prices is mitigated** (ATR multiplier approach) but not eliminated entirely.
7. **60-minute cycle** means intraday setups that resolve faster are invisible to the system.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.12 | Tested on 3.12. Use `uv` for environment management. |
| Ollama | Must be running locally. `ollama.com` |
| Upstox account | Developer API access required. `developer.upstox.com` |
| NVIDIA NIM API key | Free tier. `build.nvidia.com` |
| Google Gemini API key | Free tier. `aistudio.google.com` |
| NewsAPI key | Optional. Improves news analysis. `newsapi.org` |
| Azure OpenAI | Optional. Tier 3 escalation only. |

**Ollama models (pull before first run):**
```powershell
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull llama3.1:8b-instruct-q4_K_M
```

---

## Windows 11 Setup

### 1 — Install Python 3.12

Download from `python.org`. During install check **"Add python.exe to PATH"**.

```powershell
python --version
# Python 3.12.x
```

### 2 — Install Ollama

Download from `ollama.com`. After install:

```powershell
ollama pull qwen2.5:7b
ollama pull llama3.1:8B
ollama list
```

Ollama starts automatically at boot after installation.

### 3 — Extract project and create environment

```powershell
cd C:\path\to\trading_agent

uv venv --python 3.12 .venv
.venv\Scripts\activate

uv pip install -r requirements.txt
```

If `uv` is not installed:
```powershell
pip install uv
```

### 4 — Configure .env

```powershell
copy .env.example .env
notepad .env
```

Fill in required values:

```env
# Upstox — required
UPSTOX_API_KEY=your_key
UPSTOX_SECRET_KEY=your_secret
UPSTOX_REDIRECT_URI=http://127.0.0.1:8080/callback
UPSTOX_SANDBOX_TOKEN=your_sandbox_token
UPSTOX_SANDBOX=true

# Set these for TOTP automated daily login (live mode)
UPSTOX_USERNAME=your_mobile_number
UPSTOX_PASSWORD=your_upstox_password
UPSTOX_PIN=your_6digit_pin
UPSTOX_TOTP_SECRET=your_32char_totp_secret

# LLMs — NVIDIA and Gemini required, Azure optional
NVIDIA_API_KEY=your_key
GEMINI_API_KEY=your_key
AZURE_OPENAI_KEY=
AZURE_OPENAI_ENDPOINT=

# News — optional
NEWS_API_KEY=your_key
```

**Do not change** `BROKER`, `DATA_SOURCE`, `MARKET`, `MARKET_TIMEZONE` — they are already set for India.

### 5 — Download NSE instruments mapping

No API key required. Downloads from NSE public assets.

```powershell
python scripts/download_instruments.py
```

Creates `config/nse_instruments.json` mapping ticker symbols to Upstox instrument keys.

### 6 — Generate access token

**Sandbox mode (no daily renewal needed — 30-day token):**
```powershell
python scripts/generate_token.py --sandbox
```

Get your sandbox token from `account.upstox.com/developer/apps` → your app → Sandbox tab → Generate Token.

**Live mode (run every day before 9:00 PM IST):**
```powershell
python scripts/generate_token.py
```

If TOTP credentials are set in `.env`, this runs fully automated. Otherwise it opens a browser for manual login.

### 7 — Seed watchlist

```powershell
python scripts/seed_watchlist.py
```

Adds 10 default Nifty 50 tickers.

### 8 — Verify instruments

```powershell
python scripts/verify_instruments.py
```

All tickers should show PASS. Fix any MISSING tickers before starting.

### 9 — Start server

```powershell
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open: **http://localhost:8000**

---

## Daily Workflow (Market Days)

**9:00 PM IST (1 hour before open):**
```powershell
python scripts/generate_token.py   # refresh token (live mode only)
uvicorn main:app --host 127.0.0.1 --port 8000
```

**9:15 PM IST (just before market open):**
- Go to Watchlist page → click **▶ Run Analysis Now**
- Wait 10–20 minutes for cycle to complete (10 tickers × 3 LLM calls each)
- Go to Thesis page → review each pending thesis

**Reviewing a thesis:**
- Read the full thesis narrative
- Check entry price, stop loss, take profit, R:R ratio
- Check conviction level and signal agreement
- Click **✓ Approve** → order placed on Upstox sandbox
- Click **✕ Reject** → enter reason (required) → thesis archived

**During session (9:30 PM – 4:00 AM IST):**
- Position monitor runs every 5 minutes automatically
- Stop-loss and target triggers are checked against live prices
- New analysis cycles run every 60 minutes automatically

**After session:**
- Review agent runs automatically every 30 minutes
- Closed trades get LLM critique and memory stored in ChromaDB
- These memories improve future thesis quality via RAG

---

## LLM Quota Management

| Tier | Model | Daily Limit | Used For |
|---|---|---|---|
| 1 | Ollama (local) | Unlimited | All analysis, review |
| 2a | NVIDIA NIM DeepSeek-R1 | 50 calls | Orchestrator synthesis |
| 2b | Gemini 3.8 Flash | 100 calls | Tier 2a overflow |
| 3 | Azure GPT-4o | 20 calls | Escalation only |

Quota usage is visible on the Dashboard. Resets daily at 00:01 IST.

When Tier 2 quotas are exhausted:
- With open positions → escalates to Azure (Tier 3), logged
- No open positions → cycle skipped, logged, retries next scheduled run

---

## Risk Rules (Hard Limits — Cannot Be Overridden)

| Rule | Value |
|---|---|
| Max risk per trade | 2% of portfolio |
| Max open positions | 10 |
| Max sector concentration | 30% |
| Max daily loss | 6% (triggers HALT_FLAG) |
| Minimum R:R | 1.5:1 (calculated on net P&L after India costs) |
| Order type | Limit orders only — no market orders |
| Position sizing | Flat 1% until 20 trades logged, then half-Kelly |

**HALT_FLAG:** If daily loss exceeds 6%, all trading halts automatically. Only you can clear it from the Dashboard → "Clear Halt & Resume".

---

## Transaction Cost Model (India)

Fully implemented for Zerodha delivery (CNC) equivalent:

| Cost | Rate |
|---|---|
| Brokerage | ₹0 (delivery is free) |
| STT | 0.1% on sell side only |
| Exchange transaction charge | 0.00325% of turnover |
| SEBI charge | 0.0001% of turnover |
| GST | 18% on (exchange charge + SEBI charge) |
| Stamp duty | 0.015% on buy side |

Tax:
- STCG (< 365 days): 15%
- LTCG (≥ 365 days): 10% above ₹1 lakh annual exemption

R:R thresholds are calculated on net P&L after all costs. A trade with 1.5:1 gross R:R may fail the threshold after costs are applied.

---

## Project Structure

```
trading_agent/
├── agents/                    # All trading agents
│   ├── base_agent.py          # abstract agent base
│   ├── data_ingestion_agent.py
│   ├── analysis_agent.py      # technical/fundamental/macro
│   ├── orchestrator_agent.py  # ATR-based price computation
│   ├── risk_agent.py          # pure Python rule engine
│   ├── execution_agent.py     # order placement via broker
│   └── review_agent.py        # trade critique → ChromaDB
├── api/
│   ├── routes/                # FastAPI endpoints
│   │   ├── cycles.py
│   │   ├── dashboard.py
│   │   ├── paper_stats.py
│   │   ├── stats.py
│   │   ├── system.py
│   │   ├── thesis.py
│   │   ├── trades.py
│   │   └── watchlist.py
│   └── websocket.py           # real-time dashboard updates
├── brokers/
│   ├── base.py                # BrokerInterface (abstract)
│   ├── paper_broker.py        # in-memory paper trading
│   ├── upstox_broker.py       # Upstox sandbox + live
│   └── zerodha_broker.py      # Zerodha delivery (CNC)
├── cost_model/
│   ├── base.py
│   └── india_cost_model.py    # full India charges + tax
├── config/
│   ├── india_earnings.json    # earnings calendar data
│   ├── india_events.json      # RBI meetings, budget dates
│   └── nse_instruments.json   # ticker → instrument_key map
├── data/
│   └── bhavcopy/              # historical OHLCV (created by download script)
├── docs/
│   └── APSCHEDULER_POSITION_MONITORING.md   # scheduler & position monitoring docs
├── frontend/                  # dashboard HTML/CSS/JS
│   ├── cycles.html
│   ├── index.html
│   ├── stats.html
│   ├── thesis.html
│   ├── trades.html
│   ├── watchlist.html
│   ├── css/main.css
│   └── js/                    # dashboard.js, trades.js, ws.js, etc.
├── llm/
│   ├── azure_client.py
│   ├── gemini_client.py
│   ├── nvidia_client.py
│   ├── ollama_client.py       # task-based model routing
│   ├── quota_manager.py       # daily quota tracking
│   └── router.py              # tier routing logic
├── logs/                      # application logs
├── market_calendar/
│   ├── base.py
│   └── india_calendar.py      # NSE hours, pandas_market_calendars
├── market_data/
│   ├── base.py                # MarketDataInterface (abstract)
│   ├── fundamentals_screener.py
│   ├── nse_data.py
│   ├── nse_earnings_calendar.py
│   ├── nse_fii_dii.py
│   └── upstox_data.py         # OHLCV, fundamentals, sector via Upstox
├── memory/
│   ├── schemas.py             # TradeMemory, Critique
│   └── vector_store.py        # ChromaDB, market-filtered RAG
├── models/                    # SQLAlchemy ORM
│   ├── database.py
│   ├── cycle_summary.py
│   ├── no_trade_log.py
│   ├── paper_trading.py
│   ├── signal.py
│   ├── thesis.py
│   └── trade.py
├── prompts/                   # LLM system prompts
├── risk/
│   └── rules.py               # position sizing, R:R validation
├── scheduler/
│   ├── cycle_tracker.py       # cycle state tracking
│   └── jobs.py                # APScheduler job definitions
├── scripts/
│   ├── backfill_memories.py      # review unreviewed trades
│   ├── download_bhavcopy.py      # NSE historical data
│   ├── download_instruments.py   # Upstox instrument key mapping
│   ├── dry_run_short_thesis.py   # test short thesis generation
│   ├── generate_token.py         # daily Upstox OAuth token
│   ├── migrate_add_no_trade_log.py
│   ├── migrate_paper_trading.py
│   ├── seed_watchlist.py         # populate watchlist
│   ├── test_screener_diagnostic.py
│   ├── verify_instruments.py     # pre-flight ticker check
│   └── verify_setup.py           # setup verification
├── storage/                    # SQLite DB + ChromaDB (auto-created)
├── utils/
│   └── trading_calendar.py     # trading calendar helpers
├── config.py                   # pydantic-settings config loader
├── db_query.py                 # direct DB query helper
├── debug_rss.py                # RSS/news debug utility
├── dependencies.py             # dependency injection wiring
├── importers_map.md            # importer mapping reference
├── logging_setup.py            # rotating file + console logging
├── main.py                     # FastAPI entry point + scheduler
├── requirements.txt
├── .env.example
├── .gitignore
└── start.bat                   # Windows one-click startup
```

---

## Migration to Live Trading

When sandbox validation is complete:

1. Change in `.env`:
   ```env
   UPSTOX_SANDBOX=false
   ```

2. Run `generate_token.py` to get a live OAuth token

3. Restart server — live orders will execute on your real Upstox account

All other code is unchanged. The broker abstraction layer handles the switch.

---

## Troubleshooting

**`'UserApi' object has no attribute 'get_fund_and_margin'`**
Fixed — method is `get_user_fund_margin`. Update `upstox_broker.py` if this appears.

**Analysis cycle skipped — market is not open**
Expected outside 09:15–15:30 IST on weekdays. Use **▶ Run Analysis Now** on the Watchlist page to force a cycle at any time.

**Ollama timeout / model not found**
```powershell
ollama list
ollama pull qwen2.5:7b
```

**nse_instruments.json not found**
```powershell
python scripts/download_instruments.py
```

**Token expired**
```powershell
python scripts/generate_token.py
```
Then restart the server.

**Port 8000 in use**
```powershell
uvicorn main:app --host 127.0.0.1 --port 8001
```

**ChromaDB telemetry errors in logs**
```
ERROR | chromadb.telemetry.product.posthog | Failed to send telemetry event
```
Harmless — ChromaDB tries to phone home and fails. Telemetry is disabled in VectorStore config but the error still appears. Ignore it.

**Database errors**
Delete `storage/trading_agent.db` and restart. The DB is recreated automatically. You will lose trade history.

---

## Paper Trading and Live-Trading Disclaimer

This system connects to **Upstox sandbox** by default. No real money is used in the default paper/sandbox configuration. Paper trading results do not predict live trading performance and can materially differ because of slippage, liquidity, fills, market impact, latency, outages, and market conditions. Sandbox fills and historical tests may not be realistic.

No software, backtest, paper-trade record, or apparent positive expectancy guarantees future profit. Before enabling live trading, independently consider whether:
- the system's behavior and limitations are fully understood;
- there is sufficient, representative out-of-sample validation;
- the setup, risk controls, broker permissions, and failure handling are appropriate;
- the contemplated use does not require SEBI registration or another authorization; and
- real capital is affordable to lose.

You remain solely responsible for brokerage configuration and for approving, rejecting, or cancelling trades. The human-in-the-loop control is not an assurance that an order or system is safe or profitable.

---

## License and Public Repository Status

This repository is public for source visibility and review. **Public availability does not grant permission to use, copy, modify, run, deploy, redistribute, commercialize, or create derivative works from this project.** No rights are granted by viewing, downloading, cloning, or forking the repository, except where explicitly authorized in a separate written agreement.

The applicable terms are in [LICENSE](LICENSE). Any use or redistribution requires prior written permission from Ankit Yadav.
