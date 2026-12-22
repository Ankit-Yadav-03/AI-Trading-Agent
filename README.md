# AI Trading Agent

[![CI](https://github.com/Ankit-Yadav-03/AI-Trading-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Ankit-Yadav-03/AI-Trading-Agent/actions/workflows/ci.yml)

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

This system is currently in Phase 0 — live validation. It has never executed a trade with real capital. The pipeline can run, LLM signals and theses can be generated, and Upstox sandbox order requests can be formatted and smoke-tested.

Do not mistake activity for validated performance:

- The saved mechanical backtest **variant A fails its pre-declared pass/fail criteria** (profit factor ~1.01, portfolio return -1.2%, 5/10 folds positive; all folds in-sample because the replay window was not supplied). See [Backtesting](#backtesting).
- In the local snapshot inspected on Dec 21, 2026 (database file mtime 2026-10-26), the SQLite `paper_orders` table had **0 rows** (and `trades` had 0 rows). No closed trades existed, so no trade-review memories were stored.
- The ChromaDB collection exists in `storage/chroma`, but it contained **0 embeddings**. The orchestrator requires at least 10 stored memories before RAG retrieval runs, so RAG was skipped in that run.
- The default broker is `paper` (SQLite-simulated fills with Upstox sandbox order-format smoke tests). No real-money order has been placed, and live Upstox trading has not been exercised.

None of this guarantees profitability.

---

## What It Does

- Fetches OHLCV data for NSE equity tickers via Upstox API
- Runs three specialist LLM analysis agents (technical, fundamental, macro) with Gemini 3.5 Flash Lite as primary and local Ollama as fallback
- Synthesizes signals into a trade thesis via an orchestrator LLM (Gemini 3.8 Flash primary, Ollama fallback; Azure GPT-4o only for explicit escalation tasks; the NVIDIA client is configured but unused by the router)
- Validates the thesis against hard risk rules (position size, R:R, sector concentration, daily loss limit)
- Presents approved theses to the user for manual approval via a web dashboard
- Default `BROKER=paper`: simulates fills in SQLite and smoke-tests order format against Upstox sandbox; `BROKER=upstox` sends live orders to Upstox after human approval
- Reviews closed trades and stores critique in ChromaDB for future RAG retrieval (retrieval only activates once at least 10 memories are stored)
- Runs automatically on a scheduler during NSE market hours (09:15–15:30 IST)

---

## Architecture

```
DataIngestionAgent
  └─ UpstoxData (OHLCV, fundamentals, sector data)
       ↓
AnalysisAgent × 3  (concurrent per ticker)
  ├─ technical    → Gemini 3.5 Flash Lite (primary) → Ollama fallback
  ├─ fundamental  → Gemini 3.5 Flash Lite (primary) → Ollama fallback
  └─ macro        → Gemini 3.5 Flash Lite (primary) → Ollama fallback
       ↓
OrchestratorAgent → Gemini 3.8 Flash (primary) → Ollama fallback
  └─ RAG from ChromaDB (market-filtered: India only; gated on ≥10 stored memories)
  └─ ATR-based price computation (no LLM price hallucination)
       ↓
RiskAgent (pure Python, no LLM)
  └─ conviction gate, position sizing, R:R, sector concentration
       ↓
[Human approves or rejects via dashboard]
       ↓
ExecutionAgent → PaperBroker (default) or UpstoxBroker (live)
  └─ limit order + SL-M stop order
       ↓
ReviewAgent → ChromaDB memory store (memories must accumulate before RAG activates)
```

**LLM routing (verified in `llm/router.py`):**

| Route | Primary | Fallback | Tasks | Default daily quota |
|---|---|---|---|---|
| `gemini_lite` | Gemini 3.5 Flash Lite | Ollama | technical_analysis, fundamental_analysis, macro_analysis, review | 14,400 (`GEMINI_LITE_DAILY_QUOTA`) |
| `gemini` | Gemini 3.8 Flash | Ollama | orchestrator, reversal_review | 19 (`GEMINI_DAILY_QUOTA`) |
| `escalation` | Azure GPT-4o | Ollama | live_position_reeval, monthly_review | 20 (`AZURE_DAILY_QUOTA`) |
| `local` | Ollama | — | fallback/legacy | unlimited |

- Ollama defaults: task models `qwen3:8b`, fallback model `qwen2.5:7b` (`config.py`). The router uses Ollama whenever a cloud route is unavailable or fails.
- NVIDIA NIM: `LLMRouter.__init__` accepts `nvidia_client` but does not store or use it (`nvidia_client=None # accepted, not used` in `llm/router.py`). `NVIDIA_DAILY_QUOTA=50` exists in config but no route consumes it.
- Azure escalation calls are logged with a reason; escalation tasks fall back to Ollama if Azure is unavailable or its quota is exhausted.

---

## Limitations

1. **Signal quality is low.** Technical indicators on daily OHLCV + headline news = weak edge. The LLM wraps weak signals in confident language.
2. **No demonstrated historical edge.** The saved 10-fold mechanical backtest (variant A) fails its coded criteria. See [Backtesting](#backtesting).
3. **Paper trading has produced no orders in the measured snapshot.** The local `storage/trading_agent.db` (mtime 2026-10-26, inspected 2026-12-22; matching the Dec 21 audit) had `paper_orders = 0` rows, `trades = 0` rows, `paper_positions = 0` rows and `pending_entries = 0` rows (it did contain 96 signals, 2 theses and 50 watchlist rows).
4. **RAG was inactive at runtime in the measured dataset.** ChromaDB is the active vector backend (`memory/vector_store.py` creates a persistent client and `trade_memories` collection), and review writes to it, but the snapshot had 1 collection and 0 embeddings; the orchestrator skips retrieval below 10 memories (`agents/orchestrator_agent.py`), and `logs/agent.log` contains 31 `RAG skipped` lines.
5. **Zerodha broker is a stub.** Every method of `brokers/zerodha_broker.py`, including `__init__`, raises `NotImplementedError`. Only `PaperBroker` and `UpstoxBroker` are implemented.
6. **Cloud LLMs are primary, not local Ollama.** Analysis/review route to Gemini 3.5 Flash Lite and orchestrator/reversal review route to Gemini 3.8 Flash, with Ollama as fallback. NVIDIA NIM is not used. In the measured `logs/agent.log`, the 123 `LLM routed:` lines were 101 `gemini_lite`, 21 `gemini`, 1 `ollama`, 0 `azure`, 0 `nvidia`.
7. **Not locally hosted end-to-end.** Upstox is the only market-data source; if the access token expires, the system produces no signals. The token expires at 3:30 AM IST daily, so run `generate_token.py` before market open.
8. **Sandbox/paper fills are simulated.** Upstox sandbox and `PaperBroker` do not guarantee realistic slippage or fill rates. Live Upstox order placement has not been tested by this suite.
9. **LLM price hallucination is mitigated, not eliminated.** Prices are computed from ATR multipliers, but the multipliers still come from the LLM and malformed/out-of-range output is only bounded by validation/retries.
10. **60-minute analysis cycle** means intraday setups that resolve faster are invisible to the system. The cost model also supports delivery (CNC) only — there is no intraday cost mode.
11. **Quota reset uses host-local dates.** The scheduler runs `CronTrigger(hour=0, minute=1)` in the host timezone, while `QuotaManager` keys usage by `date.today()` (not forced to IST). Run the host in IST or account for the offset.
12. **Test coverage is concentrated in core logic.** Overall measured coverage is 25.5%; targeted core modules are ≥70%, but API routes, scheduler/jobs, market-data clients, `main.py`, and several agents are untested. Existing defects are also untested/unfixed: `data/bhavcopy_loader.py:39`, `data/bhavcopy_append.py:36`, and `data/detect_corporate_actions.py:46` import top-level `corporate_actions` instead of `data.corporate_actions`, and `market_data/nse_earnings_calendar.py:373-374` nests two `async with _nse_session() as client:` blocks in `refresh_earnings_cache`.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.12 | Tested on 3.12. Use `uv` for environment management. |
| Ollama | Local fallback LLM server. `ollama.com` |
| Upstox account | Developer API access required. `developer.upstox.com` |
| Google Gemini API key | Used for primary LLM routes (Gemini 3.5 Flash Lite and Gemini 3.8 Flash). `aistudio.google.com` |
| NewsAPI key | Optional. Improves news analysis. `newsapi.org` |
| Azure OpenAI | Optional. Explicit escalation tasks only. |
| NVIDIA NIM API key | Not required — the client exists but `LLMRouter` does not use it. |

**Ollama models (pull before first run — defaults from `config.py`):**
```powershell
ollama pull qwen3:8b
ollama pull qwen2.5:7b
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
ollama pull qwen3:8b
ollama pull qwen2.5:7b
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

No `.env.example` is tracked in this repository; create `.env` manually:

```powershell
notepad .env
```

Fill in required values:

```env
# Upstox — required for market data and paper-trading smoke tests
UPSTOX_API_KEY=your_key
UPSTOX_SECRET_KEY=your_secret
UPSTOX_REDIRECT_URI=http://127.0.0.1:8080/callback
UPSTOX_SANDBOX_TOKEN=your_sandbox_token
UPSTOX_ACCESS_TOKEN=your_live_data_token
UPSTOX_SANDBOX=true

# Set these for TOTP automated daily login (live mode)
UPSTOX_USERNAME=your_mobile_number
UPSTOX_PASSWORD=your_upstox_password
UPSTOX_PIN=your_6digit_pin
UPSTOX_TOTP_SECRET=your_32char_totp_secret

# LLMs — Gemini is used for primary routes; Ollama is local fallback; Azure optional.
# NVIDIA_API_KEY is accepted by the client constructor but not used by LLMRouter.
GEMINI_API_KEY=your_key
AZURE_OPENAI_KEY=
AZURE_OPENAI_ENDPOINT=
# Optional Ollama overrides (defaults shown):
# OLLAMA_MODEL_TECHNICAL=qwen3:8b
# OLLAMA_MODEL_FUNDAMENTAL=qwen3:8b
# OLLAMA_MODEL_MACRO=qwen3:8b
# OLLAMA_MODEL_REVIEW=qwen3:8b
# OLLAMA_FALLBACK_MODEL=qwen2.5:7b

# News — optional
NEWS_API_KEY=your_key
```

Defaults are `BROKER=paper`, `DATA_SOURCE=upstox`, `MARKET=india`, `MARKET_TIMEZONE=Asia/Kolkata`. Keep those values for the default India setup; switch `BROKER` to `upstox` only for live trading (see [Migration to Live Trading](#migration-to-live-trading)).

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

**Live mode (run every day before 9:00 AM IST):**
```powershell
python scripts/generate_token.py
```

If TOTP credentials are set in `.env`, this runs fully automated. Otherwise it opens a browser for manual login.

### 7 — Seed watchlist

```powershell
python scripts/seed_watchlist.py
```

Seeds the 50-ticker `NIFTY50_UNIVERSE` and activates up to 16 tickers (`MAX_ACTIVE = 16`, minimum 8) after screening, earnings filtering and a 3-per-sector cap. When run standalone with no `market_data` client, it activates `FALLBACK_TICKERS` instead.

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

**9:00 AM IST (before market open):**
```powershell
python scripts/generate_token.py   # refresh token (live mode only)
uvicorn main:app --host 127.0.0.1 --port 8000
```

**9:15 AM IST (market open):**
- Go to Watchlist page → click **▶ Run Analysis Now**
- Wait for the cycle to complete (up to 16 active tickers × 3 analysis calls each)
- Go to Thesis page → review each pending thesis

**Reviewing a thesis:**
- Read the full thesis narrative
- Check entry price, stop loss, take profit, R:R ratio
- Check conviction level and signal agreement
- Click **✓ Approve** → order placed via the configured broker (`PaperBroker` by default; Upstox live only when `BROKER=upstox`)
- Click **✕ Reject** → enter reason (required) → thesis archived

**During session (9:15 AM – 3:30 PM IST):**
- Position monitor runs every 5 minutes automatically
- Stop-loss and target triggers are checked against live prices
- New analysis cycles run every 60 minutes automatically (market-hours gate in `scheduler/jobs.py`)

**After session:**
- Review agent runs automatically every 30 minutes
- Closed trades get LLM critique and memory stored in ChromaDB
- These memories feed RAG only after at least 10 memories are stored (RAG is skipped below that threshold)

---

## LLM Quota Management

| Route | Model | Default daily limit | Used for |
|---|---|---|---|
| `gemini_lite` | Gemini 3.5 Flash Lite | 14,400 calls (`GEMINI_LITE_DAILY_QUOTA`) | technical, fundamental, macro analysis; review |
| `gemini` | Gemini 3.8 Flash | 19 calls (`GEMINI_DAILY_QUOTA`) | orchestrator synthesis; reversal review |
| `escalation` | Azure GPT-4o | 20 calls (`AZURE_DAILY_QUOTA`) | `live_position_reeval`; `monthly_review` |
| `ollama` | Local `qwen3:8b` (fallback `qwen2.5:7b`) | effectively unlimited (internal cap 9,999,999) | fallback for all API routes |
| `nvidia` (unused) | NVIDIA NIM | 50 configured (`NVIDIA_DAILY_QUOTA`) | not routed by `LLMRouter` |

Quota usage is visible on the Dashboard. `run_quota_reset` is scheduled at 00:01 in the scheduler host timezone; quota dates are keyed by `date.today()`.

When a Gemini route is unavailable, errors, or its quota is exhausted, the router falls back to Ollama. Escalation tasks fall back to Ollama when Azure is unavailable or exhausted. If Ollama fails too, the router raises `RuntimeError`.

---

## Risk Rules (Hard Limits — Cannot Be Overridden)

| Rule | Value |
|---|---|
| Max risk per trade | 2% of portfolio (`MAX_PORTFOLIO_RISK_PCT = 0.02`) |
| Max open positions | 10 |
| Max sector concentration | 30% (strictly greater than 30% violates; exactly 30% is allowed) |
| Max daily loss | 6% (triggers HALT_FLAG) |
| Minimum R:R | 1.45:1 after transaction costs, before tax (`MIN_RISK_REWARD_RATIO = 1.45`); orchestrator pushes targets to at least 1.7 gross R:R |
| Minimum conviction | medium |
| Order type | Limit orders only — no market orders |
| Position sizing | Flat 1% risk until 20 trades logged, then half-Kelly (clamped 0.5%–2%; negative Kelly falls back to 1%); position value hard-capped at 20% of portfolio; 10% cash buffer |

**HALT_FLAG:** If daily loss exceeds 6%, all trading halts automatically. Only you can clear it from the Dashboard → "Clear Halt & Resume".

---

## Transaction Cost Model (India)

Implemented for **delivery (CNC) equity only** — there is no intraday cost mode (`cost_model/india_cost_model.py`):

| Cost | Rate |
|---|---|
| Brokerage | Configurable flat per order (`DELIVERY_BROKERAGE_PER_ORDER`, default ₹0; Zerodha delivery is ₹0) |
| DP charge | Configurable per scrip per sell day, excluding GST (`DP_CHARGE_PER_SELL`, default ₹13; charged on sell only) |
| STT | 0.1% on sell side only |
| Exchange transaction charge | 0.00325% of turnover |
| SEBI charge | 0.0001% of turnover |
| GST | 18% on (brokerage + DP charge + exchange charge + SEBI charge) |
| Stamp duty | 0.015% on buy side |

Tax:
- STCG (< 365 days): 15%
- LTCG (≥ 365 days): 10% above ₹1 lakh annual exemption

The risk agent's R:R gate is calculated after transaction costs and before capital-gains tax. A trade with 1.5:1 gross R:R may fail the threshold after costs are applied.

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
│   └── zerodha_broker.py      # stub — all methods raise NotImplementedError
├── backtest/                  # T2.1 mechanical baseline, signals, stats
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
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
├── tests/                      # offline pytest suite
├── .github/workflows/ci.yml    # CI: pytest + coverage on Python 3.12
├── .gitignore
└── start.bat                   # Windows one-click startup
```

---

## Backtesting

The `backtest/` package contains a mechanical baseline runner (`python -m backtest.run_t21`). Its saved results in `backtest/results/` are **not evidence of an edge**:

- **Variant A (EMA20/EMA50 cross-up, declared a priori)** — measured from `backtest/results/t21_A_trades.csv` and `t21_A_equity.csv`:
  - 10 six-month sequential folds, all **in-sample** because no replay window was supplied (the runner treats every fold as in-sample when `--replay-window` is omitted).
  - 268 signal-level trades; win rate 43.66%; expectancy +0.0047 R but -₹3.52 per trade after costs.
  - Average win +1.3302 R, average loss -1.0223 R; profit factor **1.01** (1.0082).
  - Saved equity curve runs from 100,160 on 2021-11-12 to 98,767 on 2026-10-23; against the ₹100,000 starting capital that is a **-1.23%** total return (about **-1.2%**). **5/10** eligible folds positive; C2 (net expectancy > 0 in both signal and portfolio) and C4 (≥60% positive folds) both fail.
  - The coded criteria verdict is **FAIL** (C1 trades, C2 net expectancy, C3 CI, C4 positive folds, C5 drawdown, C6 Calmar, C7 +25% cost stress are evaluated by the runner).
- **Variant B (replay filter thresholds fitted on the same warehouse)** — also in-sample by construction: 1,341 signal-level trades, profit factor 0.996, 3/10 folds positive. Its saved equity curve starts at 50,165.31 (2021-10-13) and ends at 33,948.07 (2026-09-30).
- The benchmark shown by the runner is an **equal-weight buy-and-hold composite of the same 50-ticker universe**, not the Nifty 50 index. It is survivorship-flattered because the universe is today's Nifty 50 and the warehouse contains no NIFTY index series. Regime labels also come from this proxy.
- Fills are modeled at the next open with configurable slippage (default 5 bps per side) and `IndiaCostModel` transaction costs; taxes are excluded from backtest P&L. Live execution uses limit orders, so backtest fills are optimistic/mechanical.
- `backtest/results/forward_eval_20261009.csv` has 15 rows for 2026-10-01, all `traded=False`.

---

## Migration to Live Trading

When sandbox validation is complete:

1. Change in `.env`:
   ```env
   BROKER=upstox
   UPSTOX_SANDBOX=false
   UPSTOX_ACCESS_TOKEN=your_live_oauth_token
   ```

2. Run `generate_token.py` to get a live OAuth token

3. Restart server — `dependencies.get_broker()` will construct `UpstoxBroker(access_token=..., sandbox=False)` and live orders will execute on your real Upstox account

⚠️ This sends real orders. No real-money trading has been validated by this repository's tests.

---

## Troubleshooting

**`'UserApi' object has no attribute 'get_fund_and_margin'`**
Fixed — method is `get_user_fund_margin`. Update `upstox_broker.py` if this appears.

**Analysis cycle skipped — market is not open**
Expected outside 09:15–15:30 IST on weekdays. Use **▶ Run Analysis Now** on the Watchlist page to force a cycle at any time.

**Ollama timeout / model not found**
```powershell
ollama list
ollama pull qwen3:8b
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

## Testing

The repository includes an offline pytest suite. Tests blank credentials in the environment before importing application config, mock HTTP at the boundary (for example with `respx`), use in-memory async SQLite for database tests, and redirect the agent input archive to pytest's `tmp_path`.

```powershell
uv pip install -r requirements.txt -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest -q --no-header --cov=. --cov-report=term-missing
```

CI runs the same test/coverage command on `ubuntu-latest` with Python 3.12 (`.github/workflows/ci.yml`). The workflow filters out the Windows-only `pywin32` pin when installing on Linux.

**Measured result (2026-12-22):** 125 passed, 0 failed (latest local run 40.24s; an earlier identical run took 14.05s). Overall statement coverage is **25.5%** (7,921 statements, 5,904 missed) — reported here rather than hidden, because large parts of the application are not covered.

### Coverage by targeted module

| Area | Module | Coverage |
|---|---|---|
| India cost model (buy/sell, delivery, tax) | `cost_model/india_cost_model.py` | 100.0% |
| Corporate actions (splits/bonuses/demergers, APPROX rows) | `data/corporate_actions.py` | 97.8% |
| Risk rules (sizing, stops, sector cap, limits, earnings blackout) | `risk/rules.py` | 97.4% |
| Backtest engine (next-open entry, costs/slippage, stops/targets) | `backtest/engine.py` | 92.5% |
| Backtest signals | `backtest/signals.py` | 90.9% |
| Backtest stats (bootstrap, equity metrics) | `backtest/stats.py` | 98.1% |
| Orchestrator (malformed JSON retry/fallback) | `agents/orchestrator_agent.py` | 92.4% |
| LLM router (routing + fallback) | `llm/router.py` | 97.0% |
| Quota manager | `llm/quota_manager.py` | 100.0% |
| Upstox broker (request building, errors, sandbox config isolation) | `brokers/upstox_broker.py` | 92.9% |
| Zerodha broker (stub raises `NotImplementedError`) | `brokers/zerodha_broker.py` | 100.0% |
| Config loading | `config.py` | 100.0% |
| ORM models | `models/*.py` | 97.2%–100.0% |
| Trading calendar helpers (incl. earnings blackout) | `utils/trading_calendar.py` | 83.3% |
| **Targeted minimum** | — | **83.3%** (target ≥70% met) |

### Measured but low / untested areas

| Area | Module(s) | Coverage |
|---|---|---|
| Backtest CLI runner | `backtest/run_t21.py` | 24.6% |
| Other backtest scripts | `forward_test.py`, `momentum.py`, `signal_ic.py` | 0.0% |
| Vector store / RAG wrapper | `memory/vector_store.py` | 17.5% |
| Calendar implementation | `market_calendar/india_calendar.py` | 46.2% |
| Paper broker | `brokers/paper_broker.py` | 9.0% |
| LLM provider clients | `azure_client.py`, `gemini_client.py`, `gemini_lite_client.py`, `ollama_client.py`, `nvidia_client.py` | 0.0%–25.0% |
| Agents | `analysis_agent.py`, `data_ingestion_agent.py`, `execution_agent.py`, `review_agent.py`, `risk_agent.py` | 0.0% |
| API, scheduler, main | `api/**`, `scheduler/**`, `main.py`, `logging_setup.py` | 0.0% |
| Market data | `market_data/**` | 0.0%–14.1% (except `base.py` 100.0%) |
| **Overall** | entire measured tree (excluding tests/venv/migrations) | **25.5%** |

A mutation sanity check was also run against five core functions (sell-side STT cost, corporate-action price scaling, sector-limit boundary, next-open entry index, orchestrator JSON retry). Each deliberate mutation caused at least one test to fail, and the files were restored byte-identically.

---

## License and Public Repository Status

This repository is public for source visibility and review. **Public availability does not grant permission to use, copy, modify, run, deploy, redistribute, commercialize, or create derivative works from this project.** No rights are granted by viewing, downloading, cloning, or forking the repository, except where explicitly authorized in a separate written agreement.

The applicable terms are in [LICENSE](LICENSE). Any use or redistribution requires prior written permission from Ankit Yadav.
