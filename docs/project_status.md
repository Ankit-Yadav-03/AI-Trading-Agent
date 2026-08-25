# Swing Trading System — Project Status
**Last updated: 2026-08-16 (Session 3)**
**Thread context transfer document — read this at the start of every new session.**

---

## System Overview

Locally-hosted multi-agent AI swing trading system for NSE/Nifty 50 universe.
Solo developer. Paper trading (Phase 0 validation). Target: live capital after full roadmap.

**Stack:** FastAPI + SQLite + SQLAlchemy async + ChromaDB + APScheduler
**LLM:** qwen3:8b for ALL agents (single model, think=false via top-level API param — NOT inside options dict)
**Broker:** PaperBroker (Upstox live broker pending account verification)
**Data:** Upstox live data, Google News RSS, Screener.in, NSE FII/DII, NSE bhavcopy 5yr
**Hardware:** Windows 11, i7 HX, RTX 3050 6GB, 16GB RAM, 512GB SSD

---

## Roadmap Status

### Phase 0 — Live Validation ✅ RUNNING
**Gate: 5 clean system-generated AND system-exited trades**

**Clean exits: 1/5** (JSWSTEEL — stop hit, system-executed)
**Open positions: 6** (BAJAJ-AUTO, HCLTECH, INFY, HEROMOTOCO, BAJAJFINSV, HINDALCO)

| Ticker | Entry | Stop | Target | Days | Trail% |
|---|---|---|---|---|---|
| BAJAJ-AUTO | 11283.50 | 10907.06 | 12036.39 | 18+ | 3.34% |
| HCLTECH | 1364.02 | 1290.60 | 1444.54 | 12+ | 5.38% |
| INFY | 1174.24 | 1103.92 | 1252.06 | 12+ | 5.99% |
| HEROMOTOCO | 5652.28 | 5470.92 | 5990.83 | 5+ | 3.21% |
| BAJAJFINSV | 2011.52 | 1943.26 | 2138.93 | 4+ | 3.39% |
| HINDALCO | 1052.98 | 1018.34 | 1117.64 | 1+ | 3.29% |

**Capital:** ~₹19,850 available cash. Low — no new positions until exits free capital.
**Trailing stop:** All 6 positions have trailing_stop_pct and high_watermark populated.
Monitor runs every 5 minutes. First live trailing stop cycle: Monday Aug 17.

---

### Phase 1 — Data and Execution Fixes ✅ COMPLETE

| Item | Status |
|---|---|
| Replace data source (Upstox live token) | ✅ Done |
| Add execution log (slippage tracking) | ✅ Done |
| Download bhavcopy data (5yr NSE OHLCV) | ✅ Done |
| 15-min cycle scoped to 5 core tickers | ⏸ Deferred until Phase 0 gate clears |
| Options flow signal | ❌ Unusual Whales = US only. NSE OI/PCR built instead |
| Gate: 2 weeks clean data | ✅ Met |

---

### Phase 2 — Research Engine ✅ COMPLETE
**Gate: 3 new signals live — MET (7 signals live)**

| Signal | Status | Agent | Notes |
|---|---|---|---|
| FII/DII institutional flow | ✅ Live | MacroAgent | NSE public endpoint |
| Sector performance (10 NSE indices) | ✅ Live | MacroAgent | |
| Screener.in fundamentals | ✅ Live | FundamentalAgent | PE, D/E, ROE, revenue growth |
| Google News RSS sentiment | ✅ Live | TechnicalAgent | Per-ticker, 7-day window |
| NSE bulk/block deals | ✅ Built | FundamentalAgent | Monday live verification pending |
| NSE OI/PCR (Nifty + per-stock) | ✅ Built | MacroAgent + TechnicalAgent | Monday live verification pending |
| Delivery % (sec_bhavdata_full) | ✅ Live | TechnicalAgent | Verified working Aug 16 |
| Annual P&L / quarterly results | ❌ Removed completely | Dead weight for swing setup |
| Earnings transcripts + filings | ⏸ Deferred | — | Quarterly cadence, low swing-trade ROI |
| Short interest | ⏸ Deferred | — | Replaced by OI/PCR |
| Promoter holdings | ⏸ Deferred | — | Quarterly, low swing-trade ROI |

---

### Phase 3 — Feature Warehouse ⏳ NOT STARTED
**Decision: Parquet (solo dev, no ops overhead — TimescaleDB overkill)**

| Item | Status |
|---|---|
| Load bhavcopy history (5yr OHLCV → Parquet) | Bhavcopy downloaded, loading not started |
| Point-in-time correctness | Not started |
| Feature versioning | Not started |
| Compute feature library | Not started |
| Label generation | Not started |
| Backtest harness (VectorBT) | Not started |
| Upgrade data source | Not started |

### Phase 4 — Prediction Models ⏳ NOT STARTED
### Phase 5 — Portfolio Optimisation ⏳ NOT STARTED
### Phase 6 — Live Capital ⏳ NOT STARTED

---

## Current System Architecture

### Agents
| Agent | Model | Signals received |
|---|---|---|
| TechnicalAgent | qwen3:8b | OHLCV indicators, news headlines, OI/PCR, delivery % |
| FundamentalAgent | qwen3:8b | PE/D/E/ROE, bulk/block deals, news |
| MacroAgent | qwen3:8b | FII/DII, sector performance, Nifty index, Nifty PCR |
| OrchestratorAgent | qwen3:8b | All agent outputs → thesis |
| ReviewAgent | qwen3:8b | Post-trade review → ChromaDB |
| ExecutionAgent | qwen3:8b (reversal only) | Position monitoring, trailing stop |

**LLM:** qwen3:8b, think=false top-level API field, temperature=0.1, sequential async lock
**Cycles:** Full analysis 60-min (9:15 PM IST), position monitor 5-min

### Data Sources
| Source | Endpoint | Wired To |
|---|---|---|
| Upstox live API | v3 market quote | All agents (OHLCV, LTP, quotes) |
| NSE FII/DII | nseindia.com/api/fiidiiTradeReact | MacroAgent |
| NSE sector indices | nseindia.com/api | MacroAgent |
| Screener.in | HTML scrape | FundamentalAgent |
| Google News + BS RSS | feedparser | TechnicalAgent |
| NSE bulk/block deals | snapshot-capital-market-largedeal | FundamentalAgent |
| NSE option chain | option-chain-indices/equities | MacroAgent + TechnicalAgent |
| NSE sec_bhavdata_full | archives.nseindia.com | TechnicalAgent (delivery %) |
| NSE earnings calendar | NSE corporate actions | Watchlist screening |
| NSE bhavcopy 5yr | Downloaded, raw/ dir | Historical reference |

### Database Schema

## 1. `paper_account`

Stores the user's paper-trading account and overall performance statistics.

| Column               | Type     | Constraints               |
| -------------------- | -------- | ------------------------- |
| `id`                 | VARCHAR  | `PRIMARY KEY`, `NOT NULL` |
| `cash`               | FLOAT    | `NOT NULL`                |
| `initial_capital`    | FLOAT    | `NOT NULL`                |
| `total_realized_pnl` | FLOAT    | `NOT NULL`                |
| `total_trades`       | INTEGER  | `NOT NULL`                |
| `winning_trades`     | INTEGER  | `NOT NULL`                |
| `losing_trades`      | INTEGER  | `NOT NULL`                |
| `created_at`         | DATETIME | `NOT NULL`                |
| `updated_at`         | DATETIME | `NOT NULL`                |

---

## 2. `paper_positions`

Stores currently open paper-trading positions.

| Column                   | Type     | Constraints               |
| ------------------------ | -------- | ------------------------- |
| `id`                     | VARCHAR  | `PRIMARY KEY`, `NOT NULL` |
| `ticker`                 | VARCHAR  | `NOT NULL`                |
| `instrument_key`         | VARCHAR  | `NOT NULL`                |
| `direction`              | VARCHAR  | `NOT NULL`                |
| `quantity`               | INTEGER  | `NOT NULL`                |
| `avg_entry_price`        | FLOAT    | `NOT NULL`                |
| `last_known_price`       | FLOAT    | `NOT NULL`                |
| `unrealized_pnl`         | FLOAT    | `NOT NULL`                |
| `stop_loss`              | FLOAT    | Nullable                  |
| `take_profit`            | FLOAT    | Nullable                  |
| `opened_at`              | DATETIME | `NOT NULL`                |
| `updated_at`             | DATETIME | `NOT NULL`                |
| `trade_id`               | VARCHAR  | Nullable                  |
| `sandbox_order_id`       | VARCHAR  | Nullable                  |
| `high_watermark`         | REAL     | Nullable                  |
| `trailing_stop_pct`      | REAL     | Nullable                  |
| `trailing_stop_active`   | INTEGER  | Default `0`               |
| `last_reversal_check`    | DATETIME | Nullable                  |
| `reversal_signals_count` | INTEGER  | Default `0`               |

---

## 3. `paper_orders`

Stores paper-trading orders and their execution details.

| Column             | Type     | Constraints               |
| ------------------ | -------- | ------------------------- |
| `id`               | VARCHAR  | `PRIMARY KEY`, `NOT NULL` |
| `ticker`           | VARCHAR  | `NOT NULL`                |
| `instrument_key`   | VARCHAR  | `NOT NULL`                |
| `order_type`       | VARCHAR  | `NOT NULL`                |
| `side`             | VARCHAR  | `NOT NULL`                |
| `quantity`         | INTEGER  | `NOT NULL`                |
| `limit_price`      | FLOAT    | `NOT NULL`                |
| `fill_price`       | FLOAT    | Nullable                  |
| `status`           | VARCHAR  | `NOT NULL`                |
| `sandbox_order_id` | VARCHAR  | Nullable                  |
| `cash_before`      | FLOAT    | `NOT NULL`                |
| `cash_after`       | FLOAT    | `NOT NULL`                |
| `realized_pnl`     | FLOAT    | Nullable                  |
| `placed_at`        | DATETIME | `NOT NULL`                |
| `filled_at`        | DATETIME | Nullable                  |
| `notes`            | TEXT     | Nullable                  |

---

## 4. `trade_theses`

Stores the reasoning, risk parameters, sizing, and approval state for proposed trades.

| Column                       | Type     | Constraints               |
| ---------------------------- | -------- | ------------------------- |
| `id`                         | VARCHAR  | `PRIMARY KEY`, `NOT NULL` |
| `ticker`                     | VARCHAR  | `NOT NULL`                |
| `direction`                  | VARCHAR  | `NOT NULL`                |
| `conviction`                 | VARCHAR  | `NOT NULL`                |
| `thesis_text`                | TEXT     | `NOT NULL`                |
| `entry_price_target`         | FLOAT    | `NOT NULL`                |
| `stop_loss`                  | FLOAT    | `NOT NULL`                |
| `take_profit`                | FLOAT    | `NOT NULL`                |
| `position_size_shares`       | INTEGER  | `NOT NULL`                |
| `position_size_pct`          | FLOAT    | `NOT NULL`                |
| `estimated_transaction_cost` | FLOAT    | `NOT NULL`                |
| `minimum_viable_profit`      | FLOAT    | `NOT NULL`                |
| `signals_json`               | TEXT     | `NOT NULL`                |
| `retrieved_memories_json`    | TEXT     | `NOT NULL`                |
| `market`                     | VARCHAR  | `NOT NULL`                |
| `status`                     | VARCHAR  | `NOT NULL`                |
| `created_at`                 | DATETIME | `NOT NULL`                |
| `approved_at`                | DATETIME | Nullable                  |
| `rejected_reason`            | TEXT     | Nullable                  |
| `risk_reward_ratio`          | FLOAT    | Nullable                  |
| `market_regime`              | VARCHAR  | Nullable                  |
| `invalidation_condition`     | TEXT     | Nullable                  |
| `primary_risk`               | TEXT     | Nullable                  |
| `signal_agreement`           | TEXT     | Nullable                  |
| `approval_notes`             | TEXT     | Nullable                  |
| `approved_by`                | TEXT     | Nullable                  |

---

## 5. `signals`

Stores signals generated by different analysis agents.

| Column              | Type     | Constraints               |
| ------------------- | -------- | ------------------------- |
| `id`                | VARCHAR  | `PRIMARY KEY`, `NOT NULL` |
| `ticker`            | VARCHAR  | `NOT NULL`                |
| `agent_type`        | VARCHAR  | `NOT NULL`                |
| `market`            | VARCHAR  | `NOT NULL`                |
| `direction_bias`    | VARCHAR  | `NOT NULL`                |
| `confidence`        | FLOAT    | `NOT NULL`                |
| `key_factors_json`  | TEXT     | `NOT NULL`                |
| `risk_factors_json` | TEXT     | `NOT NULL`                |
| `raw_data_summary`  | TEXT     | `NOT NULL`                |
| `generated_at`      | DATETIME | `NOT NULL`                |

---

## 6. `watchlist`

Stores stocks being monitored by the system.

| Column     | Type     | Constraints               |
| ---------- | -------- | ------------------------- |
| `ticker`   | VARCHAR  | `PRIMARY KEY`, `NOT NULL` |
| `added_at` | DATETIME | `NOT NULL`                |
| `active`   | INTEGER  | `NOT NULL`                |
| `sector`   | VARCHAR  | Nullable                  |
| `notes`    | TEXT     | Nullable                  |

---

## 7. `quota_usage`

Tracks API/model quota consumption.

| Column         | Type     | Constraints               |
| -------------- | -------- | ------------------------- |
| `id`           | VARCHAR  | `PRIMARY KEY`, `NOT NULL` |
| `tier`         | VARCHAR  | `NOT NULL`                |
| `tokens_used`  | INTEGER  | `NOT NULL`                |
| `call_count`   | INTEGER  | `NOT NULL`                |
| `date_str`     | VARCHAR  | `NOT NULL`                |
| `last_updated` | DATETIME | `NOT NULL`                |

---

## 8. `system_flags`

Stores configurable system-wide flags and their values.

| Column       | Type     | Constraints               |
| ------------ | -------- | ------------------------- |
| `key`        | VARCHAR  | `PRIMARY KEY`, `NOT NULL` |
| `value`      | VARCHAR  | `NOT NULL`                |
| `updated_at` | DATETIME | `NOT NULL`                |
| `reason`     | TEXT     | Nullable                  |

---

## 9. `trades`

Stores actual trades and their realized performance.

| Column                   | Type     | Constraints                                 |
| ------------------------ | -------- | ------------------------------------------- |
| `id`                     | VARCHAR  | `PRIMARY KEY`, `NOT NULL`                   |
| `thesis_id`              | VARCHAR  | `NOT NULL`, `FOREIGN KEY → trade_theses.id` |
| `ticker`                 | VARCHAR  | `NOT NULL`                                  |
| `direction`              | VARCHAR  | `NOT NULL`                                  |
| `entry_price`            | FLOAT    | `NOT NULL`                                  |
| `exit_price`             | FLOAT    | Nullable                                    |
| `shares`                 | INTEGER  | `NOT NULL`                                  |
| `transaction_cost_total` | FLOAT    | `NOT NULL`                                  |
| `net_pnl`                | FLOAT    | Nullable                                    |
| `gross_pnl`              | FLOAT    | Nullable                                    |
| `status`                 | VARCHAR  | `NOT NULL`                                  |
| `market`                 | VARCHAR  | `NOT NULL`                                  |
| `broker_order_id`        | VARCHAR  | `NOT NULL`                                  |
| `stop_order_id`          | VARCHAR  | Nullable                                    |
| `holding_days`           | INTEGER  | Nullable                                    |
| `opened_at`              | DATETIME | `NOT NULL`                                  |
| `closed_at`              | DATETIME | Nullable                                    |
| `close_reason`           | VARCHAR  | Nullable                                    |
| `review_completed`       | INTEGER  | `NOT NULL`                                  |
| `net_pnl_pct`            | REAL     | Nullable                                    |
| `high_watermark`         | REAL     | Nullable                                    |
| `trailing_stop_pct`      | REAL     | Nullable                                    |

---

## 10. `no_trade_log`

Records situations where the system evaluated a ticker but decided not to trade.

| Column             | Type     | Constraints               |
| ------------------ | -------- | ------------------------- |
| `id`               | VARCHAR  | `PRIMARY KEY`, `NOT NULL` |
| `ticker`           | VARCHAR  | `NOT NULL`                |
| `cycle_date`       | DATE     | `NOT NULL`                |
| `created_at`       | DATETIME | `NOT NULL`                |
| `tech_bias`        | VARCHAR  | Nullable                  |
| `tech_conf`        | FLOAT    | Nullable                  |
| `fund_bias`        | VARCHAR  | Nullable                  |
| `fund_conf`        | FLOAT    | Nullable                  |
| `macro_bias`       | VARCHAR  | Nullable                  |
| `macro_conf`       | FLOAT    | Nullable                  |
| `no_trade_reason`  | TEXT     | Nullable                  |
| `would_trade_if`   | TEXT     | Nullable                  |
| `market_regime`    | VARCHAR  | Nullable                  |
| `signal_agreement` | VARCHAR  | Nullable                  |
| `pe_ratio`         | FLOAT    | Nullable                  |
| `sector`           | VARCHAR  | Nullable                  |
| `news_count`       | INTEGER  | Nullable                  |

---

## 11. `cycle_summaries`

Stores high-level statistics and outcomes for each analysis/trading cycle.

| Column                          | Type     | Constraints               |
| ------------------------------- | -------- | ------------------------- |
| `id`                            | VARCHAR  | `PRIMARY KEY`, `NOT NULL` |
| `started_at`                    | DATETIME | `NOT NULL`                |
| `completed_at`                  | DATETIME | `NOT NULL`                |
| `duration_seconds`              | FLOAT    | `NOT NULL`                |
| `market_regime_trend`           | VARCHAR  | Nullable                  |
| `market_regime_bias`            | VARCHAR  | Nullable                  |
| `market_regime_volatility`      | VARCHAR  | Nullable                  |
| `nifty_price`                   | FLOAT    | Nullable                  |
| `fii_net_crore`                 | FLOAT    | Nullable                  |
| `dii_net_crore`                 | FLOAT    | Nullable                  |
| `institutional_mood`            | VARCHAR  | Nullable                  |
| `tickers_total`                 | INTEGER  | `NOT NULL`                |
| `tickers_processed`             | INTEGER  | `NOT NULL`                |
| `tickers_skipped_positions`     | INTEGER  | `NOT NULL`                |
| `tickers_skipped_earnings`      | INTEGER  | `NOT NULL`                |
| `tickers_skipped_thesis_exists` | INTEGER  | `NOT NULL`                |
| `tickers_ingestion_failed`      | INTEGER  | `NOT NULL`                |
| `theses_generated`              | INTEGER  | `NOT NULL`                |
| `theses_approved`               | INTEGER  | `NOT NULL`                |
| `theses_blocked_risk`           | INTEGER  | `NOT NULL`                |
| `theses_auto_approved`          | INTEGER  | `NOT NULL`                |
| `no_trades`                     | INTEGER  | `NOT NULL`                |
| `skipped_positions_tickers`     | TEXT     | Nullable                  |
| `skipped_earnings_tickers`      | TEXT     | Nullable                  |
| `thesis_tickers`                | TEXT     | Nullable                  |
| `no_trade_tickers`              | TEXT     | Nullable                  |
| `portfolio_value`               | FLOAT    | Nullable                  |
| `cash_available`                | FLOAT    | Nullable                  |
| `open_positions_count`          | INTEGER  | `NOT NULL`                |

---

## 12. `execution_logs`

Stores detailed order-submission and execution information.

| Column           | Type     | Constraints       |
| ---------------- | -------- | ----------------- |
| `id`             | TEXT     | `PRIMARY KEY`     |
| `trade_id`       | TEXT     | `NOT NULL`        |
| `thesis_id`      | TEXT     | `NOT NULL`        |
| `ticker`         | TEXT     | `NOT NULL`        |
| `order_type`     | TEXT     | `NOT NULL`        |
| `order_id`       | TEXT     | `NOT NULL`        |
| `direction`      | TEXT     | `NOT NULL`        |
| `side`           | TEXT     | `NOT NULL`        |
| `shares`         | INTEGER  | `NOT NULL`        |
| `intended_price` | REAL     | `NOT NULL`        |
| `limit_price`    | REAL     | `NOT NULL`        |
| `fill_price`     | REAL     | Nullable          |
| `slippage_pct`   | REAL     | Nullable          |
| `order_status`   | TEXT     | `NOT NULL`        |
| `fill_qty`       | INTEGER  | Nullable          |
| `broker`         | TEXT     | Default `'paper'` |
| `market`         | TEXT     | Default `'india'` |
| `notes`          | TEXT     | Nullable          |
| `submitted_at`   | DATETIME | `NOT NULL`        |
| `logged_at`      | DATETIME | `NOT NULL`        |

---

# Schema Overview

| Table             | Primary Purpose                             |
| ----------------- | ------------------------------------------- |
| `paper_account`   | Paper account balance and performance       |
| `paper_positions` | Currently open paper positions              |
| `paper_orders`    | Paper order lifecycle and fills             |
| `trade_theses`    | Trade rationale, sizing, risk, and approval |
| `signals`         | Agent-generated market signals              |
| `watchlist`       | Stocks monitored by the system              |
| `quota_usage`     | API/model usage tracking                    |
| `system_flags`    | Global system configuration flags           |
| `trades`          | Live/actual trade records and P&L           |
| `no_trade_log`    | Decisions to avoid trading                  |
| `cycle_summaries` | Per-cycle system and portfolio statistics   |
| `execution_logs`  | Detailed execution and slippage records     |

## Relationships

```text
trade_theses
     │
     └──< trades
            │
            └──< execution_logs

paper_account
     │
     ├──< paper_positions
     │
     └──< paper_orders

signals ──────────> trade analysis
watchlist ────────> ticker universe
cycle_summaries ──> system-cycle reporting
no_trade_log ─────> rejected/no-trade decisions
quota_usage ──────> API/model usage
system_flags ─────> global configuration
```


### New Files Added This Session
| File | Purpose |
|---|---|
| market_data/nse_bulk_deals.py | Bulk/block deal fetcher |
| market_data/nse_oi_pcr.py | Nifty PCR + per-stock OI fetcher |
| market_data/nse_delivery.py | Delivery % from sec_bhavdata_full |
| market_data/indicators.py | Shared indicator utility (extracted from AnalysisAgent) |

### Key Architectural Decisions (Locked)
- Half-Kelly position sizing with IndiaCostModel cost haircuts
- R:R threshold: net ≥ 1.5 after costs, auto-correct multiplier 1.8x gross
- MAX_PER_SECTOR = 2 enforced at capping and fallback supplement path
- Earnings hard-block: ±5 trading days, caution zone: ±7 trading days
- ChromaDB RAG — clear after manually-closed losing trades
- Temperature 0.1, async lock for sequential Ollama calls
- Annual P&L data belongs in watchlist exclusion, NOT agent prompts (no swing-trade signal value)
- NSE scraping endpoints are unofficial — migration to paid vendor before Phase 6
- Delivery % source: archives.nseindia.com/products/content/sec_bhavdata_full_{DDMMYYYY}.csv
  — columns have leading spaces, strip with {k.strip(): v for k, v in row.items()}

---

## Bug Fixes Completed This Session

### Sprint 1 — Criticals
- jobs.py:354 — portfolio=None initialized before broker fetch
- jobs.py:373 — silent except pass → logged error
- execution_agent.py:215 — stop order failure now cancels entry, returns None

### Sprint 2 — Missing rollbacks
- execution_agent.py:325/346/509, review_agent.py:245, dashboard.py:170

### Sprint 3 — Naive datetimes
- jobs.py:288/408, upstox_data.py:366/542/575, execution_agent.py:422

### Sprint 4 — Singleton state
- orchestrator_agent._last_no_trade_parsed reset at start of each run()

### Other
- asyncio.gather return_exceptions=True: nse_earnings_calendar.py, upstox_data.py
- OrchestratorAgent singleton contamination fixed
- StockOIData.pcr default=None (dataclass fix)
- nse_delivery.py CSV leading-space key fix

---

## Deferred Technical Debt

| Item | Reason |
|---|---|
| upstox_broker.py timeouts + zero returns | Not in use — PaperBroker active. Phase 6. |
| DateTime(timezone=True) on all models | Low ROI. Revisit Phase 3. |
| 15-min cycle | Hold until Phase 0 gate clears |
| BAJAJ-AUTO stop/target display mismatch | Display only, not logic |
| nse_quarterly_results.py | Deleted — annual data has no swing-trade signal value |


---

## Monday Aug 17 Checklist

1. **Watch trailing stop logs** — look for:
   `Monitor: BAJAJ-AUTO high watermark →`
   `Monitor: BAJAJ-AUTO trailing stop →`

2. **Run bulk deal verification** during market hours:
   `python -c "import asyncio,sys; sys.path.insert(0,'.'); ..."`

3. **Run OI/PCR verification** during market hours

4. **Check delivery % in analysis cycle logs** — look for:
   `Delivery: BAJAJ-AUTO pct=X% avg=Y% signal=...`

---

## Next Session Priorities

1. Phase 3 — Parquet feature warehouse scaffolding
2. Consider invalidation condition prompt improvement in orchestrator

---

## Model Evaluation History

| Model | Result | Reason |
|---|---|---|
| qwen3:8b | ✅ ACCEPTED — all agents | Production tested. Wall clock competitive. think=false top-level API param. |
| qwen2.5:7b | Replaced | Was Technical/Fundamental/Fallback |
| llama3.1:8b | Replaced | Was Macro/Review/Orchestrator |
| Qwythos-9B-v2 | ❌ Rejected | Unsuppressible think blocks |
| AirLLM 70B | ❌ Rejected | 0.5–2 t/s, incompatible with 60-min cycle |

---

## Key Principles (Do Not Violate)

- Never skip Phase gates
- Never poison RAG — clear ChromaDB after manually closed losing trades
- Never touch APScheduler 15-min cycle until Phase 0 gate clears
- Trailing stop moves UP only for long, DOWN only for short — never reverse direction
- LLM reversal review: max 1/hour per position, only after 2+ deterministic gates
- think=false is top-level Ollama API field, NOT inside options dict
- Async lock — never parallelize Ollama calls
- Annual P&L data → watchlist exclusion filter only, not agent prompts
- NSE unofficial endpoints — plan paid vendor migration at Phase 5
- sec_bhavdata_full CSV has leading spaces on all column names except SYMBOL

