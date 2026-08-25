# Actual Architecture

## Scope and status labels
This document describes the implementation found in source as audited on 2026-08-10. `IMPLEMENTED` means reachable in the default startup path. `PARTIAL` means a path exists but its contract is incomplete. `CONFIGURED-BUT-UNUSED` means construction or settings exist without runtime calls. `DEAD/UNREACHABLE` means no production caller was found. `DOCUMENTATION/IMPLEMENTATION MISMATCH` means prose disagrees with source.

## Runtime topology

```text
uvicorn main:app
  -> FastAPI app import
  -> lifespan startup
       -> init_db() creates SQLAlchemy tables in storage/trading_agent.db
       -> _build_all_components()
            -> get_market_data() -> UpstoxData
            -> get_broker() -> PaperBroker (default) or UpstoxBroker
            -> INCalendar, IndiaCostModel
            -> OllamaClient + NVIDIA/Gemini/Azure clients
            -> LLMRouter (ordinary tasks -> Ollama; explicit escalation -> Azure)
            -> VectorStore (persistent ChromaDB)
            -> DataIngestionAgent
            -> AnalysisAgent x3
            -> OrchestratorAgent
            -> RiskAgent
            -> ExecutionAgent
            -> ReviewAgent
       -> seed_and_screen(market_data)
            -> fetch OHLCV for NIFTY50 universe
            -> pure pandas ranking, earnings filter, sector cap
            -> update watchlist.active
       -> refresh_earnings_cache(active tickers)
       -> _build_scheduler(); scheduler.start()
       -> route dependency injection
       -> yield
  -> background jobs and API requests
```

## Scheduler jobs
Registered in `main._build_scheduler()`:

| Job | Trigger | Actual behavior |
|---|---|---|
| `analysis_cycle` | interval, default 60 minutes | Full cycle, guarded by market-open/trading-day/halt checks |
| `position_monitor` | every 5 minutes | Poll open SQLite trades and close on live quote crossing thesis levels |
| `quota_reset` | cron 00:01 | Calls `QuotaManager.reset_daily()` |
| `review_sweep` | every 30 minutes | Reviews closed/stopped-out trades with `review_completed == 0` |
| `weekly_summary` | Friday 15:35 | Aggregates all closed/stopped-out trades; no weekly time filter |

`docs/APSCHEDULER_POSITION_MONITORING.md` says Sunday in one table/diagram, but source registers Friday. The source is authoritative.

No `max_instances` or distributed job lock is configured. Manual `/api/watchlist/trigger-cycle` schedules the same cycle function as a background task.

## Analysis cycle
Entry: `scheduler.jobs.run_analysis_cycle`.

1. `INCalendar.is_market_open_now()` and `is_trading_day()` guard execution.
2. `check_halt_flag()` reads `SystemFlag(HALT_FLAG)`. On DB error it returns false.
3. Active watchlist is read from `WatchlistItem`.
4. Broker portfolio is fetched. On error, the cycle uses 100,000 value, 100,000 cash, zero positions.
5. `UpstoxData.get_market_index_data(60)` is fetched and `classify_market_regime()` computes NIFTY EMA20/EMA50, returns, and high-low ATR proxy.
6. For each ticker, same-day thesis dedupe runs, then open-position skip, earnings blackout, and ingestion.
7. `DataIngestionAgent.run()` fetches shared index/sector/FII-DII and per-ticker daily OHLCV, Screener fundamentals, and RSS news.
8. Three `AnalysisAgent` instances run sequentially: technical, fundamental, macro. Each makes one Ollama call unless data is missing or the call fails.
9. `OrchestratorAgent.run()` retrieves Chroma memories only when collection count is at least 10, calls Ollama, parses JSON, and mechanically computes entry/stop/target from current price plus ATR multipliers.
10. Python conviction sanity logic downgrades high conviction if fewer than three signals are active and downgrades medium/high when fewer than two active signals align.
11. `RiskAgent.run()` computes deterministic rules and sizing, then the thesis is persisted whether approved or rejected.
12. Approved theses are normally pending for UI review. With `AUTO_APPROVE_HIGH_CONVICTION=True` and a matching confidence gate, the cycle marks audit fields and calls `execution_agent.execute_thesis(...)`.
13. No-trade and risk-blocked decisions write `NoTradeLog` entries.
14. `CycleTracker.save()` writes one cycle summary; websocket events are broadcast.

### Important source inconsistency
`ExecutionAgent` defines `execute_approved_thesis()`, not `execute_thesis()`. `scheduler.jobs` calls `execution_agent.execute_thesis` in the auto-approval branch. With auto-approval enabled, that branch raises `AttributeError`, is caught, and leaves the thesis pending. Manual UI approval calls the existing `execute_approved_thesis` method. This makes configured auto-approval effectively broken in the inspected source.

## Human/API execution flow
`POST /api/thesis/{id}/approve` changes a pending thesis to approved, sets `approved_by=user`, commits, and adds `_execute_approved_thesis` as a FastAPI background task. That task loads the thesis and calls `ExecutionAgent.execute_approved_thesis()`.

The execution agent:
- checks market hours and `thesis.status == approved`;
- obtains a live quote and changes the limit price using a 0.2% buffer;
- places an entry limit order;
- uses the returned fill if present, otherwise the submitted limit price;
- adjusts thesis stop/target for fill drift;
- attempts a stop order, but treats failure as non-fatal;
- creates an open `Trade` record and an `ExecutionLog` row.

`PaperBroker` fills limits immediately at a deterministic 0.05% simulated adverse adjustment and updates SQLite paper account/position/order tables. `UpstoxBroker` returns `pending` after order submission; the execution agent still creates an open trade immediately and does not reconcile it later in the scheduler.

## Monitoring and close
`run_position_monitor()` checks the calendar and halt flag, then `ExecutionAgent.monitor_positions()` polls SQLite open trades. It resolves an instrument key, fetches a quote, loads the thesis, compares `last` against stop/target, and calls `close_position()`.

`close_position()` cancels the stop on a best-effort basis, places a reverse limit order, immediately marks the trade closed, computes P&L from the requested exit price rather than confirmed fill state, and writes an execution log. For stop hits it first saves `closed`, then changes the same object to `stopped_out`. There is no independent broker position reconciliation.

## Review and memory
`run_review_pending()` finds closed/stopped-out trades and calls `ReviewAgent.run()`. The reviewer calculates P&L, calls the review prompt through Ollama, parses a dataclass-like critique, creates `TradeMemory`, upserts it into ChromaDB, and only then sets `Trade.review_completed = 1`.

The memory path is storage plus retrieval, not parameter learning. Memories are filtered by market and similarity query; no similarity threshold, recency filter, calibration, or outcome weighting is applied by `OrchestratorAgent`.

## API and frontend
FastAPI mounts routes for dashboard, thesis, trades, watchlist, stats, paper stats, cycles, system, and `/ws`. Static HTML/JS pages are served for dashboard, thesis, trades, watchlist, stats, and cycles. There is no authentication or authorization layer in the route declarations.

## Initialization and deployment
`start.bat` creates/activates `venv`, installs requirements, and starts Uvicorn on `0.0.0.0:8000`. README instead documents a 127.0.0.1 bind. No Docker, service manager, health supervision, Alembic, CI, or deployment manifest was found.
