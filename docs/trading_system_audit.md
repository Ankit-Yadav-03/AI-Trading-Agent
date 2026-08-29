# Trading System Production Audit

## Executive Summary

This trading agent is a sophisticated paper-trading system for Indian equities (NSE) with an AI-driven analysis pipeline (Ollama + Gemini), deterministic risk rules, and a SQLite/ChromaDB persistence layer. The architecture is well-structured with clear separation of concerns: data ingestion → specialist signals (technical/fundamental/macro) → orchestrator synthesis → risk validation → human approval → execution → monitoring → review.

**Overall assessment:** The system is a **Functional Paper Trader (Level 2)** with significant gaps before real-capital deployment. The strategy logic is coherent and the risk framework is principled, but critical failures exist in: broker/database state reconciliation, order-state atomicity, market-data freshness guarantees, LLM output validation, and statistical validation of the trading edge. No live/paper trading track record with real fills is documented in the repository.

**Real-Capital Readiness: 38/100** — Not safe for real capital today.

---

## System Architecture & Actual Flow

```
Market Data (Upstox v3 REST)
    │
    ├─► DataIngestionAgent: OHLCV (200d), fundamentals (Screener.in), news (RSS), FII/DII, bulk deals, OI, delivery %, index, sector
    │
    ├─► TechnicalAgent (Ollama qwen3:8b): pandas-ta indicators → deterministic interpretations → LLM synthesis → SignalOutput(bias, confidence, key_factors)
    ├─► FundamentalAgent (Ollama): Screener fundamentals + bulk deals + news → LLM synthesis → SignalOutput
    ├─► MacroAgent (Ollama): NIFTY trend, sector perf, FII/DII, PCR, events → LLM synthesis → SignalOutput
    │
    ├─► OrchestratorAgent (Gemini 2.5 Flash primary): 3 signals + RAG memories → TradeThesis(direction, conviction, ATR multipliers, invalidation_condition)
    │       │
    │       ├─► Prices computed MECHANICALLY from ATR multipliers (entry=current, stop=entry±stop_mult×ATR, target=entry±target_mult×ATR)
    │       └─► RAG gated by minimum 10 memories (prevents noise)
    │
    ├─► RiskAgent (deterministic): validate_thesis() → position size (half-Kelly after 20 trades, flat 1% before), R:R≥1.45 net, sector cap 30%, max positions 10, cash buffer 10%, daily loss limit 6%
    │
    ├─► Human approval via UI (or AUTO_APPROVE_HIGH_CONVICTION)
    │
    ├─► ExecutionAgent: limit entry + stop order via BrokerInterface
    │       ├─► PaperBroker: SQLite state + Upstox sandbox smoke test + live prices from Upstox
    │       └─► UpstoxBroker (live mode): real orders
    │
    ├─► Position Monitor (5-min APScheduler job): live quote → high watermark → trailing stop → 4 deterministic reversal gates → optional LLM reversal_review (Gemini, 60-min cooldown) → scale-out at 60% progress → reentry logic
    │
    ├─► Close: limit order at bid/ask ±0.2%, stop cancelled, P&L computed via IndiaCostModel (STT, exchange, SEBI, GST, stamp duty, STCG/LTCG tax)
    │
    └─► ReviewAgent (Ollama): closed trade → Critique + TradeMemory stored in ChromaDB (market-stamped for RAG isolation)
```

---

## Confirmed Issues

| # | Issue | File/Function | Evidence | Severity |
|---|-------|---------------|----------|----------|
| 1 | **Order/DB atomicity violation — entry order placed, DB commit fails** | `execution_agent.py:136-152` | `place_limit_order` called, then `session.add(trade)` + `commit`. If commit fails after broker fills, trade exists at broker but not DB. No reconciliation. | CRITICAL |
| 2 | **Order/DB atomicity violation — stop order fails, entry cancelled but cancel may fail** | `execution_agent.py:209-240` | Stop placement exception → attempts `cancel_order(entry_order_id)`. If cancel also fails: "CRITICAL: entry order is LIVE but stop order failed AND cancel failed — manual intervention required". No automated recovery. | CRITICAL |
| 3 | **PaperBroker fills limit orders immediately at limit_price — no partial fill, no queue simulation** | `paper_broker.py:188-363` | `place_limit_order` simulates instant fill at `limit_price * (1±0.05%)`. Real limit orders sit on book; this overstates fill rate and understates slippage. | HIGH |
| 4 | **PaperBroker stop orders not monitored by background job — only checked in 5-min monitor** | `paper_broker.py:365-429` | `place_stop_order` writes `status="pending"` to SQLite. No separate watcher; `monitor_positions` polls live price and closes. If monitor crashes, stops are never triggered. | HIGH |
| 5 | **Market data freshness never proven — LTP fetched but no timestamp/age check** | `upstox_data.py:606-648` | `get_ltp()` returns price or None. Caller assumes fresh. No `quote_timestamp` validation. Stale quote → wrong limit price, wrong stop trigger. | HIGH |
| 6 | **LLM JSON parsing failures return empty dict → silent degradation to default/neutral** | `analysis_agent.py:44-59`, `orchestrator_agent.py:58-72`, `review_agent.py:34-47` | `_parse_llm_json` catches `JSONDecodeError`, logs error, returns `{}`. Downstream code proceeds with empty parsed → default signal or no-trade. No circuit breaker. | HIGH |
| 7 | **No reconciliation between broker state and internal state on startup** | `main.py:240-313` | `lifespan` initializes components, runs startup pipeline, starts scheduler. No `broker.get_positions()` vs `DB open trades` comparison. Orphaned broker orders/positions undetected. | CRITICAL |
| 8 | **Daily loss limit HALT_FLAG check uses portfolio.day_pnl_pct which may be 0 if broker fetch fails** | `jobs.py:900-930` | `portfolio = await broker.get_portfolio_state()` in try/except. On exception, `portfolio = None` and check is skipped with warning. Daily loss limit NOT enforced on broker failure. | CRITICAL |
| 9 | **Signal cache invalidation uses LTP without verifying LTP timestamp** | `jobs.py:1038-1043` | `_current_price = await data_ingestion_agent._market_data.get_ltp(ticker) or 0.0` → passed to `_is_signal_cache_valid`. If LTP is stale, cache incorrectly hits. | HIGH |
| 10 | **Orchestrator extracts ATR/price via regex from LLM summary string — brittle** | `orchestrator_agent.py:75-130` | `_extract_atr` and `_extract_current_price` regex-parse `raw_data_summary`. If LLM changes format, extraction fails silently → prices=0 → thesis skipped. | HIGH |
| 11 | **No idempotency keys on order placement — retries create duplicate orders** | `brokers/base.py:48-68`, `paper_broker.py:188-363` | `place_limit_order`/`place_stop_order` generate `uuid.uuid4()` internally. No client-provided idempotency key. Network retry = duplicate order. | HIGH |
| 12 | **RiskAgent position sizing uses portfolio_value from broker which may be stale** | `risk_agent.py:86-140`, `rules.py:116-160` | `portfolio_value` passed from `jobs.py` (fetched once per cycle). If broker API fails, defaults to 50,000. Position size computed on wrong equity. | HIGH |
| 13 | **ChromaDB retrieval has no similarity threshold — returns noise memories** | `vector_store.py:67-127` | `retrieve_similar` returns top-k by cosine distance regardless of score. Low-similarity memories injected into orchestrator prompt. | MEDIUM |
| 14 | **No circuit breaker on LLM quota exhaustion — falls back silently** | `router.py:136-173` | `_route_gemini` checks quota, falls back to Ollama. No alert, no HALT_FLAG. System degrades to local model without operator awareness. | MEDIUM |
| 15 | **ExecutionAgent uses `session.expunge(position)` to detach objects — fragile** | `execution_agent.py:1050-1055`, `1345-1350` | `session.expunge(position)` called before `close_position`. If subsequent code accesses `position`, it's detached. Multiple expunge paths. | MEDIUM |
| 16 | **PaperBroker `get_live_quote` returns bid=ask=last — no spread, no depth** | `paper_broker.py:576-589` | Returns `{"bid": price, "ask": price, "last": price}`. ExecutionAgent adds 0.2% buffer. Real market has spread; this underestimates fill difficulty. | MEDIUM |
| 17 | **Scheduler jobs have `misfire_grace_time` but no overlap protection** | `main.py:191-230` | `analysis_cycle` (60 min) and `position_monitor` (5 min) run independently. Long analysis cycle can overlap with monitor. No mutex. | MEDIUM |

---

## Strongly Suspected Issues

| # | Issue | Why Suspected | Investigation Needed |
|---|-------|---------------|---------------------|
| 1 | **LLM confidence calibration drift** | Prompts demand varying confidence per ticker, but no validation that LLM actually obeys. Confidence bands in prompts are complex. | Log confidence distributions per agent per ticker over time; compare to actual outcomes. |
| 2 | **RAG memory pollution across market regimes** | Memories stored with `market_regime` but retrieval only filters by `market`. A "bull_trend" memory retrieved in "bear_trend" may bias orchestrator. | Check `vector_store.py:67-127` — `where_clause` only has `market`. Add `market_regime` filter. |
| 3 | **Capital rotation may create wash trades** | `_attempt_capital_rotation` closes weakest position and immediately opens new one. No minimum hold time, no transaction cost recovery check. | Simulate rotation frequency vs cost drag. |
| 4 | **Scale-out reentry uses cached signals without regime check** | `_execute_scale_reentry` checks `_is_signal_cache_valid` but only for price/regime at reentry time. Original thesis regime may differ. | Trace regime at entry vs reentry. |
| 5 | **FII/DII data from NSE API may be delayed by 1 day** | `nse_fii_dii.py` not read but `fetch_fii_dii_flow()` called in ingestion. NSE publishes previous day data. | Verify data freshness; if T-1, macro signal is stale. |
| 6 | **Trailing stop activation logic may ratchet incorrectly on gaps** | `monitor_positions` updates trailing stop on every 5-min tick. Gap open → large move → trailing stop jumps. | Test with gap scenarios. |

---

## Strategy & Trading Logic Audit

### Entry Logic (Reverse-Engineered)
1. **Watchlist** → active tickers from SQLite
2. **Ingestion** → OHLCV, fundamentals, news, FII/DII, OI, delivery, bulk deals
3. **Three specialist agents** (sequential, Ollama):
   - Technical: deterministic indicator interpretations + news/OI/delivery → bias + confidence
   - Fundamental: Screener ratios + bulk deals + news → bias + confidence
   - Macro: NIFTY trend + sector + FII/DII + PCR + events → bias + confidence
4. **Orchestrator** (Gemini primary):
   - Reads market regime (bull/bear/sideways + vol) computed from NIFTY
   - Synthesizes 3 signals + RAG memories (if ≥10 stored)
   - **Decision rules:**
     - 3 aligned bullish → LONG (high conviction if all conf >0.6)
     - 2 aligned bullish → LONG (medium)
     - 3 aligned bearish → SHORT (high if all conf >0.6)
     - 2 aligned bearish → SHORT (medium) — **neutral fundamental does NOT block**
     - Conflicting → no_trade (must cite exact signal values)
   - Outputs: direction, conviction, `stop_atr_multiplier` (0.8–2.5), `target_atr_multiplier` (≥1.5 R:R), invalidation_condition (price level), thesis_text
5. **Prices computed mechanically**: entry=current_price, stop=entry±stop_mult×ATR, target=entry±target_mult×ATR
6. **RiskAgent**: validates R:R≥1.45 net, position size (half-Kelly after 20 trades), sector cap, max positions, cash buffer, daily loss limit
7. **Human approval** (or auto-approve high conviction)

### Exit Logic
- **Hard stop**: live price ≤ stop (long) / ≥ stop (short) → immediate close
- **Target hit**: live price ≥ target (long) / ≤ target (short) → immediate close
- **Trailing stop**: activates after 1% profit, trails at `trailing_stop_pct` (derived from initial stop distance)
- **Reversal gates** (2 of 4 required for LLM review):
  1. Profit giveback >1.5% from peak
  2. RSI <45 (long) / >55 (short)
  3. MACD bearish/bullish crossover with histogram deteriorating
  4. Price below/above EMA20
- **LLM reversal_review** (Gemini, 60-min cooldown): "exit" or "hold"
- **Scale-out**: at 60% of entry→target progress → close entire position → mechanical reentry (same shares, fresh ATR multipliers, max 1 reentry/day)

### Risk Controls
- **Per-trade risk**: 1% portfolio (flat) → half-Kelly after 20 trades (capped at MAX_PORTFOLIO_RISK_PCT=2%)
- **Max positions**: 10 (trending) / 5 (sideways) / 5 (unknown)
- **Sector concentration**: 30%
- **Cash buffer**: 10% of position cost
- **Daily loss limit**: 6% portfolio → HALT_FLAG
- **Min R:R**: 1.45 net of costs
- **Min viable profit**: 1.5× round-trip costs

### Strategy Gaps
- **No statistical validation**: No backtest results, no walk-forward, no out-of-sample, no live/paper track record in repo
- **No edge measurement**: No win rate, expectancy, Sharpe, max drawdown documented
- **Signal quality unmeasured**: No confusion matrix, no calibration plots for LLM confidence
- **Regime classifier unvalidated**: `classify_market_regime` uses EMA slope + returns — no evidence it predicts forward returns
- **Capital rotation untested**: No simulation of rotation drag vs benefit

**Verdict: Strategy is NOT statistically validated.**

---

## Market Data & Signal Integrity

| Component | Status | Issues |
|-----------|--------|--------|
| OHLCV (Upstox v3) | Functional | Chunked yearly requests; no gap detection; no adjustment for corporate actions |
| Fundamentals (Screener.in) | Functional | Scraping-based; no SLA; schema changes break parser silently |
| News (Google RSS + Business Standard) | Functional | Relevance filter keyword-based; no de-dup across sources; sentiment heuristic |
| FII/DII (NSE) | **Suspect** | Likely T-1 data; used as same-day signal |
| Bulk/Block deals (NSE) | Functional | Parse HTML; fragile |
| OI/PCR (NSE) | Functional | Only near-month; no IV data |
| Delivery % (NSE) | Functional | T-1 typically |
| LTP (Upstox v2) | **Unproven freshness** | No timestamp validation; sandbox returns zeros |
| Instrument mapping | Manual | `nse_instruments.json` must be downloaded/updated manually |

**Critical gap:** No market data freshness SLA or staleness detection. System assumes data is current because API returned 200.

---

## AI/LLM & RAG Audit

### LLM Architecture
- **Tier 1 (Ollama local)**: technical, fundamental, macro, review — qwen3:8b
- **Tier 2 (Gemini 2.5 Flash)**: orchestrator, reversal_review — RPD budget 19/day
- **Tier 3 (Azure)**: escalation only (monthly_review, live_position_reeval)
- **Routing**: hardcoded in `ROUTING_MAP`; quota enforced via SQLite

### LLM Risks
| Risk | Status | Evidence |
|------|--------|----------|
| JSON parse failure → silent default | **CONFIRMED** | `_parse_llm_json` returns `{}` on error |
| Confidence calibration | **UNKNOWN** | No validation logs; prompts complex |
| Hallinated prices | **MITIGATED** | Orchestrator outputs ATR multipliers only; prices computed mechanically |
| RAG noise injection | **CONFIRMED** | No similarity threshold in `retrieve_similar` |
| Cross-market memory leak | **MITIGATED** | Memories stamped with `market`; retrieval filters by market |
| Quota exhaustion silent fallback | **CONFIRMED** | Router falls back to Ollama, logs warning only |
| Prompt injection via news/data | **POSSIBLE** | News headlines injected directly into prompts; no sanitization |

### RAG Assessment
- ChromaDB with cosine similarity
- Minimum 10 memories before retrieval activates (good)
- Market-filtered (good)
- **No regime filter** (bad — bull memories retrieved in bear market)
- **No outcome filter option used** (orchestrator doesn't filter by win/loss)
- Memory document truncated to 800 chars (review_agent.py:200) — may lose context

---

## Risk Management Audit

| Rule | Implementation | Gap |
|------|----------------|-----|
| Per-trade risk ≤2% | `rules.py:150-160` half-Kelly capped | Kelly uses trade history stats — if history biased, sizing biased |
| Max positions | `rules.py:102-106` + regime-adjusted in `jobs.py:236-248` | Regime cap checked in cycle, but not enforced at order time |
| Sector concentration ≤30% | `rules.py:108-113` | Computed from `portfolio.positions` snapshot — stale if positions changed |
| Daily loss limit 6% | `jobs.py:900-930` HALT_FLAG | **Skipped if broker fetch fails** (see Confirmed #8) |
| Cash buffer 10% | `rules.py:173-190` | Scales down position; may produce 0 shares → violation |
| R:R ≥1.45 net | `rules.py:233-237` + orchestrator auto-correct | Orchestrator auto-corrects target multiplier (line 393-406) — hides poor LLM output |
| Stop loss mandatory | `execution_agent.py:209-240` | Stop order placed; if fails, entry cancelled. **But cancel can fail** (Confirmed #2) |
| No market orders | `execution_agent.py` uses limit only | Good. But limit buffer 0.2% may not fill in fast moves |

**Critical flaw:** Risk checks run once per cycle on stale portfolio snapshot. No intra-cycle risk re-validation. A position opened early in cycle consumes cash/limits but portfolio not refreshed until next cycle.

---

## Order Execution & Broker Audit

### PaperBroker (BROKER=paper)
- **State**: SQLite (cash, positions, orders) — persists across restarts ✓
- **Prices**: Upstox live LTP (requires live token) ✓
- **Order simulation**: Instant fill at limit ±0.05% slippage ✗ (unrealistic)
- **Stop orders**: Stored pending; triggered by 5-min monitor ✗ (no dedicated watcher)
- **Sandbox smoke test**: Validates order format; failure doesn't block paper trade ✓
- **Reconciliation**: None on startup ✗

### UpstoxBroker (BROKER=upstox live)
- **Order APIs**: V3 place/cancel/modify — retry with backoff ✓
- **Portfolio/positions/quotes**: **NOT available in sandbox** — returns zeros/empty
- **Live mode**: All APIs work (requires daily token refresh)
- **Order status mapping**: 13 Upstox statuses → internal 4 statuses ✓
- **Idempotency**: **None** — no client order ID support

### Execution Gaps
1. **No order state machine**: Order placed → status "pending" → monitor never polls broker for fill confirmation. Assumes fill or relies on 5-min monitor.
2. **Partial fills unhandled**: `OrderResult.filled_qty` exists but logic assumes full fill.
3. **Unknown order state**: If broker timeout, order status unknown. No reconciliation job.
4. **Duplicate order risk**: No idempotency key on retry (Confirmed #11).
5. **Broker/DB divergence**: No periodic sync; no drift detection.

---

## Database, State & Reconciliation Audit

### SQLite Schema
- `trades`: open/closed, P&L, broker_order_id, stop_order_id, high_watermark, trailing_stop_pct, entry_source, reentry_count, hit_target (ML label)
- `trade_theses`: pending/approved/rejected/expired, approval_notes, approved_by
- `signals`: per-agent per-ticker per-run
- `no_trade_log`: orchestrator no_trade with full signal context
- `paper_account`: single-row capital state
- `paper_positions`: per-ticker position with stop/target/trailing
- `paper_orders`: full audit trail
- `cycle_summary`: per-cycle metrics
- `system_flags`: HALT_FLAG
- `ticker_signal_cache`: price+regime for cache invalidation
- `quota_usage`: daily LLM call counts

### State Divergence Risks
| Scenario | Detection | Recovery |
|----------|-----------|----------|
| Broker fill, DB commit fails | None | Manual |
| DB commit, broker reject | None (paper: simulated fill always succeeds) | Manual |
| Process crash between entry+stop | Orphaned entry order | Manual |
| Restart with open positions | Positions loaded from DB; broker state not compared | None |
| Stop triggered but close_order fails | Monitor logs error; position stays open | Manual |

**No automated reconciliation job exists.** This is a blocker for real capital.

---

## Scheduler, Concurrency & Recovery Audit

### APScheduler Jobs
| Job | Interval | Misfire Grace | Concurrency Risk |
|-----|----------|---------------|------------------|
| analysis_cycle | 60 min | 120s | Long cycle overlaps with position_monitor |
| position_monitor | 5 min | 60s | Reads/writes same trades as analysis_cycle |
| quota_reset | daily 00:01 | — | Low |
| review_sweep | 30 min | — | Reads closed trades |
| weekly_summary | Fri 15:35 | — | Low |

### Concurrency Issues
- **No locks** between `analysis_cycle` and `position_monitor` on same `Trade`/`PaperPosition` rows
- `session.expunge()` used to detach objects — fragile under concurrent access
- SQLite `aiosqlite` with `check_same_thread=False` — but no connection pooling; single engine
- **No transaction isolation** between jobs — dirty reads possible

### Recovery
- **Startup**: Runs `scripts/startup_data_pipeline.py` (downloads bhavcopy, appends features) — if fails, continues with stale data (warning only)
- **No broker state sync** on startup
- **No open position reconciliation** on startup
- **HALT_FLAG**: Set on daily loss limit; only user can clear via dashboard

---

## Testing & Statistical Validation

| Test Type | Status | Evidence |
|-----------|--------|----------|
| Unit tests | **None found** | No `tests/` directory; no `pytest` config |
| Integration tests | **None** | — |
| Backtest | **Scripts exist** (`signal_replay.py`, `signal_replay_*.csv`) but no results documented | CSV outputs exist but no analysis |
| Walk-forward | **None** | — |
| Paper trading log | **SQLite has paper tables** but no exported results in repo | `trading_agent.db` exists but not analyzed |
| Strategy validation | **Not statistically validated** | No win rate, expectancy, Sharpe, max DD reported |

**The `data/signal_replay_*.csv` files suggest replay capability but no validation report exists.**

---

## Observability & Operational Gaps

| Area | Status | Gap |
|------|--------|-----|
| Logging | Structured, file+stdout | No log aggregation; no alerting on ERROR/CRITICAL |
| Metrics | CycleTracker saves CycleSummary | No Prometheus/Grafana; no real-time dashboards |
| WebSocket | Live updates to frontend | No authentication; no reconnection logic in `ws.js` |
| Health checks | `/api/system/health` | Only checks DB; not broker, data, LLM |
| Audit trail | ExecutionLog, PaperOrder, NoTradeLog | Good for post-mortem; no real-time anomaly detection |
| Configuration | `.env` + `config.py` | No validation of required keys at startup (some checked lazily) |
| Secrets | In `.env` | No vault; `.env` in repo root (gitignored?) |

---

## Real-Capital Readiness

| Area | Score | Main Concern |
|------|-------|--------------|
| Software reliability | 45/100 | No tests, concurrency bugs, silent LLM failures |
| Market-data reliability | 40/100 | No freshness proof, single source, no failover |
| Strategy validity | 20/100 | **Not statistically validated** — no backtest evidence |
| Risk management | 55/100 | Good rules but run on stale data; HALT_FLAG bypassable |
| Execution reliability | 35/100 | No order state machine, no reconciliation, instant-fill simulation |
| State/reconciliation | 25/100 | **No startup reconciliation**, no periodic sync |
| Failure recovery | 30/100 | Manual intervention required for most failure modes |
| Observability | 45/100 | Logs only; no alerting, no metrics pipeline |
| Security | 40/100 | Secrets in .env, no API auth on WS, no TLS config |
| Statistical validation | 10/100 | **Zero documented evidence of edge** |

### Overall Real-Capital Readiness: **38/100**

### Maturity Level: **2 — Functional Paper Trader**

---

## Critical Failure Scenarios

| # | Scenario | Trigger | Current Behavior | Financial Consequence | Detection/Recovery | Severity | Required Fix |
|---|----------|---------|------------------|----------------------|-------------------|----------|--------------|
| 1 | **Stale market data** | Upstox LTP returns T-1 price; no timestamp check | Uses stale price for limit/stop | Wrong entry, stop too tight/wide, target missed | None | CRITICAL | Add quote timestamp validation; reject quotes >5s old |
| 2 | **Wrong timeframe/candle** | `get_ohlcv` returns daily but indicator expects intraday | Indicators computed on daily data | All signals wrong | None | CRITICAL | Verify candle interval in response; log timeframe |
| 3 | **Broker timeout on entry** | Upstox API hangs >20s | `asyncio.to_thread` times out? Exception raised → trade aborted | Missed entry; or partial fill unknown | Logs error; no retry with idempotency | HIGH | Add idempotency keys; async HTTP with timeout; order status polling |
| 4 | **Unknown order state** | Network partition after order sent | OrderResult status="pending"; monitor doesn't poll broker | Phantom position or missed fill | None | CRITICAL | Implement order reconciliation job; poll broker order status |
| 5 | **Duplicate order** | Retry on timeout without idempotency | New uuid each call → two orders at broker | Double position, double risk | None | CRITICAL | Client-provided idempotency key; deduplicate on broker |
| 6 | **Partial fill** | Limit order partially filled | PaperBroker: always full fill. UpstoxBroker: `filled_qty` returned but ignored | Position size mismatch; stop qty wrong | None | HIGH | Handle partial fills; adjust stop qty; re-submit remainder |
| 7 | **Missing/orphaned stop** | Stop order placement fails + entry cancel fails | CRITICAL log; position open with no stop | Unlimited downside | Log only | CRITICAL | Atomic entry+stop placement; if stop fails, guarantee entry cancel |
| 8 | **Process crash with open positions** | SIGKILL, power loss, OOM | On restart: DB has open trades; broker state unknown | Positions unmonitored; stops not working | None | CRITICAL | Startup reconciliation: broker.get_positions() vs DB; resume monitoring |
| 9 | **Database failure** | SQLite locked, disk full, corruption | SQLAlchemy exception → rollback; trade lost | Inconsistent state | Logs error | HIGH | WAL mode; backup; health check; read-replica |
| 10 | **Broker disconnect** | Upstox token expiry, network down | `get_live_quote` returns 0/None; monitor skips ticker | Stops not checked; positions unmanaged | Warning log | HIGH | Token auto-refresh; circuit breaker; alert on repeated failures |
| 11 | **LLM failure** | Ollama/Gemini down, quota exhausted | Falls back (Gemini→Ollama) or raises (Ollama) | Degraded analysis; orchestrator skipped | Warning log | HIGH | Circuit breaker; HALT_FLAG on Tier 1 failure; queue for retry |
| 12 | **Malformed LLM output** | JSON parse error | `_parse_llm_json` returns `{}` → default signal | Neutral signal injected; may block valid trade or allow bad one | Error log | HIGH | Strict schema validation; reject non-conforming; retry once |
| 13 | **Bad LLM decision** | Hallucinated bias, wrong multipliers | RiskAgent validates R:R, prices; but direction/conviction unchecked | Loss-making trade approved | ReviewAgent post-hoc | MEDIUM | Confidence calibration tracking; shadow mode before live |
| 14 | **Extreme volatility** | ATR spikes, gap open | Trailing stop uses fixed pct; scale-out at 60% | Stop hit on noise; scale-out at wrong level | None | MEDIUM | Volatility-adjusted trailing; gap handling in monitor |
| 15 | **Trading halt** | NSE circuit breaker, stock suspended | `is_market_open()` returns True; quote fails | Orders rejected; positions frozen | None | MEDIUM | Check market status API; detect halted stocks via quote |
| 16 | **Cache error** | Signal cache stale but marked valid | Reuses old signals for new price | Thesis based on stale data | None | HIGH | Add cache versioning; force refresh on regime change |
| 17 | **Scheduler race** | analysis_cycle (60min) overlaps position_monitor (5min) | Both read/write Trade/PaperPosition | Lost updates, corrupted state | None | MEDIUM | Distributed lock (Redis) or single-threaded executor |
| 18 | **Restart with open positions** | Deploy/update with live positions | Loads DB positions; no broker sync | DB/broker divergence | None | CRITICAL | **Startup reconciliation mandatory** |
| 19 | **Broker/DB divergence** | Any async failure | No detection | Phantom positions, missing stops | Manual audit | CRITICAL | Periodic reconciliation job; drift alerts |

---

## Top Blockers Before Real Capital

| Priority | Blocker | File/Function | Description |
|----------|---------|---------------|-------------|
| **P0** | **No broker/DB reconciliation on startup** | `main.py:lifespan` | System assumes DB state = broker state. Orphaned orders, missing stops, phantom positions undetected. |
| **P0** | **Order/DB atomicity violations** | `execution_agent.py:136-240` | Entry placed → DB fails = ghost trade. Stop fails → entry cancel fails = naked position. |
| **P0** | **Daily loss limit bypassable** | `jobs.py:900-930` | If `broker.get_portfolio_state()` fails, HALT_FLAG not checked. Unlimited daily loss possible. |
| **P0** | **Market data freshness unproven** | `upstox_data.py:606-648`, `jobs.py:1038` | LTP used without timestamp validation. Stale data → wrong prices, stops, signals. |
| **P0** | **Strategy not statistically validated** | — | No backtest, walk-forward, or paper track record proving edge. Deploying unvalidated strategy = gambling. |
| **P1** | **No order state machine / unknown order handling** | `brokers/base.py`, `execution_agent.py` | Orders assumed filled or pending forever. No polling, no reconciliation, no timeout handling. |
| **P1** | **PaperBroker instant-fill simulation** | `paper_broker.py:188-363` | Limit orders fill instantly at limit. Real fills partial, delayed, or never. Paper results not predictive. |
| **P1** | **LLM JSON parse failures silent** | `analysis_agent.py:44-59`, `orchestrator_agent.py:58-72` | Parse error → empty dict → default neutral signal. No circuit breaker, no alert. |
| **P1** | **No idempotency on order placement** | `brokers/base.py:48-68` | Retries create duplicate orders. Network blip = double position. |
| **P1** | **Risk checks on stale portfolio snapshot** | `jobs.py:828-844`, `risk_agent.py:86-140` | Portfolio fetched once per cycle. Intra-cycle trades don't update available cash/limits. |
| **P2** | **Scheduler concurrency without locks** | `main.py:191-230`, `jobs.py` | Analysis cycle and position monitor concurrently mutate same DB rows. |
| **P2** | **RAG retrieves noise memories** | `vector_store.py:67-127` | No similarity threshold; cross-regime contamination. |
| **P2** | **FII/DII data likely stale (T-1)** | `market_data/nse_fii_dii.py` (not read) | Macro signal uses yesterday's flows as today's signal. |
| **P2** | **Capital rotation untested, may wash trade** | `jobs.py:583-784` | No min hold, no cost recovery check, rotates on signal alignment only. |
| **P3** | **No observability/alerting stack** | — | Logs only. No PagerDuty, no metrics, no real-time anomaly detection. |
| **P3** | **Secrets management** | `.env` in repo root | No vault, no rotation, `.env` easily committed. |
| **P3** | **WebSocket unauthenticated** | `api/websocket.py` | Any browser can connect; no auth, no TLS in dev. |

---

## Recommended Fix Roadmap

### Before Any Real Capital (P0 — Must Fix)
1. **Implement startup reconciliation** (`main.py:lifespan`): `broker.get_positions()` + `broker.get_orders()` vs DB open trades/positions. Log/alert on divergence. Auto-reconcile where safe.
2. **Atomic order placement**: Wrap entry+stop in single transaction. If stop fails, guarantee entry cancel (with retry). Use DB transaction + broker idempotency key.
3. **Enforce daily loss limit unconditionally**: Move HALT_FLAG check before portfolio fetch. If broker fails, use conservative estimate (last known + max theoretical loss) or HALT.
4. **Market data freshness guarantees**: Every `get_ltp`/`get_ohlcv` must return `(price, timestamp)`. Reject if `now - timestamp > 5s` (LTP) or `> 1h` (OHLCV during market hours).
5. **Statistical validation**: Run `signal_replay.py` on 2+ years data. Publish walk-forward results: win rate, expectancy, Sharpe, max DD, turnover. **No real capital without positive expectancy evidence.**

### Before Small Controlled Capital (P1 — Must Fix)
6. **Order state machine**: Poll broker order status after placement. Handle `partial_fill`, `rejected`, `expired`. Store broker order ID + client idempotency key.
7. **Realistic paper broker**: Queue limit orders; fill on price cross + volume; simulate partial fills; model spread and queue position.
8. **LLM output validation**: JSON schema validation (Pydantic) on every LLM response. On failure: retry once (different temp), then circuit breaker → HALT_FLAG for that task type.
9. **Idempotency keys**: Generate `client_order_id = f"{thesis_id}-{side}-{nonce}"`; pass to broker; deduplicate on retry.
10. **Intra-cycle risk refresh**: Re-fetch portfolio cash/positions before each thesis execution, not once per cycle.

### Before Scaling Capital (P2 — Should Fix)
11. **Scheduler serialization**: Run analysis_cycle and position_monitor sequentially (single executor) or add row-level locks (Redis).
12. **RAG quality**: Add similarity threshold (e.g., cosine >0.75); filter by `market_regime`; weight by outcome (wins > losses).
13. **FII/DII freshness**: Verify data timestamp; if T-1, label as such in macro prompt; don't treat as current.
14. **Capital rotation guardrails**: Min 5-day hold before rotation; require candidate net_profit_at_target > rotation_costs; max 1 rotation/day portfolio-wide.
15. **Volatility-adjusted trailing stops**: Use ATR multiple instead of fixed pct; widen on high vol regime.

### Later Improvements (P3 — Nice to Have)
16. **Observability stack**: Prometheus metrics (cycle latency, LLM tokens, order latency, P&L), Grafana dashboards, Alertmanager on ERROR/CRITICAL/HALT_FLAG.
17. **Secrets vault**: HashiCorp Vault or AWS Secrets Manager; rotate tokens automatically.
18. **WebSocket auth + TLS**: JWT auth; WSS in production.
19. **Multi-broker support**: Abstract broker failover; paper↔live shadow mode.
20. **Automated backtest pipeline**: CI job running walk-forward monthly; regression detection on strategy metrics.

---

## Final Verdict

### Is it safe for real capital today?
**No.** Multiple P0 blockers exist that can cause unbounded losses (no reconciliation, atomicity violations, bypassable risk limits, unvalidated strategy).

### What is the single most dangerous flaw?
**No broker/DB reconciliation on startup** combined with **order/DB atomicity violations**. A crash or network partition can leave the system with phantom positions, missing stops, or ghost orders — and the system will not detect or recover from this automatically.

### What are the top 5 blockers?
1. No startup reconciliation (broker vs DB)
2. Order/DB atomicity violations (entry without stop, stop without entry)
3. Daily loss limit bypassable on broker failure
4. Market data freshness never verified
5. Strategy has zero statistical validation

### Is the strategy actually validated?
**No.** No backtest results, no walk-forward, no out-of-sample, no live/paper track record with real fills documented in the repository. The `signal_replay_*.csv` files exist but no analysis is present.

### Is execution production-grade?
**No.** Paper broker simulates instant fills; live broker has no order state polling, no partial fill handling, no idempotency, no reconciliation. Unknown order states are unhandled.

### Can the system survive broker/API/database/process failures?
**No.** Most failure modes require manual intervention. No automated recovery for: broker timeout, partial fill, DB commit failure, process crash with open positions, broker disconnect.

### Can hard risk limits be guaranteed?
**No.** Daily loss limit is skipped if broker fetch fails. Position limits checked on stale snapshot. Sector concentration computed on stale positions. No intra-cycle re-validation.

### Can market-data freshness be proven?
**No.** LTP and OHLCV returned without timestamps. No staleness detection. System assumes API success = fresh data.

### Can broker state be reconciled with internal state?
**No.** No reconciliation job exists. No periodic sync. Startup does not compare.

### What percentage of the required work is complete?
**~45%.** Core pipeline works for paper trading. Infrastructure (DB, scheduling, LLM routing, risk rules) is solid. But production hardening (reconciliation, atomicity, validation, observability, statistical proof) is largely missing.

### What must happen before deploying even ₹1?
1. Implement startup broker/DB reconciliation
2. Fix order/DB atomicity (entry+stop as unit)
3. Make daily loss limit unconditional
4. Add market data freshness validation
5. Complete statistical validation (walk-forward backtest with positive expectancy)
6. Add order state machine with polling + idempotency
7. Replace instant-fill paper broker with realistic simulation

---

**STATUS:** NOT READY FOR REAL CAPITAL  
**READINESS:** 38/100  
**ESTIMATED COMPLETION:** 45%  
**BIGGEST RISK:** Broker/DB state divergence leading to unmonitored positions or phantom orders  
**TOP 3 BLOCKERS:**  
1. No startup reconciliation  
2. Order/DB atomicity violations  
3. Strategy not statistically validated  

**NEXT PRIORITY:** Implement startup reconciliation (`main.py:lifespan`) — this single fix detects the majority of state divergence scenarios and is a prerequisite for all other safety measures.