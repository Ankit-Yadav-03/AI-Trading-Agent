# APScheduler Position Monitoring — Complete Flow Documentation

> **System:** AI Trading Agent  
> **Scheduler:** `apscheduler` (`AsyncIOScheduler`)  
> **Market:** NSE (India) — 09:15–15:30 IST, Monday–Friday  
> **Broker:** PaperBroker (simulated) / Upstox (live)  
> **Database:** SQLite via SQLAlchemy async (`aiosqlite`)  
> **Logging:** Rotating file handler (10MB, 5 backups) → `logs/agent.log`

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FastAPI Application                          │
│                         (main.py lifespan)                          │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     APScheduler AsyncIOScheduler                     │
│                                                                      │
│  ┌──────────────────────┐  ┌─────────────────────────────────────┐  │
│  │ analysis_cycle       │  │ position_monitor                    │  │
│  │ Every 60 min         │  │ Every 5 min                         │  │
│  │ Full pipeline        │  │ Open trade checks                   │  │
│  └──────────┬───────────┘  └──────────┬──────────────────────────┘  │
│             │                         │                              │
│  ┌──────────▼───────────┐  ┌──────────▼──────────────────────────┐  │
│  │ quota_reset          │  │ review_sweep                        │  │
│  │ Daily 00:01          │  │ Every 30 min                        │  │
│  │ LLM quota management │  │ Unreviewed trade review             │  │
│  └──────────────────────┘  └─────────────────────────────────────┘  │
│                                                                      │
│  ┌──────────────────────┐                                            │
│  │ weekly_summary       │                                            │
│  │ Friday 15:35         │                                            │
│  │ Performance report   │                                            │
│  └──────────────────────┘                                            │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2. Job Registration (`main.py` → `_build_scheduler()`)

All scheduler jobs are registered in the `_build_scheduler()` function, called during the FastAPI lifespan startup. Each job is wrapped in an `async` closure.

| Job ID | Trigger | Frequency | Misfire Grace Time | Purpose |
|--------|---------|-----------|-------------------|---------|
| `analysis_cycle` | `IntervalTrigger(minutes=ANALYSIS_CYCLE_MINUTES)` | Configurable (default 60 min) | 120 sec | Full analysis of all watchlist tickers |
| `position_monitor` | `IntervalTrigger(minutes=5)` | Every 5 minutes | 60 sec | Check open positions against stop/target |
| `quota_reset` | `CronTrigger(hour=0, minute=1)` | Daily at 00:01 | — | Reset LLM API quota counters |
| `review_sweep` | `IntervalTrigger(minutes=30)` | Every 30 minutes | — | Review closed/unreviewed trades |
| `weekly_summary` | `CronTrigger(day_of_week="sun", hour=15, minute=35)` | Friday 03:35 | — | Generate weekly performance summary |

```python
# main.py — _build_scheduler() snippet
scheduler.add_job(
    _position_monitor_job,
    trigger=IntervalTrigger(minutes=5),
    id="position_monitor",
    name="Position monitor",
    misfire_grace_time=60
)
```

---

## 3. Position Monitor — Complete Step-by-Step Flow

### 3.1. Trigger & Entry Guard

```
┌──────────────────────────────────────────────┐
│ APScheduler fires position_monitor job       │
│ Every 5 minutes during market hours          │
└──────────────────┬───────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────┐
│ run_position_monitor() called                │
│ File: scheduler/jobs.py                      │
├──────────────────────────────────────────────┤
│ Parameters:                                  │
│   - execution_agent: ExecutionAgent          │
│   - session_factory: AsyncSessionLocal       │
│   - ws_manager: WebSocketManager (optional)  │
└──────────────────┬───────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────┐
│ GUARD 1: Is market open now?                 │
│ execution_agent._calendar.is_market_open_now()│
├──────────────────────────────────────────────┤
│ Checks: NSE India Calendar                   │
│   - Time: 09:15–15:30 IST                    │
│   - Day:  Monday–Friday                      │
│   - Holiday: pandas_market_calendars NSE     │
│   - Fallback: weekday + time range           │
│                                              │
│ If NOT open → return (skip silently)         │
└──────────────────┬───────────────────────────┘
                   │ (Market is open)
                   ▼
┌──────────────────────────────────────────────┐
│ GUARD 2: Is HALT_FLAG set?                   │
│ check_halt_flag(session_factory)             │
├──────────────────────────────────────────────┤
│ Checks SystemFlag table in SQLite:           │
│   SELECT * FROM system_flags                 │
│   WHERE key = "HALT_FLAG" AND value = "true" │
│                                              │
│ HALT_FLAG is set automatically when:         │
│   portfolio.day_pnl_pct <= -6%               │
│                                              │
│ If HALT_FLAG → return (skip silently)        │
│ Only cleared manually via dashboard          │
└──────────────────┬───────────────────────────┘
                   │ (No halt)
                   ▼
```

### 3.2. Fetch Open Trades

```
┌──────────────────────────────────────────────┐
│ execution_agent.monitor_positions(session)   │
│ File: agents/execution_agent.py              │
├──────────────────────────────────────────────┤
│ Step 1: Fetch ALL open trades from SQLite    │
│                                              │
│   SELECT * FROM trades                       │
│   WHERE status = "open"                      │
│                                              │
│ Returns: List[Trade] objects                 │
└──────────────────┬───────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────┐
│ If no open trades found → return []          │
│ (No work to do, skip silently)               │
└──────────────────┬───────────────────────────┘
                   │ (Trades found)
                   ▼
```

### 3.3. Position Monitoring Loop (Per Trade)

```
                    ┌─────────────────────┐
                    │ For EACH open trade │
                    └──────────┬──────────┘
                               │
                               ▼
            ┌─────────────────────────────────────┐
            │ Step 2: Resolve instrument key      │
            │ market_data.get_instrument_key(     │
            │     trade.ticker)                   │
            ├─────────────────────────────────────┤
            │ Maps ticker → "NSE_EQ|<ISIN>"       │
            │ If None → skip (log warning)        │
            └──────────────────┬──────────────────┘
                               │
                               ▼
            ┌─────────────────────────────────────┐
            │ Step 3: Fetch live price            │
            │ broker.get_live_quote(              │
            │     instrument_key)                 │
            ├─────────────────────────────────────┤
            │ Returns: {                          │
            │   "ticker": str,                    │
            │   "bid": float,                     │
            │   "ask": float,                     │
            │   "last": float,                    │
            │   "volume": int                     │
            │ }                                   │
            │                                     │
            │ If last == 0 → skip (can't price)   │
            └──────────────────┬──────────────────┘
                               │
                               ▼
            ┌─────────────────────────────────────┐
            │ Step 4: Load trade thesis           │
            │ SELECT * FROM trade_theses          │
            │ WHERE id = trade.thesis_id          │
            ├─────────────────────────────────────┤
            │ Extracts:                           │
            │   - thesis.stop_loss (float)        │
            │   - thesis.take_profit (float)      │
            │                                     │
            │ If no thesis found → skip           │
            └──────────────────┬──────────────────┘
                               │
                               ▼
            ┌─────────────────────────────────────────────────┐
            │ Step 5: Compare current price vs stop/target    │
            ├─────────────────────────────────────────────────┤
            │                                                 │
            │  trade.direction = "long"                       │
            │  ┌───────────────────────────────────────┐      │
            │  │ if current <= thesis.stop_loss:       │      │
            │  │     reason = "stop_hit"               │      │
            │  │ elif current >= thesis.take_profit:   │      │
            │  │     reason = "target_hit"             │      │
            │  └───────────────────────────────────────┘      │
            │                                                 │
            │  trade.direction = "short"                      │
            │  ┌───────────────────────────────────────┐      │
            │  │ if current >= thesis.stop_loss:       │      │
            │  │     reason = "stop_hit"               │      │
            │  │ elif current <= thesis.take_profit:   │      │
            │  │     reason = "target_hit"             │      │
            │  └───────────────────────────────────────┘      │
            │                                                 │
            │ If no condition matched → skip trade            │
            └──────────────────┬──────────────────────────────┘
                               │
                    (Triggered!)
                               │
                               ▼
```

### 3.4. Close Position Execution

```
            ┌──────────────────────────────────────────────┐
            │ Step 6: Close the position                   │
            │ execution_agent.close_position(              │
            │     trade, session, reason)                  │
            ├──────────────────────────────────────────────┤
            │ Returns: bool (True if closed successfully)  │
            └──────────────────┬───────────────────────────┘
                               │
                               ▼
            ┌──────────────────────────────────────────────┐
            │ 6a. Guard: Market open?                      │
            │     If NOT open → return False               │
            └──────────────────┬───────────────────────────┘
                               │
                               ▼
            ┌──────────────────────────────────────────────┐
            │ 6b. Get exit price from live quote           │
            │                                             │
            │  direction = "long" → use BID price          │
            │    exit_price = bid × (1 - 0.002)            │
            │                                             │
            │  direction = "short" → use ASK price         │
            │    exit_price = ask × (1 + 0.002)            │
            │                                             │
            │  0.2% buffer to ensure limit order fills     │
            └──────────────────┬───────────────────────────┘
                               │
                               ▼
            ┌──────────────────────────────────────────────┐
            │ 6c. Cancel existing stop order               │
            │     broker.cancel_order(trade.stop_order_id) │
            │     (Non-fatal if fails)                     │
            └──────────────────┬───────────────────────────┘
                               │
                               ▼
            ┌──────────────────────────────────────────────┐
            │ 6d. Place close limit order                  │
            │     broker.place_limit_order(                │
            │         ticker=trade.ticker,                 │
            │         qty=trade.shares,                    │
            │         side=reverse_direction,              │
            │         limit_price=exit_price,              │
            │         time_in_force="day"                  │
            │     )                                        │
            │                                             │
            │  direction = "long" → side = "sell"          │
            │  direction = "short" → side = "buy"          │
            └──────────────────┬───────────────────────────┘
                               │
                               ▼
            ┌──────────────────────────────────────────────┐
            │ 6e. Calculate P&L                            │
            │                                             │
            │  Holding days = now - trade.opened_at        │
            │                                             │
            │  Gross P&L (long):                           │
            │    (exit_price - entry_price) × shares       │
            │                                             │
            │  Gross P&L (short):                          │
            │    (entry_price - exit_price) × shares       │
            │                                             │
            │  Net P&L via cost_model.net_pnl():           │
            │    - Entry transaction cost                  │
            │    - Exit transaction cost                   │
            │    - Holding period costs                    │
            │                                             │
            │  net_pnl_pct = net_pnl / (entry × shares)    │
            └──────────────────┬───────────────────────────┘
                               │
                               ▼
            ┌──────────────────────────────────────────────┐
            │ 6f. Update trade record in SQLite            │
            │                                             │
            │  Trade updates:                              │
            │   - exit_price = actual fill                 │
            │   - status = "closed"                        │
            │   - holding_days = calculated                │
            │   - closed_at = now                          │
            │   - close_reason = "stop_hit"/"target_hit"   │
            │   - transaction_cost_total = entry + exit    │
            │   - gross_pnl = calculated                   │
            │   - net_pnl = calculated                     │
            │   - net_pnl_pct = calculated                 │
            │                                             │
            │  If stop_hit: trade.status = "stopped_out"   │
            │                                             │
            │  If NOT stop_hit: trade.status = "closed"    │
            └──────────────────┬───────────────────────────┘
                               │
                               ▼
            ┌──────────────────────────────────────────────┐
            │ 6g. Paper broker updates (if paper mode)     │
            │                                             │
            │  PaperAccount:                               │
            │   - cash += proceeds                         │
            │   - total_realized_pnl += realized_pnl       │
            │   - total_trades += 1                        │
            │   - winning_trades++ if P&L > 0              │
            │   - losing_trades++ if P&L < 0               │
            │                                             │
            │  PaperPosition:                              │
            │   - quantity -= shares                       │
            │   - OR deleted if fully closed               │
            │                                             │
            │  PaperOrder:                                 │
            │   - New order record created                 │
            └──────────────────┬───────────────────────────┘
                               │
                               ▼
```

### 3.5. WebSocket Broadcast & Logging

```
            ┌──────────────────────────────────────────────┐
            │ Step 7: WebSocket broadcast (if connected)   │
            │                                             │
            │  ws_manager.broadcast({                      │
            │    "type": "trade_closed",                   │
            │    "trade_id": trade.id                      │
            │  })                                          │
            │                                             │
            │  Frontend updates in real-time               │
            └──────────────────┬───────────────────────────┘
                               │
                               ▼
            ┌──────────────────────────────────────────────┐
            │ Step 8: Logging                              │
            │                                             │
            │  logger.info(                               │
            │    "Position trigger: ticker=%s              │
            │     reason=%s current=%.4f",                 │
            │    trade.ticker, close_reason, current       │
            │  )                                           │
            │                                             │
            │  logger.info(                               │
            │    "Trade closed: trade_id=%s ticker=%s     │
            │     gross_pnl=%.2f net_pnl=%.2f",           │
            │    trade.id, trade.ticker,                   │
            │    gross_pnl, net_pnl                       │
            │  )                                           │
            │                                             │
            │  Log file: logs/agent.log                    │
            │  Rotating: 10MB per file, 5 backups          │
            └──────────────────────────────────────────────┘
```

---

## 4. Paper Broker Order Simulation (`brokers/paper_broker.py`)

When `BROKER=paper` in `.env`, the PaperBroker simulates order execution:

### 4.1. Limit Order Fill

```
place_limit_order(ticker, qty, side, limit_price)
  │
  ├─ Step 1: Check cash (buy) or position (sell) availability
  │    └─ Insufficient → return OrderResult(status="rejected")
  │
  ├─ Step 2: Simulate slippage (0.05%)
  │    └─ Buy:  fill_price = limit_price × 1.0005
  │    └─ Sell: fill_price = limit_price × 0.9995
  │
  ├─ Step 3: Update SQLite
  │    └─ PaperAccount.cash -= (fill_price × qty) for buys
  │    └─ PaperAccount.cash += (fill_price × qty) for sells
  │    └─ PaperPosition: create/update/average-in
  │    └─ PaperOrder: log with status="filled"
  │
  └─ Step 4: Upstox sandbox smoke test (non-blocking)
       └─ Validates API request format
       └─ Failure does NOT affect paper trade execution
```

### 4.2. Stop Order Recording

```
place_stop_order(ticker, qty, side, stop_price)
  │
  ├─ Step 1: Record in PaperOrder with status="pending"
  │    └─ Stored in SQLite, NOT executed immediately
  │
  └─ Step 2: Upstox sandbox smoke test (non-blocking)
       └─ Validates SL-M order format
```

### 4.3. Position Monitor → Stop Fill

The position monitor is responsible for **filling stop orders**. When a stop level is breached:

```
Position Monitor (5-min cycle)
  │
  ├─ Detects price crossed stop level
  │
  └─ Calls close_position() which:
       └─ Places a LIMIT order (not market) at current bid/ask
       └─ Fill price = bid × 0.998 (long) or ask × 1.002 (short)
       └─ P&L calculated based on fill price
```

---

## 5. Analysis Cycle — Full Pipeline (`run_analysis_cycle`)

The analysis cycle runs every 60 minutes and processes ALL watchlist tickers:

### 5.1. Pre-Cycle Guards

```
1. calendar.is_market_open_now()         → Skip if closed
2. calendar.is_trading_day(today)        → Skip if holiday
3. check_halt_flag(session_factory)      → Skip if halted
```

### 5.2. Market Regime Classification

```
Fetch NIFTY 60-day OHLCV data via market_data.get_market_index_data(60)
  │
  ├─ Calculate EMA20, EMA50, slopes, returns, ATR
  │
  ├─ Trend classification:
  │    ├─ EMA20 slope > 0.15 AND ret_5d > 0 AND price > EMA50 → "bull_trend"
  │    ├─ EMA20 slope < -0.15 AND ret_5d < 0 AND price < EMA50 → "bear_trend"
  │    └─ Otherwise → "sideways"
  │
  ├─ Volatility classification:
  │    ├─ ATR% > 1.5% → "high"
  │    ├─ ATR% < 0.6% → "low"
  │    └─ Otherwise → "normal"
  │
  └─ Bias injection (fed to all agents):
       ├─ bull_trend → "long_preferred"
       ├─ bear_trend → "short_preferred"
       └─ sideways → "neutral"
```

### 5.3. Ticker Processing Loop

```
For EACH ticker in active watchlist:
  │
  ├─ CHECK: _thesis_exists_today(ticker, session_factory)
  │    ├─ Returns "skip" → pending/approved thesis exists → skip
  │    ├─ Returns "skip_rr" → rejected for systematic reason → skip
  │    └─ Returns False → proceed with analysis
  │
  ├─ CHECK: Earnings proximity
  │    ├─ Within [-5, +5] trading days of earnings → HARD BLOCK, skip
  │    ├─ Within [-7, +7] → FLAG for orchestrator
  │    └─ Outside window → no restriction
  │
  ├─ Step 1: Data Ingestion
  │    data_ingestion_agent.run(tickers=[ticker])
  │    │
  │    ├─ Price data (OHLCV, volume)
  │    ├─ Fundamental data (PE ratio, sector, market cap)
  │    ├─ News (via NewsAPI or NSE)
  │    └─ Earnings proximity flag
  │
  ├─ Step 2: Technical Analysis (LLM)
  │    technical_agent.run(ticker, ingestion)
  │    └─ Returns SignalOutput(direction_bias, confidence, key_factors, ...)
  │
  ├─ Step 3: Fundamental Analysis (LLM)
  │    fundamental_agent.run(ticker, ingestion)
  │    └─ Returns SignalOutput(direction_bias, confidence, key_factors, ...)
  │
  ├─ Step 4: Macro Analysis (LLM)
  │    macro_agent.run(ticker, ingestion)
  │    └─ Returns SignalOutput(direction_bias, confidence, key_factors, ...)
  │
  ├─ Step 5: Orchestrator
  │    orchestrator_agent.run(ticker, signals, portfolio, market_regime)
  │    │
  │    ├─ Combines 3 signals + market regime + retrieved memories
  │    ├─ Generates trade thesis (direction, conviction, entry, stop, target)
  │    └─ If no trade → log to NoTradeLog table
  │
  ├─ Step 6: Conviction Sanity Check
  │    │
  │    ├─ If < 3 active signals AND conviction="high" → downgrade to "medium"
  │    ├─ If < 2 aligned signals AND conviction in ("high","medium") → downgrade to "low"
  │    └─ Prevents LLM from mislabeling low-confidence setups
  │
  ├─ Step 7: Risk Evaluation
  │    risk_agent.run(thesis, portfolio, positions, ...)
  │    │
  │    ├─ validate_thesis() checks 7 hard rules:
  │    │    1. CONVICTION_TOO_LOW (< "medium")
  │    │    2. MAX_POSITIONS_REACHED (>= 10)
  │    │    3. SECTOR_CONCENTRATION (> 30%)
  │    │    4. POSITION_CAPPED (> 20% of portfolio)
  │    │    5. INSUFFICIENT_CASH (after 10% buffer)
  │    │    6. RR_TOO_LOW (< 1.5 net R:R)
  │    │    7. BELOW_MIN_VIABLE (profit < costs)
  │    │
  │    └─ Returns RiskEvaluation(approved, position_size, violations, ...)
  │
  └─ Step 8: Execution / Approval
       │
       ├─ If NOT approved:
       │    └─ Save thesis with status="rejected" + rejected_reason
       │
       ├─ If APPROVED + HIGH CONVICTION + ALL 3 signals > 0.55:
       │    ├─ AUTO-APPROVAL via execution_agent.execute_thesis()
       │    ├─ Places entry limit order + stop order
       │    ├─ Saves Trade record to SQLite
       │    └─ WebSocket broadcast "auto_approved_trade"
       │
       └─ If APPROVED (but not auto-approved):
            └─ Save thesis with status="pending" for manual review
                 └─ WebSocket broadcast "new_thesis"
```

---

## 6. Safety Mechanisms

### 6.1. HALT_FLAG System

```
Trigger condition: portfolio.day_pnl_pct <= -MAX_DAILY_LOSS_PCT (-6%)

What happens:
  1. SystemFlag key="HALT_FLAG" value="true" is saved to SQLite
  2. reason field stores the P&L value that triggered it
  3. WebSocket broadcasts error to all connected clients
  4. ALL subsequent scheduler jobs check halt flag before executing
  5. Only cleared manually via admin dashboard

Checked by:
  - run_analysis_cycle() at the start
  - run_position_monitor() at the start
```

### 6.2. Earnings Blackout

```
Hard block: [-5, +5] trading days around earnings
  - Ticker is SKIPPED entirely — no analysis, no trades

Caution zone: [-7, +7] trading days around earnings
  - Flag is sent to orchestrator for awareness
  - Orchestrator may adjust conviction or thesis

Data source: config/india_earnings.json (pre-warmed at startup)
```

### 6.3. Thesis Duplication Prevention

```
_thesis_exists_today(ticker, session_factory)

Returns:
  - "skip" → pending/approved thesis exists → skip silently
  - "skip_rr" → rejected for systematic reason → skip (won't change)
  - "allow" → rejected for signal reason → re-evaluate
  - False → no thesis today → proceed

Systematic rejections (won't re-evaluate):
  RR_TOO_LOW, ZERO_ENTRY_PRICE, INSUFFICIENT_CASH
  MAX_POSITIONS_REACHED, SECTOR_CONCENTRATION
```

### 6.4. Stop/Target Adjusted Fill Drift

```
When entry order fills at different price than thesis target:
  1. Calculate original stop/target distance (ATR × multiplier)
  2. Measure price drift from thesis entry to actual fill
  3. If drift > 0.01%:
     - Recalculate stop/target from actual fill price
     - Preserve original ATR-based distance
  4. Update thesis.stop_loss and thesis.take_profit in DB

This prevents misaligned stops when stock moves between
thesis creation (60 min ago) and execution (manual approval now).
```

---

## 7. Database Schema (Relevant Tables)

### trades
| Column | Type | Description |
|--------|------|-------------|
| id | TEXT (PK) | UUID |
| thesis_id | TEXT (FK) | References trade_theses.id |
| ticker | TEXT | Stock symbol |
| direction | TEXT | "long" or "short" |
| entry_price | REAL | Entry fill price |
| exit_price | REAL | Exit fill price (nullable) |
| shares | INTEGER | Position size |
| status | TEXT | "open", "closed", "stopped_out" |
| stop_order_id | TEXT | Broker stop order ID |
| close_reason | TEXT | "target_hit", "stop_hit", "manual_close", "expired" |
| gross_pnl | REAL | Gross profit/loss |
| net_pnl | REAL | Net profit/loss (after costs) |
| net_pnl_pct | REAL | Net return percentage |
| opened_at | DATETIME | Trade open timestamp |
| closed_at | DATETIME | Trade close timestamp |
| holding_days | INTEGER | Days position was held |
| review_completed | INTEGER | 0=not reviewed, 1=reviewed |

### trade_theses
| Column | Type | Description |
|--------|------|-------------|
| id | TEXT (PK) | UUID |
| ticker | TEXT | Stock symbol |
| direction | TEXT | "long" or "short" |
| conviction | TEXT | "high", "medium", "low" |
| status | TEXT | "pending", "approved", "rejected", "expired" |
| entry_price_target | REAL | Target entry price |
| stop_loss | REAL | Stop loss price |
| take_profit | REAL | Take profit price |
| risk_reward_ratio | REAL | Net R:R ratio |
| rejected_reason | TEXT | Reason if rejected |

### paper_account (Paper trading mode)
| Column | Type | Description |
|--------|------|-------------|
| id | TEXT (PK) | UUID |
| cash | REAL | Available cash |
| initial_capital | REAL | Starting capital |
| total_realized_pnl | REAL | Cumulative realized P&L |
| total_trades | INTEGER | Total trades executed |
| winning_trades | INTEGER | Profitable trades |
| losing_trades | INTEGER | Unprofitable trades |

### paper_positions (Paper trading mode)
| Column | Type | Description |
|--------|------|-------------|
| id | TEXT (PK) | UUID |
| ticker | TEXT | Stock symbol (unique) |
| direction | TEXT | "long" or "short" |
| quantity | INTEGER | Shares held |
| avg_entry_price | REAL | Average entry price |
| unrealized_pnl | REAL | Current unrealized P&L |

### no_trade_log
| Column | Type | Description |
|--------|------|-------------|
| id | TEXT (PK) | UUID |
| ticker | TEXT | Stock symbol |
| cycle_date | DATE | Date of analysis cycle |
| tech_bias/conf | TEXT/REAL | Technical signal |
| fund_bias/conf | TEXT/REAL | Fundamental signal |
| macro_bias/conf | TEXT/REAL | Macro signal |
| no_trade_reason | TEXT | Why no trade was taken |
| would_trade_if | TEXT | Condition for future trade |

### system_flags
| Column | Type | Description |
|--------|------|-------------|
| key | TEXT (PK) | Flag name (e.g., "HALT_FLAG") |
| value | TEXT | "true" or "false" |
| reason | TEXT | Explanation of why set |

---

## 8. Logging Configuration

```
Log file:    logs/agent.log
Format:      %(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s
Rotating:    10MB per file, 5 backups
Console:     stdout with same format

Suppressed loggers:
  - httpx        → WARNING
  - httpcore     → WARNING
  - yfinance     → WARNING
  - urllib3      → WARNING
  - chromadb     → WARNING
  - apscheduler  → INFO (explicitly kept at INFO for visibility)

Key log messages in position monitoring:
  INFO  | scheduler.jobs | Position monitor error: ...
  INFO  | execution_agent | Position trigger: ticker=X reason=stop_hit current=...
  INFO  | execution_agent | Trade closed: trade_id=X ticker=X gross_pnl=... net_pnl=...
  INFO  | execution_agent | Close order placed: ticker=X side=Y qty=Z price=...
  INFO  | paper_broker | Paper positions fetched: count=N
```

---

## 9. Configuration Parameters (from `config.py`)

| Parameter | Default | Used By |
|-----------|---------|---------|
| `ANALYSIS_CYCLE_MINUTES` | 60 | Analysis cycle interval |
| `MAX_DAILY_LOSS_PCT` | 0.06 (6%) | HALT_FLAG trigger |
| `MAX_PORTFOLIO_RISK_PCT` | 0.02 (2%) | Position sizing cap |
| `MAX_OPEN_POSITIONS` | 10 | Risk rule validation |
| `MAX_SECTOR_CONCENTRATION` | 0.30 (30%) | Risk rule validation |
| `AUTO_APPROVE_HIGH_CONVICTION` | True | Auto-execution of high-confidence setups |
| `PAPER_INITIAL_CAPITAL` | 50000.0 | Paper trading seed capital |
| `BROKER` | "paper" | Active broker implementation |
| `MARKET` | "india" | Market-specific logic |
| `MARKET_TIMEZONE` | "Asia/Kolkata" | Timezone reference |

---

## 10. Complete Flow Diagram

```mermaid
flowchart TD
    subgraph APScheduler["🕐 APScheduler (AsyncIOScheduler)"]
        AM[Analysis Cycle<br/>Every 60 min] --> PM[Position Monitor<br/>Every 5 min]
        QR[Quota Reset<br/>Daily 00:01]
        RS[Review Sweep<br/>Every 30 min]
        WS[Weekly Summary<br/>Sunday 09:00]
    end

    subgraph PositionMonitor["📊 Position Monitor Flow"]
        direction TB
        G1{Market Open?} -->|Yes| G2{HALT_FLAG Set?}
        G1 -->|No| EX1[Skip Cycle]
        G2 -->|No| FT[Fetch Open Trades from DB]
        G2 -->|Yes| EX2[Halted - Skip All]
        
        FT --> LT{Any Trades?}
        LT -->|No| EX3[No Action Needed]
        LT -->|Yes| LOOP[For Each Open Trade]
        
        LOOP --> IK[Resolve Instrument Key]
        IK --> LQ[Fetch Live Quote]
        LQ --> TH[Load Thesis Stop/Target]
        
        TH --> CHECK{Compare Current vs Levels}
        
        CHECK -->|LONG: ≤ Stop| STOP_HIT[Stop Hit!]
        CHECK -->|LONG: ≥ Target| TARGET_HIT[Target Hit!]
        CHECK -->|SHORT: ≥ Stop| STOP_HIT
        CHECK -->|SHORT: ≤ Target| TARGET_HIT
        CHECK -->|No Trigger| NEXT[Next Trade]
        
        STOP_HIT --> CLOSE[Close Position]
        TARGET_HIT --> CLOSE
        
        subgraph ClosePosition["Close Position Execution"]
            CP1[Get Exit Price from Quote]
            CP2[Cancel Existing Stop Order]
            CP3[Place Close Limit Order]
            CP4[Calculate P&L<br/>Gross & Net]
            CP5[Update Trade Record:<br/>closed/stopped_out]
            CP6[Update Paper Broker:<br/>Cash, Positions, Stats]
        end
        
        CLOSE --> CP1 --> CP2 --> CP3 --> CP4 --> CP5 --> CP6
        
        CP6 --> BK[WebSocket Broadcast:<br/>trade_closed event]
        BK --> LOG[Log to File:<br/>logs/agent.log]
        LOG --> NEXT
        NEXT --> LOOP
    end

    subgraph AnalysisCycle["🔬 Analysis Cycle Flow"]
        direction TB
        AG1{Market Open?} -->|Yes| AG2{Today Trading Day?}
        AG1 -->|No| AX1[Skip]
        AG2 -->|Yes| AG3{HALT_FLAG?}
        AG2 -->|No| AX1
        AG3 -->|No| MR[Market Regime Classification<br/>NIFTY EMA/ATR Analysis]
        AG3 -->|Yes| AX2[Halted]
        
        MR --> WL[Fetch Watchlist Tickers]
        WL --> PT[Get Portfolio State]
        
        PT --> TLOOP[For Each Ticker]
        
        TLOOP --> CK1{Thesis Exists Today?}
        CK1 -->|Yes, Pending/Approved| SKIP1[Skip Ticker]
        CK1 -->|Yes, Systematic Rejection| SKIP1
        CK1 -->|No| CK2{Earnings Proximity?}
        
        CK2 -->|[-5, +5] Days| SKIP2[Hard Block - Skip]
        CK2 -->|[-7, +7] Days| FLAG[Flag for Orchestrator]
        CK2 -->|Outside Window| GO[Proceed]
        FLAG --> GO
        
        GO --> DI[Data Ingestion<br/>Price, Fundamentals, News]
        DI --> TA[Technical Analysis<br/>LLM Agent]
        TA --> FA[Fundamental Analysis<br/>LLM Agent]
        FA --> MA[Macro Analysis<br/>LLM Agent]
        
        MA --> ORCH[Orchestrator<br/>Combine Signals + Memories]
        ORCH --> CS[Conviction Sanity Check]
        
        CS --> RISK[Risk Evaluation<br/>7 Validation Rules]
        
        RISK --> AP{Approved?}
        AP -->|No| REJ[Save Rejected Thesis<br/>Log to NoTradeLog]
        
        AP -->|Yes| AC{High Conviction +<br/>All Signals > 0.55?}
        AC -->|Yes| AUTO[AUTO-APPROVAL<br/>Execute Trade]
        AC -->|No| PENDING[Save Pending Thesis<br/>Await Manual Review]
        
        AUTO --> WB1[WebSocket: auto_approved_trade]
        PENDING --> WB2[WebSocket: new_thesis]
    end

    subgraph Safety["🛡️ Safety Mechanisms"]
        HF[HALT_FLAG<br/>-6% Daily Loss → Auto-Halt]
        EB[Earnings Blackout<br/>[-5, +5] Trading Days]
        DP[Thesis Dup Prevention<br/>Skip Re-analysis]
        SF[Stop/Target Drift<br/>Adjust for Fill Price]
    end

    subgraph Storage["💾 Storage Layer"]
        SQL[SQLite DB<br/>storage/trading_agent.db]
        LOGF[Logs<br/>logs/agent.log]
    end

    PositionMonitor --> Safety
    AnalysisCycle --> Safety
    PositionMonitor --> Storage
    AnalysisCycle --> Storage

    style APScheduler fill:#2196F3,color:#fff
    style Safety fill:#FF9800,color:#fff
    style Storage fill:#4CAF50,color:#fff
    style PositionMonitor fill:#9C27B0,color:#fff
    style AnalysisCycle fill:#E91E63,color:#fff
```

---

## 11. Sequence Diagram — Single Position Monitor Cycle

```mermaid
sequenceDiagram
    participant APS as APScheduler
    participant PM as run_position_monitor()
    participant CAL as Calendar
    participant DB as SQLite DB
    participant EA as ExecutionAgent
    participant BR as Broker
    participant WS as WebSocket

    APS->>PM: Fire (every 5 min)
    
    PM->>CAL: is_market_open_now()?
    CAL-->>PM: True (09:15-15:30 IST)
    
    PM->>DB: check_halt_flag()
    DB-->>PM: False (no halt)
    
    PM->>EA: monitor_positions(session)
    
    EA->>DB: SELECT * FROM trades WHERE status='open'
    DB-->>EA: [Trade1, Trade2, ...]
    
    loop For Each Open Trade
        EA->>BR: get_live_quote(instrument_key)
        BR-->>EA: {last: ₹1,250.50, bid: ₹1,250.00, ask: ₹1,251.00}
        
        EA->>DB: SELECT thesis_id = trade.thesis_id
        DB-->>EA: {stop_loss: ₹1,200, take_profit: ₹1,350}
        
        alt LONG: current(₹1,199) ≤ stop_loss(₹1,200)
            EA->>EA: Reason = "stop_hit"
        else LONG: current(₹1,351) ≥ take_profit(₹1,350)
            EA->>EA: Reason = "target_hit"
        else No Trigger
            EA->>EA: Continue to next trade
        end
        
        opt Triggered
            EA->>BR: cancel_order(stop_order_id)
            BR-->>EA: True (cancelled)
            
            EA->>BR: place_limit_order(close_order)
            BR-->>EA: OrderResult(filled, price=₹1,199)
            
            EA->>EA: Calculate P&L
            
            EA->>DB: UPDATE trade SET status, pnl, exit_price, etc.
            DB-->>EA: Committed
            
            EA->>PM: trade.id added to triggered list
        end
    end
    
    alt Triggered Trades Exist
        PM->>WS: broadcast({type: "trade_closed", trade_id})
    end
    
    PM->>PM: Log summary to logs/agent.log
```

---

## 12. Key File Index

| File | Purpose |
|------|---------|
| `main.py` | FastAPI app, APScheduler setup, component wiring |
| `scheduler/jobs.py` | All job functions: `run_analysis_cycle`, `run_position_monitor`, `run_quota_reset`, `run_review_pending`, `run_weekly_summary` |
| `scheduler/__init__.py` | Package init |
| `agents/execution_agent.py` | `ExecutionAgent` — order placement, position monitoring, close logic |
| `agents/analysis_agent.py` | Technical/Fundamental/Macro analysis LLM agents |
| `agents/orchestrator_agent.py` | Combines signals, generates thesis, no-trade decisions |
| `agents/risk_agent.py` | Risk evaluation wrapper around `risk/rules.py` |
| `brokers/base.py` | `BrokerInterface` abstract class, dataclasses |
| `brokers/paper_broker.py` | `PaperBroker` — full paper trading simulation |
| `models/trade.py` | `Trade` ORM model |
| `models/thesis.py` | `TradeThesis` ORM model |
| `models/no_trade_log.py` | `NoTradeLog` ORM model |
| `models/paper_trading.py` | `PaperAccount`, `PaperPosition`, `PaperOrder` |
| `models/signal.py` | `SignalOutput` dataclass, `WatchlistItem`, `SystemFlag` |
| `models/database.py` | SQLAlchemy engine, `AsyncSessionLocal`, `init_db()` |
| `risk/rules.py` | `validate_thesis()` — 7 risk rules, Kelly sizing |
| `market_calendar/india_calendar.py` | `INCalendar` — NSE market hours, holidays |
| `config.py` | `Settings` — all env vars and configuration |
| `logging_setup.py` | Logging configuration (rotating file + console) |
| `api/websocket.py` | `WebSocketManager` — real-time event broadcasting |

---

## 13. Environment Configuration (`.env`)

```ini
# Broker
BROKER=paper
PAPER_INITIAL_CAPITAL=50000.0

# Market
MARKET=india
MARKET_TIMEZONE=Asia/Kolkata
DATA_SOURCE=upstox

# Scheduling
ANALYSIS_CYCLE_MINUTES=60

# Risk
MAX_PORTFOLIO_RISK_PCT=0.02
MAX_OPEN_POSITIONS=10
MAX_SECTOR_CONCENTRATION=0.30
MAX_DAILY_LOSS_PCT=0.06

# Auto-approval
AUTO_APPROVE_HIGH_CONVICTION=True

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/agent.log
```

---

## 14. Startup Sequence

```
1. main.py → FastAPI lifespan starts
2. init_db() → Create all SQLite tables
3. _build_all_components() → Instantiate all agents, brokers, LLM clients
4. seed_and_screen() → Populate initial watchlist
5. refresh_earnings_cache() → Pre-warm earnings data for all tickers
6. _build_scheduler() → Register all 5 APScheduler jobs
7. scheduler.start() → Begin periodic execution
8. FastAPI server ready on http://localhost:8000
```

---

*Documentation generated from source code analysis. All behavior documented here reflects the actual implementation in `scheduler/jobs.py`, `agents/execution_agent.py`, `brokers/paper_broker.py`, `risk/rules.py`, and `main.py`.*

