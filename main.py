"""
main.py — FastAPI application entry point.
Wires all dependencies, configures scheduler, mounts frontend.
Every component is instantiated once and injected where needed.
"""
import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from logging_setup import setup_logging
from config import settings
from models.database import init_db, AsyncSessionLocal
from scripts.seed_watchlist import seed_and_screen
from market_data.nse_earnings_calendar import refresh_earnings_cache
from dependencies import get_broker, get_market_data, get_calendar, get_cost_model

# Setup logging first
setup_logging()
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Global singletons — instantiated once at startup
# ─────────────────────────────────────────────────────────────────────────────
ollama_lock = asyncio.Lock()

# Prevents concurrent analysis cycles from the scheduler AND manual API triggers.
# AsyncIO locks are single-threaded — only one coroutine holds this at a time.
# If a cycle is running and a second fire arrives (scheduled or manual),
# it skips rather than queuing — two concurrent cycles sharing Gemini quota
# and DB writes is worse than a missed cycle.
analysis_cycle_lock = asyncio.Lock()

# These are assigned in the lifespan context
broker = None
market_data = None
calendar_impl = None
cost_model = None
data_ingestion_agent = None
technical_agent = None
fundamental_agent = None
macro_agent = None
orchestrator_agent = None
risk_agent = None
execution_agent = None
review_agent = None
llm_router = None
quota_manager = None
ollama_client = None
vector_store = None
scheduler = None


def _build_all_components():
    """Instantiate all system components in correct dependency order."""
    global broker, market_data, calendar_impl, cost_model
    global data_ingestion_agent, technical_agent, fundamental_agent
    global macro_agent, orchestrator_agent, risk_agent, execution_agent, review_agent
    global llm_router, quota_manager, ollama_client, vector_store

    logger.info("Initializing components for market=%s broker=%s", settings.MARKET, settings.BROKER)

    # Layer 1: Infrastructure
    market_data = get_market_data()
    broker = get_broker(market_data=market_data)
    calendar_impl = get_calendar()
    cost_model = get_cost_model()

    # Layer 2: LLM clients and router
    from llm.ollama_client import OllamaClient
    from llm.nvidia_client import NvidiaClient
    from llm.gemini_client import GeminiClient
    from llm.gemini_lite_client import GeminiLiteClient
    from llm.azure_client import AzureClient
    from llm.quota_manager import QuotaManager
    from llm.router import LLMRouter

    ollama_client = OllamaClient(
        base_url=settings.OLLAMA_BASE_URL,
        fallback_model=settings.OLLAMA_FALLBACK_MODEL,
        lock=ollama_lock,
        model_technical=settings.OLLAMA_MODEL_TECHNICAL,
        model_fundamental=settings.OLLAMA_MODEL_FUNDAMENTAL,
        model_macro=settings.OLLAMA_MODEL_MACRO,
        model_review=settings.OLLAMA_MODEL_REVIEW
    )
    nvidia_client = NvidiaClient(
        api_key=settings.NVIDIA_API_KEY,
        base_url=settings.NVIDIA_BASE_URL
    )
    gemini_client = GeminiClient(api_key=settings.GEMINI_API_KEY)
    # Gemini 3.5 Flash Lite — uses same GEMINI_API_KEY as Gemini, different model string.
    # Primary tier for all analysis agents (500 RPD vs Gemini 3.8 Flash's 20 RPD).
    # Parallel calls safe — no local GPU contention. 250K TPM headroom.
    gemini_lite_client = GeminiLiteClient(api_key=settings.GEMINI_API_KEY)
    azure_client = AzureClient(
        api_key=settings.AZURE_OPENAI_KEY,
        endpoint=settings.AZURE_OPENAI_ENDPOINT,
        deployment=settings.AZURE_OPENAI_DEPLOYMENT
    )
    quota_manager = QuotaManager(db_session_factory=AsyncSessionLocal)
    llm_router = LLMRouter(
        ollama_client=ollama_client,
        nvidia_client=nvidia_client,
        gemini_client=gemini_client,
        gemini_lite_client=gemini_lite_client,
        azure_client=azure_client,
        quota_manager=quota_manager
    )

    # Layer 3: Vector store
    from memory.vector_store import VectorStore
    vector_store = VectorStore()

    # Layer 4: Agents
    from agents.data_ingestion_agent import DataIngestionAgent
    from agents.analysis_agent import AnalysisAgent
    from agents.orchestrator_agent import OrchestratorAgent
    from agents.risk_agent import RiskAgent
    from agents.execution_agent import ExecutionAgent
    from agents.review_agent import ReviewAgent

    data_ingestion_agent = DataIngestionAgent(market_data=market_data)
    technical_agent = AnalysisAgent("technical", llm_router=llm_router)
    fundamental_agent = AnalysisAgent("fundamental", llm_router=llm_router)
    macro_agent = AnalysisAgent("macro", llm_router=llm_router, calendar=calendar_impl)
    orchestrator_agent = OrchestratorAgent(llm_router=llm_router, vector_store=vector_store)
    risk_agent = RiskAgent(cost_model=cost_model)
    execution_agent = ExecutionAgent(
        broker=broker,
        calendar=calendar_impl,
        cost_model=cost_model,
        market_data=market_data,
        llm_router=llm_router,
    )
    review_agent = ReviewAgent(
        llm_router=llm_router,
        vector_store=vector_store,
        cost_model=cost_model
    )

    logger.info("All components initialized successfully")


def _build_scheduler():
    """Configure APScheduler with all jobs."""
    global scheduler
    from api.websocket import ws_manager
    from scheduler.jobs import (
        run_analysis_cycle, run_position_monitor,
        run_quota_reset, run_review_pending, run_weekly_summary
    )

    scheduler = AsyncIOScheduler()

    # Analysis cycle — every N minutes during market hours
    async def _analysis_cycle_job():
        """
        Guarded analysis cycle wrapper.

        Uses analysis_cycle_lock to prevent concurrent execution from two sources:
          1. Scheduler fires a new interval while a prior cycle is still running
          2. A manual trigger (via /api/watchlist/trigger or dashboard button)
             fires while the scheduler cycle is mid-run

        Both paths call this same function, so the lock covers both.
        If the lock is held, the new fire SKIPS immediately (does not queue).
        Queuing would be worse: a backlog of cycles would exhaust Gemini quota
        and hammer the DB the moment the first cycle finishes.
        """
        if analysis_cycle_lock.locked():
            logger.warning(
                "Analysis cycle triggered but prior cycle still running — "
                "skipping this fire to prevent concurrent execution. "
                "If this repeats, ANALYSIS_CYCLE_MINUTES is too short "
                "for the current watchlist size."
            )
            return

        async with analysis_cycle_lock:
            await run_analysis_cycle(
                data_ingestion_agent=data_ingestion_agent,
                technical_agent=technical_agent,
                fundamental_agent=fundamental_agent,
                macro_agent=macro_agent,
                orchestrator_agent=orchestrator_agent,
                risk_agent=risk_agent,
                broker=broker,
                calendar=calendar_impl,
                session_factory=AsyncSessionLocal,
                ws_manager=ws_manager,
                execution_agent=execution_agent,
                auto_approve_high_conviction=settings.AUTO_APPROVE_HIGH_CONVICTION,
            )

    async def _position_monitor_job():
        await run_position_monitor(
            execution_agent=execution_agent,
            session_factory=AsyncSessionLocal,
            ws_manager=ws_manager
        )

    async def _quota_reset_job():
        await run_quota_reset(quota_manager)

    async def _review_job():
        await run_review_pending(
            review_agent=review_agent,
            session_factory=AsyncSessionLocal
        )

    async def _weekly_summary_job():
        await run_weekly_summary(
            session_factory=AsyncSessionLocal,
            ws_manager=ws_manager
        )

    # Analysis cycle: every ANALYSIS_CYCLE_MINUTES minutes
    # coalesce=True: if multiple fires were missed (e.g. system was down),
    #   run only ONE catch-up cycle, not all missed ones back-to-back.
    # max_instances=1: APScheduler-level guard — scheduler will not queue
    #   a second instance even if the first is still running.
    # The analysis_cycle_lock in _analysis_cycle_job is the application-level
    #   guard that also covers manual triggers from the API/dashboard.
    # misfire_grace_time=60: if the scheduler fires up to 60s late (e.g. event
    #   loop was busy), still run it. Beyond 60s stale = skip entirely.
    scheduler.add_job(
        _analysis_cycle_job,
        trigger=IntervalTrigger(minutes=settings.ANALYSIS_CYCLE_MINUTES),
        id="analysis_cycle",
        name="Full analysis cycle",
        coalesce=True,
        max_instances=1,
        misfire_grace_time=60,
    )

    # Position monitor: every 5 minutes
    scheduler.add_job(
        _position_monitor_job,
        trigger=IntervalTrigger(minutes=5),
        id="position_monitor",
        name="Position monitor",
        misfire_grace_time=60
    )

    # Quota reset: daily at 00:01
    scheduler.add_job(
        _quota_reset_job,
        trigger=CronTrigger(hour=0, minute=1),
        id="quota_reset",
        name="Daily quota reset"
    )

    # Review sweep: every 30 minutes
    scheduler.add_job(
        _review_job,
        trigger=IntervalTrigger(minutes=30),
        id="review_sweep",
        name="Review pending trades"
    )

    # Weekly summary: Sunday 09:00
    scheduler.add_job(
        _weekly_summary_job,
        trigger=CronTrigger(day_of_week="fri", hour=15, minute=35),
        id="weekly_summary",
        name="Weekly performance summary"
    )

    logger.info("Scheduler configured with %d jobs", len(scheduler.get_jobs()))
    return _analysis_cycle_job  # Return so it can be used for manual trigger


# ─────────────────────────────────────────────────────────────────────────────
# Startup broker/DB reconciliation
# ─────────────────────────────────────────────────────────────────────────────

async def _reconcile_broker_db_state() -> bool:
    """
    Compare DB open trades against PaperBroker position state on startup.
    Must be called AFTER _build_all_components() and BEFORE scheduler.start().

    Detects four divergence scenarios:
      A. Trade open + PaperPosition exists + stop pending  → healthy, log only
      B. Trade open + PaperPosition exists + stop MISSING  → re-register stop in PaperOrder
      C. Trade open + PaperPosition MISSING                → CRITICAL, manual fix required
      D. PaperPosition exists + NO open Trade              → CRITICAL, ghost position

    Returns True if state is clean or repairable, False if CRITICAL issues found
    that require manual intervention before trading should proceed.

    For live broker (UpstoxBroker): get_positions() returns real positions.
    For paper broker (PaperBroker): reads PaperPosition table directly via broker.get_positions().
    """
    from sqlalchemy import select
    from models.trade import Trade
    from models.paper_trading import PaperPosition, PaperOrder

    logger.info("=== Starting broker/DB reconciliation ===")
    critical_issues = 0
    repaired = 0

    try:
        async with AsyncSessionLocal() as session:

            # ── 1. Load all open Trade records from DB ────────────────────────
            _trade_result = await session.execute(
                select(Trade).where(Trade.status == "open")
            )
            open_trades = _trade_result.scalars().all()
            logger.info("Reconciliation: found %d open Trade records in DB", len(open_trades))

            # ── 2. Load all PaperPosition records ────────────────────────────
            _pos_result = await session.execute(
                select(PaperPosition)
            )
            paper_positions = _pos_result.scalars().all()
            logger.info(
                "Reconciliation: found %d PaperPosition records in DB",
                len(paper_positions)
            )

            # Build lookup maps
            # trade_id → Trade
            trades_by_id = {t.id: t for t in open_trades}
            # ticker → Trade (for cross-referencing positions)
            trades_by_ticker = {t.ticker: t for t in open_trades}
            # trade_id → PaperPosition
            positions_by_trade_id = {
                p.trade_id: p for p in paper_positions if p.trade_id
            }
            # ticker → PaperPosition (for orphan detection)
            positions_by_ticker = {p.ticker: p for p in paper_positions}

            # ── 3. Load all pending stop orders ──────────────────────────────
            _stop_result = await session.execute(
                select(PaperOrder).where(
                    PaperOrder.order_type == "stop",
                    PaperOrder.status == "pending"
                )
            )
            pending_stops = _stop_result.scalars().all()
            # stop_order_id → PaperOrder (note: PaperOrder.id is the UUID used
            # as stop_order_id on the Trade record)
            pending_stops_by_id = {s.id: s for s in pending_stops}
            logger.info(
                "Reconciliation: found %d pending stop orders",
                len(pending_stops)
            )

            # ── 4. Check each open Trade ──────────────────────────────────────
            for trade in open_trades:
                position = positions_by_trade_id.get(trade.id)
                stop_exists = (
                    trade.stop_order_id and
                    trade.stop_order_id in pending_stops_by_id
                )

                if position and stop_exists:
                    # Scenario A — healthy
                    logger.info(
                        "Reconciliation OK: ticker=%s trade_id=%s "
                        "PaperPosition=✓ stop_order=✓",
                        trade.ticker, trade.id
                    )

                elif position and not stop_exists:
                    # Scenario B — position exists but stop is missing
                    # Re-register a synthetic pending stop in PaperOrder
                    # so the position monitor can trigger it correctly.
                    # We use the thesis stop_loss from the Trade's thesis.
                    from models.thesis import TradeThesis
                    _thesis_result = await session.execute(
                        select(TradeThesis).where(TradeThesis.id == trade.thesis_id)
                    )
                    _thesis = _thesis_result.scalar_one_or_none()
                    _stop_price = _thesis.stop_loss if _thesis else None

                    if _stop_price and _stop_price > 0:
                        # Generate a new stop order UUID and register it
                        import uuid as _uuid
                        _new_stop_id = str(_uuid.uuid4())
                        from utils.time_utils import now_ist_naive
                        _stop_side = "sell" if trade.direction == "long" else "buy"
                        _new_stop_order = PaperOrder(
                            id=_new_stop_id,
                            ticker=trade.ticker,
                            instrument_key=position.instrument_key or trade.ticker,
                            order_type="stop",
                            side=_stop_side,
                            quantity=trade.shares,
                            limit_price=_stop_price,
                            fill_price=None,
                            status="pending",
                            cash_before=0.0,
                            cash_after=0.0,
                            placed_at=now_ist_naive(),
                            notes=(
                                f"RECONCILIATION: re-registered stop at startup. "
                                f"Original stop_order_id={trade.stop_order_id} "
                                f"was missing from PaperOrder table."
                            )
                        )
                        session.add(_new_stop_order)

                        # Update Trade to point to new stop order ID
                        _old_stop_id = trade.stop_order_id
                        trade.stop_order_id = _new_stop_id

                        await session.commit()
                        repaired += 1
                        logger.warning(
                            "Reconciliation REPAIRED: ticker=%s trade_id=%s — "
                            "stop order was missing. Re-registered at stop_price=%.2f "
                            "new_stop_order_id=%s (old=%s)",
                            trade.ticker, trade.id, _stop_price,
                            _new_stop_id, _old_stop_id
                        )
                    else:
                        # Can't determine stop price — no thesis or stop_loss is null
                        critical_issues += 1
                        logger.critical(
                            "CRITICAL RECONCILIATION: ticker=%s trade_id=%s — "
                            "stop order missing AND cannot determine stop price "
                            "(thesis_id=%s stop_loss=%s). "
                            "Position is LIVE WITH NO STOP PROTECTION. "
                            "Manual fix: either close the position via dashboard "
                            "or insert a PaperOrder with order_type='stop' status='pending' "
                            "for ticker=%s qty=%d.",
                            trade.ticker, trade.id, trade.thesis_id,
                            _stop_price, trade.ticker, trade.shares
                        )

                else:
                    # Scenario C — Trade open but no PaperPosition
                    # This means the position monitor will silently skip this trade
                    # every cycle because position is None. Stop will never trigger.
                    critical_issues += 1
                    logger.critical(
                        "CRITICAL RECONCILIATION: ticker=%s trade_id=%s — "
                        "open Trade record exists but NO matching PaperPosition found "
                        "(trade_id lookup in paper_positions returned nothing). "
                        "Position monitor will silently skip this trade on every cycle. "
                        "stop_order_id=%s stop_exists=%s. "
                        "Manual fix: check if a real position exists at the broker "
                        "and either recreate the PaperPosition or close the trade "
                        "via the dashboard.",
                        trade.ticker, trade.id,
                        trade.stop_order_id, stop_exists
                    )

            # ── 5. Check for ghost PaperPositions (Scenario D) ───────────────
            for position in paper_positions:
                # A position is a ghost if it has no matching open Trade
                _matching_trade = trades_by_ticker.get(position.ticker)
                if not _matching_trade:
                    critical_issues += 1
                    logger.critical(
                        "CRITICAL RECONCILIATION: ticker=%s — "
                        "PaperPosition exists (trade_id=%s qty=%d avg_entry=%.2f) "
                        "but NO open Trade record found. "
                        "This is an unmonitored ghost position with no stop protection. "
                        "Manual fix: "
                        "(1) Check paper_orders for the original entry order, "
                        "(2) Either recreate the Trade record with correct thesis_id, "
                        "entry_price, shares, direction, stop_order_id "
                        "OR delete this PaperPosition and restore cash manually "
                        "by updating paper_account.cash += (avg_entry_price × qty). "
                        "avg_entry_price=%.2f qty=%d direction=%s",
                        position.ticker, position.trade_id,
                        position.quantity, position.avg_entry_price,
                        position.avg_entry_price, position.quantity,
                        position.direction or "unknown"
                    )

            # ── 6. Summary ────────────────────────────────────────────────────
            if critical_issues == 0 and repaired == 0:
                logger.info(
                    "=== Reconciliation complete: CLEAN — "
                    "%d open trades, all positions and stops verified ===",
                    len(open_trades)
                )
            elif critical_issues == 0:
                logger.warning(
                    "=== Reconciliation complete: %d issue(s) REPAIRED, "
                    "0 critical. System safe to start. ===",
                    repaired
                )
            else:
                logger.critical(
                    "=== Reconciliation complete: %d CRITICAL issue(s) require "
                    "manual intervention. %d repaired. "
                    "Search logs for 'CRITICAL RECONCILIATION' for details. "
                    "System will continue starting but trading may be unsafe. ===",
                    critical_issues, repaired
                )

            return critical_issues == 0

    except Exception as e:
        logger.error(
            "Reconciliation failed with unexpected error: %s — "
            "system will continue but broker/DB state is UNVERIFIED",
            str(e)
        )
        return False


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI lifespan
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown."""
    logger.info("=== AI Trading Agent starting up ===")
    logger.info("Market: %s | Broker: %s | Data: %s", settings.MARKET, settings.BROKER, settings.DATA_SOURCE)

    from models.cycle_summary import CycleSummary  # noqa: F401
    from models.execution_log import ExecutionLog  # noqa: F401
    from models.paper_trading import PendingEntry  # noqa: F401 — registers pending_entries table 

    # Initialize database
    await init_db()

    # ── Startup data pipeline: download latest bhavcopy + append features ────
    # Runs synchronously before scheduler starts — ensures features are current
    # before the first analysis cycle fires.
    try:
        import subprocess
        _pipeline = subprocess.run(
            [sys.executable, "scripts/startup_data_pipeline.py"],
        )
        if _pipeline.returncode != 0:
            logger.warning(
                "Startup data pipeline exited with code %d — "
                "continuing with existing feature data",
                _pipeline.returncode
            )
    except Exception as _pe:
        logger.warning(
            "Startup data pipeline failed to run: %s — "
            "continuing with existing feature data",
            _pe
        )

    # Build all components
    _build_all_components()

    await seed_and_screen(market_data=market_data)

    # Pre-warm earnings cache before first cycle runs
    # Runs once at startup — cache is hot for the entire trading day
    try:
        async with AsyncSessionLocal() as _session:
            _tickers = await data_ingestion_agent.get_active_watchlist(_session)
        await refresh_earnings_cache(_tickers)
        logger.info("Earnings cache pre-warmed for %d tickers", len(_tickers))
    except Exception as _e:
        logger.warning("Earnings cache pre-warm failed: %s — JSON fallback active", _e)

    # ── Broker/DB reconciliation ─────────────────────────────────────────────
    # Must run AFTER _build_all_components() (broker exists)
    # and BEFORE scheduler.start() (no concurrent DB access from jobs yet).
    # Detects ghost positions, missing stops, and unmonitored open trades.
    _reconcile_clean = await _reconcile_broker_db_state()
    if not _reconcile_clean:
        logger.critical(
            "Reconciliation found unresolvable issues. "
            "Check logs for 'CRITICAL RECONCILIATION' entries before trading. "
            "System is starting but manual review is required."
        )

    # Build and start scheduler
    cycle_fn = _build_scheduler()
    scheduler.start()
    logger.info("Scheduler started")

    # Inject dependencies into route modules
    from api.routes import dashboard, thesis, trades, watchlist, paper_stats, stats, system as sys_routes
    from api.websocket import ws_manager

    dashboard.set_dependencies(broker, quota_manager)
    thesis.set_dependencies(execution_agent, ws_manager)
    trades.set_dependencies(execution_agent, ws_manager)
    sys_routes.set_dependencies(vector_store, ollama_client)
    watchlist.set_cycle_fn(cycle_fn)
    paper_stats.set_broker(broker)
    stats.set_dependencies(broker)


    logger.info("=== AI Trading Agent ready. Open http://localhost:8000 ===")

    yield

    # Shutdown
    logger.info("Shutting down scheduler...")
    scheduler.shutdown(wait=False)
    logger.info("=== AI Trading Agent stopped ===")


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Trading Agent",
    description="Locally-hosted AI trading agent with human-in-the-loop approval",
    version="1.0.0",
    lifespan=lifespan
)

# Include API routes
from api.routes import dashboard, thesis, trades, watchlist, paper_stats, stats, cycles, system as sys_routes
app.include_router(dashboard.router)
app.include_router(thesis.router)
app.include_router(trades.router)
app.include_router(watchlist.router)
app.include_router(sys_routes.router)
app.include_router(paper_stats.router)
app.include_router(stats.router)
app.include_router(cycles.router)

# WebSocket endpoint
from api.websocket import ws_manager

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            # Keep connection alive — receive ping/pong
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception as e:
        logger.error("WebSocket error: %s", str(e))
        ws_manager.disconnect(websocket)

# Serve frontend
_FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")

if os.path.exists(_FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=_FRONTEND_DIR), name="static")

    @app.get("/")
    async def serve_dashboard():
        return FileResponse(os.path.join(_FRONTEND_DIR, "index.html"))

    @app.get("/thesis")
    async def serve_thesis():
        return FileResponse(os.path.join(_FRONTEND_DIR, "thesis.html"))

    @app.get("/trades")
    async def serve_trades():
        return FileResponse(os.path.join(_FRONTEND_DIR, "trades.html"))

    @app.get("/watchlist")
    async def serve_watchlist():
        return FileResponse(os.path.join(_FRONTEND_DIR, "watchlist.html"))

    @app.get("/stats")
    async def stats_page():
        return FileResponse(os.path.join(_FRONTEND_DIR, "stats.html"))

    @app.get("/cycles")
    async def serve_cycles():
        return FileResponse(os.path.join(_FRONTEND_DIR, "cycles.html"))