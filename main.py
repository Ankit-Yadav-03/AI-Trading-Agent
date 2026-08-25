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
    scheduler.add_job(
        _analysis_cycle_job,
        trigger=IntervalTrigger(minutes=settings.ANALYSIS_CYCLE_MINUTES),
        id="analysis_cycle",
        name="Full analysis cycle",
        misfire_grace_time=120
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
# FastAPI lifespan
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown."""
    logger.info("=== AI Trading Agent starting up ===")
    logger.info("Market: %s | Broker: %s | Data: %s", settings.MARKET, settings.BROKER, settings.DATA_SOURCE)

    from models.cycle_summary import CycleSummary  # noqa: F401
    from models.execution_log import ExecutionLog  # noqa: F401 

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
