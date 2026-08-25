"""
api/routes/system.py — System health and status endpoints.
"""
import logging
from datetime import datetime, UTC

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from utils.time_utils import now_ist
from models.database import get_db
from memory.vector_store import VectorStore
from config import settings

router = APIRouter(prefix="/api/system", tags=["system"])
logger = logging.getLogger(__name__)

_vector_store: VectorStore = None
_ollama_client = None
_start_time = now_ist()


def set_dependencies(vector_store, ollama_client):
    global _vector_store, _ollama_client
    _vector_store = vector_store
    _ollama_client = ollama_client


@router.get("/health")
async def health_check():
    """Basic health check — always returns 200 if server is running."""
    return {
        "status": "ok",
        "market": settings.MARKET,
        "broker": settings.BROKER,
        "uptime_seconds": (now_ist() - _start_time).total_seconds(),
        "timestamp": now_ist().isoformat()
    }


@router.get("/status")
async def get_system_status():
    """Return detailed system status including Ollama and vector store."""
    ollama_ok = False
    if _ollama_client:
        try:
            ollama_ok = await _ollama_client.health_check()
        except Exception:
            pass

    vector_stats = {}
    if _vector_store:
        try:
            vector_stats = _vector_store.get_collection_stats()
        except Exception:
            pass

    return {
        "market": settings.MARKET,
        "broker": settings.BROKER,
        "data_source": settings.DATA_SOURCE,
        "ollama": {
            "reachable": ollama_ok,
            "fallback_model": settings.OLLAMA_FALLBACK_MODEL
        },
        "vector_store": vector_stats,
        "config": {
            "max_positions": settings.MAX_OPEN_POSITIONS,
            "risk_per_trade_pct": settings.MAX_PORTFOLIO_RISK_PCT,
            "max_daily_loss_pct": settings.MAX_DAILY_LOSS_PCT,
            "analysis_cycle_minutes": settings.ANALYSIS_CYCLE_MINUTES
        },
        "uptime_seconds": (now_ist() - _start_time).total_seconds(),
        "timestamp": now_ist().isoformat()
    }
