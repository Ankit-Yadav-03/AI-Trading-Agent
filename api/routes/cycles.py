"""
api/routes/cycles.py — Cycle history API endpoint.

GET /api/cycles          → last N cycle summaries (default 20)
GET /api/cycles/latest   → single most recent cycle summary
"""
import logging
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Query
from sqlalchemy import select, desc

from models.database import AsyncSessionLocal
from models.cycle_summary import CycleSummary

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/cycles", tags=["cycles"])


def _format_cycle(c: CycleSummary) -> dict:
    """Serialize CycleSummary to JSON-safe dict for frontend."""
    return {
        "id": c.id,
        "started_at": c.started_at.isoformat() if c.started_at else None,
        "completed_at": c.completed_at.isoformat() if c.completed_at else None,
        "duration_seconds": c.duration_seconds,

        "market_regime": {
            "trend": c.market_regime_trend,
            "bias": c.market_regime_bias,
            "volatility": c.market_regime_volatility,
            "nifty_price": c.nifty_price,
        },

        "institutional_flow": {
            "fii_net_crore": c.fii_net_crore,
            "dii_net_crore": c.dii_net_crore,
            "mood": c.institutional_mood,
        } if c.fii_net_crore is not None else None,

        "tickers": {
            "total": c.tickers_total,
            "processed": c.tickers_processed,
            "skipped_positions": c.tickers_skipped_positions,
            "skipped_earnings": c.tickers_skipped_earnings,
            "skipped_thesis_exists": c.tickers_skipped_thesis_exists,
            "ingestion_failed": c.tickers_ingestion_failed,
        },

        "decisions": {
            "theses_generated": c.theses_generated,
            "theses_approved": c.theses_approved,
            "theses_blocked_risk": c.theses_blocked_risk,
            "theses_auto_approved": c.theses_auto_approved,
            "no_trades": c.no_trades,
        },

        "ticker_lists": {
            "skipped_positions": c.skipped_positions_tickers.split(",") if c.skipped_positions_tickers else [],
            "skipped_earnings": c.skipped_earnings_tickers.split(",") if c.skipped_earnings_tickers else [],
            "theses": c.thesis_tickers.split(",") if c.thesis_tickers else [],
            "no_trades": c.no_trade_tickers.split(",") if c.no_trade_tickers else [],
        },

        "portfolio": {
            "value": c.portfolio_value,
            "cash": c.cash_available,
            "open_positions": c.open_positions_count,
        },
    }


@router.get("")
async def get_cycles(limit: int = Query(default=20, le=100)):
    """Return last N cycle summaries, newest first."""
    try:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(CycleSummary)
                .order_by(desc(CycleSummary.started_at))
                .limit(limit)
            )
            cycles = result.scalars().all()
        return {"cycles": [_format_cycle(c) for c in cycles]}
    except Exception as e:
        logger.error("Failed to fetch cycle summaries: %s", str(e))
        return {"cycles": [], "error": str(e)}


@router.get("/latest")
async def get_latest_cycle():
    """Return the most recent cycle summary."""
    try:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(CycleSummary)
                .order_by(desc(CycleSummary.started_at))
                .limit(1)
            )
            cycle = result.scalar_one_or_none()
        if not cycle:
            return {"cycle": None}
        return {"cycle": _format_cycle(cycle)}
    except Exception as e:
        logger.error("Failed to fetch latest cycle: %s", str(e))
        return {"cycle": None, "error": str(e)}