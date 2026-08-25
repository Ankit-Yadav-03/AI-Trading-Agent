"""
api/routes/watchlist.py — Watchlist management endpoints.
Add/remove tickers. Trigger manual analysis cycles.
"""
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from utils.time_utils import now_ist_naive
from models.database import get_db
from models.signal import WatchlistItem

router = APIRouter(prefix="/api/watchlist", tags=["watchlist"])
logger = logging.getLogger(__name__)

_manual_cycle_fn = None  # Injected at startup


def set_cycle_fn(fn):
    global _manual_cycle_fn
    _manual_cycle_fn = fn


class AddTickerRequest(BaseModel):
    ticker: str
    notes: Optional[str] = None


@router.get("/")
async def get_watchlist(db: AsyncSession = Depends(get_db)):
    """Return all active watchlist tickers."""
    result = await db.execute(
        select(WatchlistItem).where(WatchlistItem.active == 1)
        .order_by(WatchlistItem.added_at.desc())
    )
    items = result.scalars().all()
    return {
        "tickers": [
            {
                "ticker": item.ticker,
                "added_at": item.added_at.isoformat() if item.added_at else None,
                "sector": item.sector,
                "notes": item.notes
            }
            for item in items
        ]
    }


@router.post("/add")
async def add_ticker(request: AddTickerRequest, db: AsyncSession = Depends(get_db)):
    """Add a ticker to the watchlist."""
    ticker = request.ticker.strip().upper()
    if not ticker or len(ticker) > 10:
        raise HTTPException(status_code=400, detail="Invalid ticker symbol")

    existing = await db.get(WatchlistItem, ticker)
    if existing:
        if existing.active:
            raise HTTPException(status_code=400, detail=f"{ticker} is already in watchlist")
        # Re-activate if previously removed
        existing.active = 1
        existing.added_at = now_ist_naive()
        existing.notes = request.notes
        await db.commit()
        return {"success": True, "message": f"{ticker} re-activated in watchlist"}

    item = WatchlistItem(
        ticker=ticker,
        added_at=now_ist_naive(),
        active=1,
        notes=request.notes
    )
    db.add(item)
    await db.commit()
    logger.info("Ticker added to watchlist: %s", ticker)
    return {"success": True, "message": f"{ticker} added to watchlist"}


@router.delete("/{ticker}")
async def remove_ticker(ticker: str, db: AsyncSession = Depends(get_db)):
    """Remove a ticker from the watchlist (soft delete)."""
    ticker = ticker.upper()
    item = await db.get(WatchlistItem, ticker)
    if not item:
        raise HTTPException(status_code=404, detail=f"{ticker} not in watchlist")

    item.active = 0
    await db.commit()
    logger.info("Ticker removed from watchlist: %s", ticker)
    return {"success": True, "message": f"{ticker} removed from watchlist"}


@router.post("/trigger-cycle")
async def trigger_manual_cycle(background_tasks: BackgroundTasks):
    """Manually trigger a full analysis cycle. Useful for first-run verification."""
    if _manual_cycle_fn is None:
        raise HTTPException(status_code=500, detail="Cycle function not configured")

    background_tasks.add_task(_manual_cycle_fn)
    logger.info("Manual analysis cycle triggered by user")
    return {"success": True, "message": "Analysis cycle started in background"}
