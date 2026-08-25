"""
api/routes/paper_stats.py — Paper trading statistics endpoint.

Exposes PaperBroker.get_paper_stats() to the dashboard.
Only active when BROKER=paper. Returns 404 otherwise.
"""
import logging
from fastapi import APIRouter, HTTPException
from config import settings

router = APIRouter(prefix="/api/paper", tags=["paper"])
logger = logging.getLogger(__name__)

_broker = None


def set_broker(broker):
    global _broker
    _broker = broker


@router.get("/stats")
async def get_paper_stats():
    """
    Return paper trading account statistics.
    Only available when BROKER=paper.
    """
    if settings.BROKER != "paper":
        raise HTTPException(
            status_code=404,
            detail="Paper trading stats not available — BROKER is not set to 'paper'"
        )
    if _broker is None:
        raise HTTPException(status_code=500, detail="Broker not initialized")

    try:
        stats = await _broker.get_paper_stats()
        return stats
    except AttributeError:
        raise HTTPException(
            status_code=404,
            detail="Active broker does not support paper trading stats"
        )
    except Exception as e:
        logger.error("Error fetching paper stats: %s", str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/orders")
async def get_paper_orders(limit: int = 50):
    """Return recent paper order log from SQLite."""
    if settings.BROKER != "paper":
        raise HTTPException(status_code=404, detail="BROKER is not set to 'paper'")

    try:
        from models.database import AsyncSessionLocal
        from models.paper_trading import PaperOrder
        from sqlalchemy import select

        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(PaperOrder)
                .order_by(PaperOrder.placed_at.desc())
                .limit(limit)
            )
            orders = result.scalars().all()

        return {
            "orders": [
                {
                    "id": o.id,
                    "ticker": o.ticker,
                    "order_type": o.order_type,
                    "side": o.side,
                    "quantity": o.quantity,
                    "limit_price": o.limit_price,
                    "fill_price": o.fill_price,
                    "status": o.status,
                    "cash_before": o.cash_before,
                    "cash_after": o.cash_after,
                    "realized_pnl": o.realized_pnl,
                    "sandbox_order_id": o.sandbox_order_id,
                    "placed_at": o.placed_at.isoformat() if o.placed_at else None,
                    "filled_at": o.filled_at.isoformat() if o.filled_at else None,
                }
                for o in orders
            ]
        }
    except Exception as e:
        logger.error("Error fetching paper orders: %s", str(e))
        raise HTTPException(status_code=500, detail=str(e))