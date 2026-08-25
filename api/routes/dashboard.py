"""
api/routes/dashboard.py — Dashboard summary endpoint.
Returns portfolio state, quota status, system flags, recent activity.
"""
import logging
from datetime import datetime, UTC
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select, func, update
from sqlalchemy.ext.asyncio import AsyncSession

from utils.time_utils import now_ist_naive, now_ist
from models.database import get_db
from models.trade import Trade
from models.thesis import TradeThesis
from models.signal import SystemFlag, QuotaUsage
from config import settings

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])
logger = logging.getLogger(__name__)

# App-level references injected at startup
_broker = None
_quota_manager = None


def set_dependencies(broker, quota_manager):
    global _broker, _quota_manager
    _broker = broker
    _quota_manager = quota_manager


@router.get("/summary")
async def get_dashboard_summary(db: AsyncSession = Depends(get_db)):
    """Return complete dashboard data in one call."""
    try:
        # Portfolio state
        portfolio = None
        portfolio_data = {
            "total_value": 0.0,
            "cash": 0.0,
            "open_positions": 0,
            "day_pnl": 0.0,
            "day_pnl_pct": 0.0,
            "positions": []
        }
        if _broker:
            try:
                portfolio = await _broker.get_portfolio_state()
                portfolio_data = {
                    "total_value": round(portfolio.total_value, 2),
                    "cash": round(portfolio.cash, 2),
                    "open_positions": len(portfolio.positions),
                    "day_pnl": round(portfolio.day_pnl, 2),
                    "day_pnl_pct": round(portfolio.day_pnl_pct, 3),
                    "positions": [
                        {
                            "ticker": p.ticker,
                            "qty": p.qty,
                            "avg_entry": round(p.avg_entry_price, 4),
                            "current": round(p.current_price, 4),
                            "unrealized_pnl": round(p.unrealized_pnl, 2),
                            "unrealized_pnl_pct": round(p.unrealized_pnl_pct, 3),
                            "market_value": round(p.market_value, 2)
                        }
                        for p in portfolio.positions
                    ]
                }
            except Exception as e:
                logger.warning("Could not fetch portfolio state: %s", str(e))

        # Trade stats from SQLite
        total_trades_result = await db.execute(select(func.count(Trade.id)))
        total_trades = total_trades_result.scalar() or 0

        open_trades_result = await db.execute(
            select(func.count(Trade.id)).where(Trade.status == "open")
        )
        open_trades = open_trades_result.scalar() or 0

        pending_theses_result = await db.execute(
            select(func.count(TradeThesis.id)).where(TradeThesis.status == "pending")
        )
        pending_theses = pending_theses_result.scalar() or 0

        # Net P&L summary
        pnl_result = await db.execute(
            select(
                func.sum(Trade.net_pnl).label("total_net_pnl"),
                func.sum(Trade.gross_pnl).label("total_gross_pnl"),
                func.count(Trade.id).label("closed_count")
            ).where(Trade.status.in_(["closed", "stopped_out"]))
        )
        pnl_row = pnl_result.one_or_none()

        # Quota status
        quota_status = {}
        if _quota_manager:
            try:
                quota_status = await _quota_manager.get_status()
            except Exception as e:
                logger.warning("Could not fetch quota status: %s", str(e))

        # System flags
        halt_result = await db.execute(
            select(SystemFlag).where(SystemFlag.key == "HALT_FLAG")
        )
        halt_flag = halt_result.scalar_one_or_none()
        is_halted = halt_flag and halt_flag.value == "true"

        # Recent theses (last 5)
        recent_theses_result = await db.execute(
            select(TradeThesis)
            .order_by(TradeThesis.created_at.desc())
            .limit(5)
        )
        recent_theses = recent_theses_result.scalars().all()

        return {
            "market": settings.MARKET,
            "broker": settings.BROKER,
            "portfolio": portfolio_data,
            "stats": {
                "total_trades": total_trades,
                "open_trades": open_trades,
                "pending_theses": pending_theses,
                "total_net_pnl": round(pnl_row.total_net_pnl or 0, 2) if pnl_row else 0,
                "total_gross_pnl": round(pnl_row.total_gross_pnl or 0, 2) if pnl_row else 0,
                "closed_trades": pnl_row.closed_count or 0 if pnl_row else 0
            },
            "quota": quota_status,
            "system": {
                "halt_flag": is_halted,
                "halt_reason": halt_flag.reason if halt_flag and is_halted else None,
                "market_timezone": settings.MARKET_TIMEZONE
            },
            "recent_theses": [
                {
                    "id": t.id,
                    "ticker": t.ticker,
                    "direction": t.direction,
                    "conviction": t.conviction,
                    "status": t.status,
                    "created_at": t.created_at.isoformat() if t.created_at else None
                }
                for t in recent_theses
            ],
            "timestamp": now_ist().isoformat()
        }
    except Exception as e:
        logger.error("Dashboard summary error: %s", str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/clear-halt")
async def clear_halt_flag(db: AsyncSession = Depends(get_db)):
    """Clear the HALT_FLAG. Only user can do this manually."""
    try:
        flag = await db.get(SystemFlag, "HALT_FLAG")
        if flag:
            flag.value = "false"
            flag.reason = "Manually cleared by user"
            flag.updated_at = now_ist_naive()
        else:
            flag = SystemFlag(key="HALT_FLAG", value="false")
            db.add(flag)
        await db.commit()
        logger.info("HALT_FLAG cleared by user")
        return {"success": True, "message": "Halt flag cleared. Trading resumed."}
    except Exception as e:
        logger.error("Error clearing halt flag: %s", str(e))
        try:
            await db.rollback()
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/market-status")
async def get_market_status():
    """Return current market open/close status."""
    # Calendar injected at startup
    return {
        "market": settings.MARKET,
        "timezone": settings.MARKET_TIMEZONE,
        "timestamp": now_ist().isoformat()
    }
