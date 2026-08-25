"""
api/routes/trades.py — Trade history and position management endpoints.
"""
import logging
from datetime import datetime, UTC
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.database import get_db
from models.trade import Trade
from models.thesis import TradeThesis

router = APIRouter(prefix="/api/trades", tags=["trades"])
logger = logging.getLogger(__name__)

_execution_agent = None
_ws_manager = None


def set_dependencies(execution_agent, ws_manager):
    global _execution_agent, _ws_manager
    _execution_agent = execution_agent
    _ws_manager = ws_manager


@router.get("/open")
async def get_open_trades(db: AsyncSession = Depends(get_db)):
    """Return all currently open trades."""
    result = await db.execute(
        select(Trade).where(Trade.status == "open").order_by(Trade.opened_at.desc())
    )
    trades = result.scalars().all()
    return {"trades": [_trade_to_dict(t) for t in trades]}


@router.get("/history")
async def get_trade_history(
    limit: int = Query(default=100, le=500),
    outcome: Optional[str] = None,
    ticker: Optional[str] = None,
    market: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """Return closed trade history with optional filters."""
    query = select(Trade).where(
        Trade.status.in_(["closed", "stopped_out"])
    ).order_by(Trade.closed_at.desc()).limit(limit)

    if ticker:
        query = query.where(Trade.ticker == ticker.upper())
    if market:
        query = query.where(Trade.market == market)
    if outcome == "win":
        query = query.where(Trade.net_pnl > 0)
    elif outcome == "loss":
        query = query.where(Trade.net_pnl < 0)

    result = await db.execute(query)
    trades = result.scalars().all()
    return {"trades": [_trade_to_dict(t, full=True) for t in trades]}


@router.get("/{trade_id}")
async def get_trade(trade_id: str, db: AsyncSession = Depends(get_db)):
    """Return full details of a specific trade including linked thesis."""
    trade = await db.get(Trade, trade_id)
    if not trade:
        raise HTTPException(status_code=404, detail="Trade not found")

    trade_dict = _trade_to_dict(trade, full=True)

    # Attach linked thesis
    if trade.thesis_id:
        thesis = await db.get(TradeThesis, trade.thesis_id)
        if thesis:
            trade_dict["thesis"] = {
                "thesis_text": thesis.thesis_text,
                "conviction": thesis.conviction,
                "market_regime": thesis.market_regime,
                "invalidation_condition": thesis.invalidation_condition,
                "primary_risk": thesis.primary_risk,
                "signals_json": thesis.signals_json
            }

    return trade_dict


@router.post("/{trade_id}/close")
async def close_trade(trade_id: str, db: AsyncSession = Depends(get_db)):
    """Manually close an open trade."""
    trade = await db.get(Trade, trade_id)
    if not trade:
        raise HTTPException(status_code=404, detail="Trade not found")
    if trade.status != "open":
        raise HTTPException(status_code=400, detail=f"Trade is not open (status={trade.status})")

    if not _execution_agent:
        raise HTTPException(status_code=500, detail="Execution agent not available")

    success = await _execution_agent.close_position(trade, db, reason="manual_close")
    if not success:
        raise HTTPException(status_code=500, detail="Failed to close position — check logs")

    if _ws_manager:
        await _ws_manager.broadcast({
            "type": "trade_closed",
            "trade_id": trade_id,
            "ticker": trade.ticker,
            "reason": "manual_close"
        })

    return {
        "success": True,
        "message": f"Close order placed for {trade.ticker}",
        "trade_id": trade_id
    }


def _trade_to_dict(trade: Trade, full: bool = False) -> dict:
    d = {
        "id": trade.id,
        "thesis_id": trade.thesis_id,
        "ticker": trade.ticker,
        "direction": trade.direction,
        "entry_price": trade.entry_price,
        "exit_price": trade.exit_price,
        "shares": trade.shares,
        "transaction_cost_total": trade.transaction_cost_total,
        "gross_pnl": trade.gross_pnl,
        "net_pnl": trade.net_pnl,
        "status": trade.status,
        "market": trade.market,
        "holding_days": trade.holding_days,
        "close_reason": trade.close_reason,
        "opened_at": trade.opened_at.isoformat() if trade.opened_at else None,
        "closed_at": trade.closed_at.isoformat() if trade.closed_at else None,
        "review_completed": bool(trade.review_completed)
    }
    if full:
        d["broker_order_id"] = trade.broker_order_id
        d["stop_order_id"] = trade.stop_order_id
    return d
