"""
api/routes/thesis.py — Thesis review endpoints.
Human approval/rejection of trade theses before any order executes.
"""
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from utils.time_utils import now_ist_naive
from models.database import get_db
from models.thesis import TradeThesis

router = APIRouter(prefix="/api/thesis", tags=["thesis"])
logger = logging.getLogger(__name__)

_execution_agent = None
_ws_manager = None


def set_dependencies(execution_agent, ws_manager):
    global _execution_agent, _ws_manager
    _execution_agent = execution_agent
    _ws_manager = ws_manager


class ApproveRequest(BaseModel):
    notes: Optional[str] = None

class RejectRequest(BaseModel):
    reason: str = ""


@router.get("/pending")
async def get_pending_theses(db: AsyncSession = Depends(get_db)):
    """Return all pending theses awaiting human review."""
    result = await db.execute(
        select(TradeThesis)
        .where(TradeThesis.status == "pending")
        .order_by(TradeThesis.created_at.desc())
    )
    theses = result.scalars().all()
    return {"theses": [_thesis_to_dict(t) for t in theses]}


@router.get("/{thesis_id}")
async def get_thesis(thesis_id: str, db: AsyncSession = Depends(get_db)):
    """Return full details of a specific thesis."""
    thesis = await db.get(TradeThesis, thesis_id)
    if not thesis:
        raise HTTPException(status_code=404, detail="Thesis not found")
    return _thesis_to_dict(thesis, full=True)


@router.post("/{thesis_id}/approve")
async def approve_thesis(
    thesis_id: str,
    body: ApproveRequest = ApproveRequest(),  # default empty body — backward compat
    background_tasks: BackgroundTasks = None,
    db: AsyncSession = Depends(get_db)
):
    thesis = await db.get(TradeThesis, thesis_id)
    if not thesis:
        raise HTTPException(status_code=404, detail="Thesis not found")
 
    if thesis.status != "pending":
        raise HTTPException(
            status_code=400,
            detail=f"Thesis is not pending (current status: {thesis.status})"
        )
 
    # Warn if no approval notes — Phase 0 gate requires logging override decisions
    if not body.notes:
        logger.warning(
            "Thesis %s approved WITHOUT notes — Phase 0 requires logging "
            "approval reasoning. Ticker: %s %s conviction=%s",
            thesis_id, thesis.ticker, thesis.direction, thesis.conviction
        )
 
    # Update thesis status + audit fields
    thesis.status        = "approved"
    thesis.approved_at   = now_ist_naive()
    thesis.approved_by   = "user"
    thesis.approval_notes = body.notes or None  # NULL if not provided, not empty string
    await db.commit()
 
    logger.info(
        "Thesis APPROVED by user: %s %s %s conviction=%s notes=%s",
        thesis_id, thesis.ticker, thesis.direction, thesis.conviction,
        repr(body.notes or "")
    )
 
    # Execute in background — don't block the HTTP response
    if _execution_agent and background_tasks:
        background_tasks.add_task(_execute_approved_thesis, thesis_id)
 
    return {
        "status": "approved",
        "thesis_id": thesis_id,
        "ticker": thesis.ticker,
        "approved_by": "user",
        "approval_notes": thesis.approval_notes,
        "warning": None if body.notes else "No approval notes provided — consider logging your reasoning"
    }
 
 
@router.post("/{thesis_id}/reject")
async def reject_thesis(
    thesis_id: str,
    body: RejectRequest = RejectRequest(),  # default empty body — backward compat
    db: AsyncSession = Depends(get_db)
):
    thesis = await db.get(TradeThesis, thesis_id)
    if not thesis:
        raise HTTPException(status_code=404, detail="Thesis not found")
 
    if thesis.status != "pending":
        raise HTTPException(
            status_code=400,
            detail=f"Thesis is not pending (current status: {thesis.status})"
        )
 
    # Warn if no rejection reason
    if not body.reason:
        logger.warning(
            "Thesis %s rejected WITHOUT reason — Phase 0 requires logging "
            "rejection reasoning. Ticker: %s %s conviction=%s",
            thesis_id, thesis.ticker, thesis.direction, thesis.conviction
        )
 
    # Update thesis status + audit fields
    # rejected_reason already existed on the model — reuse it for user rejections too.
    # approved_by = "user" signals this was a manual rejection, not a system one
    # (system rejections like RR_TOO_LOW set rejected_reason directly via risk agent
    # without going through this endpoint, and don't set approved_by).
    thesis.status          = "rejected"
    thesis.approved_by     = "user"
    thesis.rejected_reason = body.reason or "User rejected without providing reason"
    await db.commit()
 
    logger.info(
        "Thesis REJECTED by user: %s %s %s conviction=%s reason=%s",
        thesis_id, thesis.ticker, thesis.direction, thesis.conviction,
        repr(body.reason or "")
    )
 
    return {
        "status": "rejected",
        "thesis_id": thesis_id,
        "ticker": thesis.ticker,
        "rejected_by": "user",
        "rejected_reason": thesis.rejected_reason,
        "warning": None if body.reason else "No rejection reason provided — consider logging your reasoning"
    }


@router.get("/history/all")
async def get_thesis_history(
    limit: int = 50,
    status: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """Return thesis history with optional status filter."""
    query = select(TradeThesis).order_by(TradeThesis.created_at.desc()).limit(limit)
    if status:
        query = query.where(TradeThesis.status == status)
    result = await db.execute(query)
    theses = result.scalars().all()
    return {"theses": [_thesis_to_dict(t) for t in theses]}


async def _execute_approved_thesis(thesis_id: str):
    """Background task: execute an approved thesis via execution agent."""
    from models.database import AsyncSessionLocal
    try:
        async with AsyncSessionLocal() as session:
            thesis = await session.get(TradeThesis, thesis_id)
            if thesis and _execution_agent:
                trade = await _execution_agent.execute_approved_thesis(thesis, session)
                if trade:
                    logger.info("Trade executed from background task: %s", trade.id)
                    if _ws_manager:
                        await _ws_manager.broadcast({
                            "type": "trade_opened",
                            "trade_id": trade.id,
                            "ticker": trade.ticker
                        })
    except Exception as e:
        logger.error("Background execution failed for thesis %s: %s", thesis_id, str(e))


def _thesis_to_dict(thesis: TradeThesis, full: bool = False) -> dict:
    d = {
        "id": thesis.id,
        "ticker": thesis.ticker,
        "direction": thesis.direction,
        "conviction": thesis.conviction,
        "entry_price_target": thesis.entry_price_target,
        "stop_loss": thesis.stop_loss,
        "take_profit": thesis.take_profit,
        "position_size_shares": thesis.position_size_shares,
        "position_size_pct": thesis.position_size_pct,
        "estimated_transaction_cost": thesis.estimated_transaction_cost,
        "minimum_viable_profit": thesis.minimum_viable_profit,
        "risk_reward_ratio": thesis.risk_reward_ratio,
        "market": thesis.market,
        "status": thesis.status,
        "market_regime": thesis.market_regime,
        "primary_risk": thesis.primary_risk,
        "created_at": thesis.created_at.isoformat() if thesis.created_at else None,
        "approved_at": thesis.approved_at.isoformat() if thesis.approved_at else None,
        "rejected_reason": thesis.rejected_reason,
        "approved_by": thesis.approved_by,
        "approval_notes": thesis.approval_notes
    }
    if full:
        d["thesis_text"] = thesis.thesis_text
        d["signals_json"] = thesis.signals_json
        d["retrieved_memories_json"] = thesis.retrieved_memories_json
        d["invalidation_condition"] = thesis.invalidation_condition
    return d

