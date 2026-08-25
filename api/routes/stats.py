"""
api/routes/stats.py — System stats and no-trade journal endpoint.
Read side of the no_trade_log table. Tells you immediately whether the system
is over-filtering, which tickers are perpetually flat, and signal quality trends.
"""
import logging
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select, func, text
from sqlalchemy.ext.asyncio import AsyncSession

from utils.time_utils import today_ist
from models.database import get_db
from models.no_trade_log import NoTradeLog

router = APIRouter(prefix="/api/v1", tags=["stats"])
logger = logging.getLogger(__name__)

# Broker/portfolio reference — injected from main.py same pattern as other routes
_paper_broker = None


def set_dependencies(paper_broker):
    global _paper_broker
    _paper_broker = paper_broker


# ─────────────────────────────────────────────────────────────────────────────
# /api/v1/stats
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/stats")
async def get_stats(
    days: int = Query(default=7, ge=1, le=90, description="Lookback window in days"),
    db: AsyncSession = Depends(get_db)
):
    """
    System-level stats: thesis generation rate, block rates, signal distribution,
    most-blocked tickers, no-trade reason breakdown, portfolio P&L summary.
    """
    since = today_ist() - timedelta(days=days)

    # ── Total no-trade rows in window ────────────────────────────────────────
    total_result = await db.execute(
        select(func.count(NoTradeLog.id)).where(NoTradeLog.cycle_date >= since)
    )
    total_no_trade: int = total_result.scalar() or 0

    # ── No-trade reason breakdown ────────────────────────────────────────────
    reason_result = await db.execute(
        select(NoTradeLog.no_trade_reason, func.count(NoTradeLog.id))
        .where(NoTradeLog.cycle_date >= since)
        .where(NoTradeLog.no_trade_reason.isnot(None))
        .group_by(NoTradeLog.no_trade_reason)
        .order_by(func.count(NoTradeLog.id).desc())
    )
    no_trade_by_reason: dict = {}
    risk_block_count = 0
    earnings_blackout_count = 0
    for reason, count in reason_result.all():
        # Normalise reason string to a slug key
        key = reason.strip().lower().replace(" ", "_").replace("-", "_")[:60]
        no_trade_by_reason[key] = count
        # Classify for top-level rates
        if any(w in reason.lower() for w in ("risk", "position_limit", "sector_cap", "daily_loss", "r:r")):
            risk_block_count += count
        if any(w in reason.lower() for w in ("earnings", "blackout", "results")):
            earnings_blackout_count += count

    # ── Signal agreement breakdown ────────────────────────────────────────────
    agreement_result = await db.execute(
        select(NoTradeLog.signal_agreement, func.count(NoTradeLog.id))
        .where(NoTradeLog.cycle_date >= since)
        .where(NoTradeLog.signal_agreement.isnot(None))
        .group_by(NoTradeLog.signal_agreement)
    )
    signal_agreement_dist = {row[0]: row[1] for row in agreement_result.all()}

    # ── Most blocked tickers ─────────────────────────────────────────────────
    blocked_result = await db.execute(
        select(NoTradeLog.ticker, func.count(NoTradeLog.id).label("cnt"))
        .where(NoTradeLog.cycle_date >= since)
        .group_by(NoTradeLog.ticker)
        .order_by(func.count(NoTradeLog.id).desc())
        .limit(10)
    )
    most_blocked_tickers = [row[0] for row in blocked_result.all()]

    # ── Signal distribution per ticker ──────────────────────────────────────
    signal_rows = await db.execute(
        select(
            NoTradeLog.ticker,
            NoTradeLog.tech_bias,
            NoTradeLog.fund_bias,
            NoTradeLog.macro_bias,
        )
        .where(NoTradeLog.cycle_date >= since)
    )
    signal_distribution: dict = defaultdict(lambda: defaultdict(int))
    for ticker, tech, fund, macro in signal_rows.all():
        if tech:
            signal_distribution[ticker][f"tech_{tech}"] += 1
        if fund:
            signal_distribution[ticker][f"fund_{fund}"] += 1
        if macro:
            signal_distribution[ticker][f"macro_{macro}"] += 1
    # Convert inner defaultdicts to plain dicts for JSON serialisation
    signal_distribution_7d = {k: dict(v) for k, v in signal_distribution.items()}

    # ── Thesis generation rate ───────────────────────────────────────────────
    # Fetch from TradeThesis table
    try:
        from models.thesis import TradeThesis
        thesis_result = await db.execute(
            select(func.count(TradeThesis.id))
            .where(TradeThesis.created_at >= datetime.combine(since, datetime.min.time()))
        )
        thesis_count: int = thesis_result.scalar() or 0
    except Exception:
        thesis_count = 0

    total_decisions = total_no_trade + thesis_count
    thesis_generation_rate = round(thesis_count / total_decisions, 4) if total_decisions > 0 else 0.0
    risk_block_rate = round(risk_block_count / total_no_trade, 4) if total_no_trade > 0 else 0.0
    earnings_blackout_rate = round(earnings_blackout_count / total_no_trade, 4) if total_no_trade > 0 else 0.0

    # ── Portfolio P&L from paper broker ─────────────────────────────────────
    portfolio_pnl = None
    open_positions = 0
    if _paper_broker is not None:
        try:
            open_positions = len(await _paper_broker.get_positions())
        except Exception as e:
            logger.warning("Could not fetch portfolio from paper broker: %s", str(e))

    # ── Recent no-trade log entries (last 20) ────────────────────────────────
    recent_result = await db.execute(
        select(NoTradeLog)
        .where(NoTradeLog.cycle_date >= since)
        .order_by(NoTradeLog.created_at.desc())
        .limit(20)
    )
    recent_entries = [_log_to_dict(row) for row in recent_result.scalars().all()]

    return {
        "window_days": days,
        "since": since.isoformat(),
        "total_no_trade_decisions": total_no_trade,
        "total_thesis_generated": thesis_count,
        "thesis_generation_rate": thesis_generation_rate,
        "risk_block_rate": risk_block_rate,
        "earnings_blackout_rate": earnings_blackout_rate,
        "no_trade_by_reason": no_trade_by_reason,
        "signal_agreement_distribution": signal_agreement_dist,
        "signal_distribution_7d": signal_distribution_7d,
        "most_blocked_tickers": most_blocked_tickers,
        "portfolio_pnl": portfolio_pnl,
        "open_positions": open_positions,
        "recent_no_trade_log": recent_entries,
    }


# ─────────────────────────────────────────────────────────────────────────────
# /api/v1/no-trade-log — paginated query endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/no-trade-log")
async def get_no_trade_log(
    ticker: Optional[str] = Query(default=None),
    reason: Optional[str] = Query(default=None, description="Partial match on no_trade_reason"),
    days: int = Query(default=30, ge=1, le=365),
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db)
):
    """
    Query the no_trade_log table with optional ticker and reason filters.
    Use this to drill into why a specific ticker keeps getting blocked.
    """
    since = today_ist() - timedelta(days=days)
    query = (
        select(NoTradeLog)
        .where(NoTradeLog.cycle_date >= since)
        .order_by(NoTradeLog.created_at.desc())
        .limit(limit)
    )
    if ticker:
        query = query.where(NoTradeLog.ticker == ticker.upper())
    if reason:
        query = query.where(NoTradeLog.no_trade_reason.ilike(f"%{reason}%"))

    result = await db.execute(query)
    rows = result.scalars().all()
    return {
        "count": len(rows),
        "filters": {"ticker": ticker, "reason": reason, "days": days},
        "entries": [_log_to_dict(r) for r in rows],
    }


def _log_to_dict(log: NoTradeLog) -> dict:
    return {
        "id": log.id,
        "ticker": log.ticker,
        "cycle_date": log.cycle_date.isoformat() if log.cycle_date else None,
        "created_at": log.created_at.isoformat() if log.created_at else None,
        "tech_bias": log.tech_bias,
        "tech_conf": log.tech_conf,
        "fund_bias": log.fund_bias,
        "fund_conf": log.fund_conf,
        "macro_bias": log.macro_bias,
        "macro_conf": log.macro_conf,
        "no_trade_reason": log.no_trade_reason,
        "would_trade_if": log.would_trade_if,
        "market_regime": log.market_regime,
        "signal_agreement": log.signal_agreement,
        "pe_ratio": log.pe_ratio,
        "sector": log.sector,
    }
