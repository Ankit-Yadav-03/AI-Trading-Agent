"""
models/trade.py — Trade SQLAlchemy ORM model.
"""
import uuid
from datetime import datetime
from utils.time_utils import now_ist_naive
from typing import Optional

from sqlalchemy import String, Float, Integer, DateTime, Text, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from models.database import Base


def _new_uuid() -> str:
    return str(uuid.uuid4())


class Trade(Base):
    __tablename__ = "trades"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_uuid)
    thesis_id: Mapped[str] = mapped_column(String, ForeignKey("trade_theses.id"), nullable=False)
    ticker: Mapped[str] = mapped_column(String, nullable=False, index=True)
    direction: Mapped[str] = mapped_column(String, nullable=False)           # "long" or "short"
    entry_price: Mapped[float] = mapped_column(Float, nullable=False)
    exit_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    shares: Mapped[int] = mapped_column(Integer, nullable=False)
    transaction_cost_total: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    net_pnl: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    net_pnl_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gross_pnl: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String, nullable=False, default="open")
    # "open", "closed", "stopped_out"
    market: Mapped[str] = mapped_column(String, nullable=False, default="us")
    broker_order_id: Mapped[str] = mapped_column(String, nullable=False, default="")
    stop_order_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    holding_days: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    opened_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)
    closed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    close_reason: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # "target_hit", "stop_hit", "manual_close", "expired",
    # "scale_out", "reversal_detected", "capital_rotation"
    review_completed: Mapped[bool] = mapped_column(Integer, nullable=False, default=0)
    # Trailing stop tracking
    high_watermark: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    trailing_stop_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # Scale-out reentry tracking
    entry_source: Mapped[str] = mapped_column(
        String, nullable=False, default="analysis"
    )
    # "analysis" = normal pipeline entry
    # "scale_reentry" = mechanical reentry after scale-out close

    reentry_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    # How many times the parent position was reentered.
    # Cap at 1 per position per day — prevents infinite reentry loops.

    # ML training label — market outcome, LLM-independent
    # 1 = price hit target before stop (profitable outcome)
    # 0 = stop hit, or closed at loss via reversal/rotation
    # None = manual close, scale_out, or outcome ambiguous
    # Written by close_position() — never set manually
    hit_target: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
