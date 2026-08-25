"""
models/no_trade_log.py — NoTradeLog SQLAlchemy ORM model.

Records every no_trade decision from the orchestrator with full signal context.
High-ROI table: after 30 days you can query which tickers are perpetually flat,
which occasionally signal, and whether the "would trade if" conditions ever materialize.
"""
import uuid
from datetime import datetime
from utils.time_utils import now_ist_naive
from typing import Optional

from sqlalchemy import Integer, String, Float, DateTime, Text, Date
from sqlalchemy.orm import Mapped, mapped_column

from models.database import Base


def _new_uuid() -> str:
    return str(uuid.uuid4())


class NoTradeLog(Base):
    __tablename__ = "no_trade_log"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_uuid)

    # Core identification
    ticker: Mapped[str] = mapped_column(String, nullable=False, index=True)
    cycle_date: Mapped[datetime] = mapped_column(Date, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=now_ist_naive
    )

    # Signal values — exactly what the orchestrator received
    tech_bias: Mapped[Optional[str]] = mapped_column(String, nullable=True)   # bullish/bearish/neutral
    tech_conf: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    fund_bias: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    fund_conf: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    macro_bias: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    macro_conf: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Orchestrator output
    no_trade_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    would_trade_if: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    market_regime: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    signal_agreement: Mapped[Optional[str]] = mapped_column(String, nullable=True)

    # Fundamental context (useful for long-term analysis)
    pe_ratio: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sector: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    news_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)