"""
models/cycle_summary.py — CycleSummary SQLAlchemy ORM model.

One row written per analysis cycle. Provides cycle-level observability
without requiring log parsing. Surface on dashboard as cycle history panel.

Written by jobs.py at the END of each run_analysis_cycle() call.
Read by api/routes/dashboard.py for the /api/cycles endpoint.
"""
import uuid
from datetime import datetime
from utils.time_utils import now_ist_naive
from typing import Optional

from sqlalchemy import String, Float, Integer, DateTime, Text
from sqlalchemy.orm import Mapped, mapped_column

from models.database import Base


def _new_uuid() -> str:
    return str(uuid.uuid4())


class CycleSummary(Base):
    __tablename__ = "cycle_summaries"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_uuid)

    # Timing
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    completed_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    # Market context
    market_regime_trend: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    market_regime_bias: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    market_regime_volatility: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    nifty_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    fii_net_crore: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    dii_net_crore: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    institutional_mood: Mapped[Optional[str]] = mapped_column(String, nullable=True)

    # Ticker counts
    tickers_total: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tickers_processed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tickers_skipped_positions: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tickers_skipped_earnings: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tickers_skipped_thesis_exists: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tickers_ingestion_failed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Decision counts
    theses_generated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    theses_approved: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    theses_blocked_risk: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    theses_auto_approved: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    no_trades: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Ticker name lists (comma-separated for quick display)
    skipped_positions_tickers: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    skipped_earnings_tickers: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    thesis_tickers: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    no_trade_tickers: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Portfolio snapshot at cycle start
    portfolio_value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    cash_available: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    open_positions_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)