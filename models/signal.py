"""
models/signal.py — Signal SQLAlchemy ORM model and SignalOutput dataclass.
"""
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from utils.time_utils import now_ist_naive
from typing import Optional

from sqlalchemy import String, Float, DateTime, Text, Integer, Boolean, Date
from sqlalchemy.orm import Mapped, mapped_column

from models.database import Base


def _new_uuid() -> str:
    return str(uuid.uuid4())


@dataclass
class SignalOutput:
    """
    Normalized output from any AnalysisAgent run.
    Market-agnostic — fields carry meaning for both US and Indian markets.
    """
    agent_type: str                  # "technical", "fundamental", "macro"
    ticker: str
    market: str                      # "us" or "india" — stamped at generation time
    direction_bias: str              # "bullish", "bearish", "neutral"
    confidence: float                # 0.0 to 1.0
    key_factors: list = field(default_factory=list)    # Max 5 bullet points
    risk_factors: list = field(default_factory=list)   # Max 3 red flags
    raw_data_summary: str = ""
    atr_value: float = 0.0
    current_price_value: float = 0.0
    generated_at: datetime = field(default_factory=lambda: now_ist_naive)


class Signal(Base):
    __tablename__ = "signals"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_uuid)
    ticker: Mapped[str] = mapped_column(String, nullable=False, index=True)
    agent_type: Mapped[str] = mapped_column(String, nullable=False)
    market: Mapped[str] = mapped_column(String, nullable=False, default="us")
    direction_bias: Mapped[str] = mapped_column(String, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    key_factors_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    risk_factors_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    raw_data_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    generated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)


class WatchlistItem(Base):
    __tablename__ = "watchlist"

    ticker: Mapped[str] = mapped_column(String, primary_key=True)
    added_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)
    active: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    sector: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class QuotaUsage(Base):
    __tablename__ = "quota_usage"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_uuid)
    tier: Mapped[str] = mapped_column(String, nullable=False, index=True)
    tokens_used: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    call_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    date_str: Mapped[str] = mapped_column(String, nullable=False, index=True)
    last_updated: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)


class SystemFlag(Base):
    __tablename__ = "system_flags"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    value: Mapped[str] = mapped_column(String, nullable=False, default="false")
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class TickerSignalCache(Base):
    """
    Lightweight per-ticker cache tracking the market state at last signal generation.
    Used to skip redundant LLM agent calls when price and regime haven't changed.

    Invalidation rules (checked in order):
      1. last_updated is from a prior IST calendar day → always stale
      2. Current regime != last_signal_regime → stale
      3. |current_price - last_signal_price| / last_signal_price >= 0.005 → stale
      4. All three pass → cache hit, skip signal generation
    """
    __tablename__ = "ticker_signal_cache"

    ticker: Mapped[str] = mapped_column(String, primary_key=True)
    last_signal_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    last_signal_regime: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    last_updated: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=now_ist_naive
    )
    # Date portion stored separately for cheap day-boundary comparison
    last_updated_date: Mapped[Optional[datetime]] = mapped_column(Date, nullable=True)