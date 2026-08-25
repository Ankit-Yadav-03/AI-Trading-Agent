"""
models/paper_trading.py — SQLite ORM models for paper trading state.

Three tables:
  paper_account   — single row, persists capital and cash across sessions
  paper_positions — one row per open ticker, updated on every buy/sell
  paper_orders    — full order log, one row per order placed

Capital lifecycle:
  - First run: seeded from PAPER_INITIAL_CAPITAL in .env (default ₹1,00,000)
  - Every run after: loaded from paper_account, carries forward P&L
  - Cash decreases on buy, increases on sell
  - Total value = cash + sum(position market values)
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


class PaperAccount(Base):
    """
    Single-row table representing the paper trading account state.
    Never insert more than one row. Always read and update the existing row.
    """
    __tablename__ = "paper_account"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_uuid)
    cash: Mapped[float] = mapped_column(Float, nullable=False)
    initial_capital: Mapped[float] = mapped_column(Float, nullable=False)
    total_realized_pnl: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_trades: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    winning_trades: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    losing_trades: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)


class PaperPosition(Base):
    """
    One row per ticker with an open paper position.
    Deleted when position is fully closed.
    Updated when position is partially closed or added to.
    """
    __tablename__ = "paper_positions"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_uuid)
    ticker: Mapped[str] = mapped_column(String, nullable=False, unique=True, index=True)
    instrument_key: Mapped[str] = mapped_column(String, nullable=False)
    direction: Mapped[str] = mapped_column(String, nullable=False)        # "long" or "short"
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    avg_entry_price: Mapped[float] = mapped_column(Float, nullable=False)
    last_known_price: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    unrealized_pnl: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    stop_loss: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    take_profit: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    opened_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)
    trade_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)    # links to Trade table
    sandbox_order_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # Trailing stop tracking
    high_watermark: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    trailing_stop_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    trailing_stop_active: Mapped[bool] = mapped_column(Integer, nullable=False, default=0)
    last_reversal_check: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    reversal_signals_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class PaperOrder(Base):
    """
    Full log of every order placed through the paper broker.
    Never deleted — permanent audit trail.
    """
    __tablename__ = "paper_orders"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_uuid)
    ticker: Mapped[str] = mapped_column(String, nullable=False, index=True)
    instrument_key: Mapped[str] = mapped_column(String, nullable=False)
    order_type: Mapped[str] = mapped_column(String, nullable=False)          # "limit", "stop", "close"
    side: Mapped[str] = mapped_column(String, nullable=False)                # "buy" or "sell"
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    limit_price: Mapped[float] = mapped_column(Float, nullable=False)
    fill_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String, nullable=False, default="pending")
    # "pending", "filled", "cancelled", "rejected"
    sandbox_order_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    cash_before: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    cash_after: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    realized_pnl: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    placed_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)
    filled_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)