"""
models/execution_log.py — ExecutionLog SQLAlchemy ORM model.

Tracks every order placed — entry and exit — with intended vs actual fill
prices so slippage can be measured once live execution begins.

Phase 0 / PaperBroker:  slippage_pct = 0.05% (simulated), fill = limit ± 0.05%
Phase 1 / UpstoxBroker: slippage_pct = real (fill differs from intended)

One row per order event. A round-trip trade produces two rows:
  entry:  order_type="entry_limit"
  exit:   order_type="exit_limit" | "stop_triggered" | "target_triggered"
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


class ExecutionLog(Base):
    __tablename__ = "execution_logs"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_uuid)

    # ── Links ─────────────────────────────────────────────────────────────────
    trade_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    # FK to trades.id — not enforced at DB level (matches project pattern)
    thesis_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    ticker: Mapped[str] = mapped_column(String, nullable=False, index=True)

    # ── Order identity ────────────────────────────────────────────────────────
    order_type: Mapped[str] = mapped_column(String, nullable=False)
    # "entry_limit" | "exit_limit" | "stop_triggered" | "target_triggered"
    order_id: Mapped[str] = mapped_column(String, nullable=False)
    # broker_order_id from OrderResult
    direction: Mapped[str] = mapped_column(String, nullable=False)
    # "long" | "short"
    side: Mapped[str] = mapped_column(String, nullable=False)
    # "buy" | "sell"
    shares: Mapped[int] = mapped_column(Integer, nullable=False)

    # ── Price tracking — core slippage data ───────────────────────────────────
    intended_price: Mapped[float] = mapped_column(Float, nullable=False)
    # Entry: thesis.entry_price_target (pre-quote adjustment)
    # Exit:  thesis.stop_loss or thesis.take_profit (the level that was set)
    limit_price: Mapped[float] = mapped_column(Float, nullable=False)
    # Price actually submitted to broker (after 0.2% buffer adjustment)
    fill_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # Actual fill from OrderResult.filled_price (NULL if order not filled yet)
    slippage_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # (fill_price - limit_price) / limit_price * 100
    # Positive = filled worse than limit (unfavorable)
    # Negative = filled better than limit (favorable, rare)
    # PaperBroker: always ~0.05% (simulated)
    # UpstoxBroker: real market slippage

    # ── Order outcome ─────────────────────────────────────────────────────────
    order_status: Mapped[str] = mapped_column(String, nullable=False)
    # From OrderResult.status: "filled" | "pending" | "cancelled" | "rejected"
    fill_qty: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    # OrderResult.filled_qty — may differ from shares if partial fill

    # ── Context ───────────────────────────────────────────────────────────────
    broker: Mapped[str] = mapped_column(String, nullable=False, default="paper")
    # "paper" | "upstox" — populated from broker class name
    market: Mapped[str] = mapped_column(String, nullable=False, default="india")
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Free text: e.g. "stop adjusted for fill drift: 0.15%", "target hit"

    # ── Timing ────────────────────────────────────────────────────────────────
    submitted_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)
    # When the order was placed — from OrderResult.submitted_at
    logged_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)
    # When this log row was written (may differ slightly from submitted_at)