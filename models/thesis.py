"""
models/thesis.py — TradeThesis SQLAlchemy ORM model.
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


class TradeThesis(Base):
    __tablename__ = "trade_theses"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_new_uuid)
    ticker: Mapped[str] = mapped_column(String, nullable=False, index=True)
    direction: Mapped[str] = mapped_column(String, nullable=False)           # "long" or "short"
    conviction: Mapped[str] = mapped_column(String, nullable=False)          # "high", "medium", "low"
    thesis_text: Mapped[str] = mapped_column(Text, nullable=False)           # Full LLM reasoning
    entry_price_target: Mapped[float] = mapped_column(Float, nullable=False)
    stop_loss: Mapped[float] = mapped_column(Float, nullable=False)
    take_profit: Mapped[float] = mapped_column(Float, nullable=False)
    position_size_shares: Mapped[int] = mapped_column(Integer, nullable=False)
    position_size_pct: Mapped[float] = mapped_column(Float, nullable=False)
    estimated_transaction_cost: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    minimum_viable_profit: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    signals_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    retrieved_memories_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    market: Mapped[str] = mapped_column(String, nullable=False, default="india")
    status: Mapped[str] = mapped_column(String, nullable=False, default="pending")
    # "pending", "approved", "rejected", "expired"
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=now_ist_naive)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    rejected_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    risk_reward_ratio: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    market_regime: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    invalidation_condition: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    primary_risk: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    signal_agreement: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # "strong", "moderate", "weak", "conflicting" — set by orchestrator

    # ── Decision audit log (Phase 0 gate requirement) ─────────────────────────
    # Every manual approve/reject must record a reason. Auto-approvals record
    # "AUTO_APPROVED" as the source so they're distinguishable in the audit trail.
    approval_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Free text: why you approved this thesis. Required for manual approvals.
    # Auto-approvals set this to "AUTO_APPROVED: high/medium conviction threshold met".
    approved_by: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    # "user" | "auto" — distinguishes manual from system approvals in queries.