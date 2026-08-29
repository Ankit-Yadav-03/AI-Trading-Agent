"""new table pending_entries

Revision ID: dd921c3b7e1c
Revises: 8953fc60c3f8
Create Date: 2026-08-29 23:57:53.985414

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'dd921c3b7e1c'
down_revision: Union[str, Sequence[str], None] = '8953fc60c3f8'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """
    Create pending_entries table.

    This table supports the async fill simulation model (T1.1):
      - Entry limit orders are placed as pending (not instant-fill)
      - simulate_pending_fills() checks OHLCV each monitor tick to confirm fills
      - process_filled_entries() creates Trade + stop + PaperPosition on confirmed fill

    Replaces the previous instant-fill model in PaperBroker.place_limit_order().

    New columns vs previous model:
      - All columns are new (new table, no existing table to alter)
      - parent_trade_id: FK to trades.id for scale_reentry entries (reentry_count tracking)
      - fill_status: lifecycle state — "pending" | "filled" | "cancelled" | "expired"
      - trade_created: boolean guard against double-processing by process_filled_entries()
    """
    op.create_table(
        "pending_entries",

        # Primary key
        sa.Column("id", sa.String(), nullable=False),

        # Order identity
        sa.Column("order_id", sa.String(), nullable=False),
        sa.Column("ticker", sa.String(), nullable=False),
        sa.Column("instrument_key", sa.String(), nullable=False),

        # Order parameters
        sa.Column("side", sa.String(), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("limit_price", sa.Float(), nullable=False),
        sa.Column("time_in_force", sa.String(), nullable=False, server_default="day"),

        # Thesis context — needed for Trade creation and stop placement after fill
        sa.Column("thesis_id", sa.String(), nullable=False),
        sa.Column("direction", sa.String(), nullable=False),
        sa.Column("stop_loss", sa.Float(), nullable=False),
        sa.Column("take_profit", sa.Float(), nullable=False),

        # Reentry context — only populated for scale_reentry entries
        sa.Column("entry_source", sa.String(), nullable=True),
        sa.Column("reentry_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("parent_trade_id", sa.String(), nullable=True),

        # Lifecycle timestamps
        sa.Column("placed_at", sa.DateTime(), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=True),

        # Fill result — populated by simulate_pending_fills() on confirmation
        sa.Column("fill_status", sa.String(), nullable=False, server_default="pending"),
        sa.Column("filled_at", sa.DateTime(), nullable=True),
        sa.Column("fill_price", sa.Float(), nullable=True),

        # Processing guard — prevents double-processing by process_filled_entries()
        sa.Column("trade_created", sa.Integer(), nullable=False, server_default="0"),

        sa.PrimaryKeyConstraint("id"),
    )

    # Indexes — order_id must be unique (prevents duplicate pending orders)
    op.create_index(
        "ix_pending_entries_order_id",
        "pending_entries",
        ["order_id"],
        unique=True
    )
    # ticker index — simulate_pending_fills() queries by fill_status, scans ticker
    op.create_index(
        "ix_pending_entries_ticker",
        "pending_entries",
        ["ticker"],
        unique=False
    )
    # thesis_id index — process_filled_entries() joins to TradeThesis
    op.create_index(
        "ix_pending_entries_thesis_id",
        "pending_entries",
        ["thesis_id"],
        unique=False
    )
    # Composite index for the two hottest queries:
    #   simulate_pending_fills:   WHERE fill_status = 'pending'
    #   process_filled_entries:   WHERE fill_status = 'filled' AND trade_created = 0
    op.create_index(
        "ix_pending_entries_fill_status_trade_created",
        "pending_entries",
        ["fill_status", "trade_created"],
        unique=False
    )


def downgrade() -> None:
    """
    Drop pending_entries table and all its indexes.

    WARNING: Any pending or filled-but-unprocessed entries will be lost.
    Run only when rolling back to the instant-fill model entirely.
    Ensure no pending_entries rows exist (or document the loss) before downgrading.
    """
    op.drop_index("ix_pending_entries_fill_status_trade_created", table_name="pending_entries")
    op.drop_index("ix_pending_entries_thesis_id", table_name="pending_entries")
    op.drop_index("ix_pending_entries_ticker", table_name="pending_entries")
    op.drop_index("ix_pending_entries_order_id", table_name="pending_entries")
    op.drop_table("pending_entries")
