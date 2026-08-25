"""add hit_target to trades

Revision ID: 23681d475824
Revises: 696c279b4985
Create Date: 2026-08-23 20:27:03.427914

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '23681d475824'
down_revision: Union[str, Sequence[str], None] = '696c279b4985'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('trades', schema=None) as batch_op:
        batch_op.add_column(sa.Column('hit_target', sa.Integer(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('trades', schema=None) as batch_op:
        batch_op.drop_column('hit_target')