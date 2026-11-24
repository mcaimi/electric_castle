"""instance restart tracking

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-24 00:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from electric_castle.db.types import UTCDateTime

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:

    with op.batch_alter_table("instances", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("restart_count", sa.Integer(), server_default="0", nullable=False)
        )
        batch_op.add_column(
            sa.Column("restart_streak", sa.Integer(), server_default="0", nullable=False)
        )
        batch_op.add_column(sa.Column("streak_started_at", UTCDateTime(), nullable=True))
        batch_op.add_column(sa.Column("backoff_until", UTCDateTime(), nullable=True))
        batch_op.add_column(sa.Column("running_since", UTCDateTime(), nullable=True))


def downgrade() -> None:

    with op.batch_alter_table("instances", schema=None) as batch_op:
        batch_op.drop_column("running_since")
        batch_op.drop_column("backoff_until")
        batch_op.drop_column("streak_started_at")
        batch_op.drop_column("restart_streak")
        batch_op.drop_column("restart_count")
