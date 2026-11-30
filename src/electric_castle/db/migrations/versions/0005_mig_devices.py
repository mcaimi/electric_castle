"""mig devices

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-27 00:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("gpus", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("kind", sa.String(length=8), server_default="gpu", nullable=False)
        )
        batch_op.add_column(sa.Column("parent_uuid", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("mig_profile", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("mig_gi_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("mig_ci_id", sa.Integer(), nullable=True))
        batch_op.create_index(batch_op.f("ix_gpus_parent_uuid"), ["parent_uuid"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("gpus", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_gpus_parent_uuid"))
        batch_op.drop_column("mig_ci_id")
        batch_op.drop_column("mig_gi_id")
        batch_op.drop_column("mig_profile")
        batch_op.drop_column("parent_uuid")
        batch_op.drop_column("kind")
