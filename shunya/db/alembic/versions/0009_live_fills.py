"""Append-only log of every fill Alpaca reports for the account.

Revision ID: 0009_live_fills
Revises: 0008_ingest_marker
Create Date: 2027-01-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0009_live_fills"
down_revision: str | Sequence[str] | None = "0008_ingest_marker"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the table."""
    op.create_table(
        "live_fills",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("alpaca_order_id", sa.Text(), nullable=False),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("side", sa.Text(), nullable=False),
        sa.Column("qty", sa.Double(), nullable=False),
        sa.Column("price", sa.Double(), nullable=False),
        sa.Column("filled_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_live_fills")),
    )
    op.create_index("idx_live_fills_order", "live_fills", ["alpaca_order_id"])
    op.create_index("idx_live_fills_time", "live_fills", ["filled_at"])


def downgrade() -> None:
    """Drop the log."""
    op.drop_table("live_fills")
