"""Add live_strategy_versions.constraints (FinBT ConstraintsConfig JSON).

Revision ID: 0003_live_strategy_constraints
Revises: 0002_drop_non_us_equity_indexes
Create Date: 2026-12-18
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_live_strategy_constraints"
down_revision: Union[str, Sequence[str], None] = "0002_drop_non_us_equity_indexes"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add ``constraints`` JSONB (FinBT ``ConstraintsConfig``) on strategy versions."""
    op.add_column(
        "live_strategy_versions",
        sa.Column(
            "constraints",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
    )


def downgrade() -> None:
    """Drop ``constraints`` from strategy versions."""
    op.drop_column("live_strategy_versions", "constraints")
