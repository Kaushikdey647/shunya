"""Drop ``api_alphas.default_universe_id``: algorithms are files that name their own universe.

Revision ID: 0007_algorithm_files
Revises: 0006_group_constraint_names
Create Date: 2026-12-31
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007_algorithm_files"
down_revision: str | Sequence[str] | None = "0006_group_constraint_names"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Drop the column with its index and foreign key."""
    op.drop_index("idx_api_alphas_default_universe", table_name="api_alphas")
    op.drop_column("api_alphas", "default_universe_id")


def downgrade() -> None:
    """Restore the empty column."""
    op.add_column("api_alphas", sa.Column("default_universe_id", sa.UUID(), nullable=True))
    op.create_foreign_key(
        op.f("fk_api_alphas_default_universe_id"),
        "api_alphas",
        "api_universes",
        ["default_universe_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        "idx_api_alphas_default_universe",
        "api_alphas",
        ["default_universe_id"],
        postgresql_where=sa.text("default_universe_id IS NOT NULL"),
    )
