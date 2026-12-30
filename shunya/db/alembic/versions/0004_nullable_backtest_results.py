"""Allow NULL ``result_payload`` / ``result_summary`` on queued, running and failed backtest jobs.

Revision ID: 0004_nullable_backtest_results
Revises: 0003_live_strategy_constraints
Create Date: 2026-12-30
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0004_nullable_backtest_results"
down_revision: str | Sequence[str] | None = "0003_live_strategy_constraints"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COLUMNS = ("result_payload", "result_summary")


def upgrade() -> None:
    """Drop NOT NULL: a job has no result until it succeeds."""
    for column in _COLUMNS:
        op.alter_column("api_backtest_jobs", column, nullable=True)


def downgrade() -> None:
    """Restore NOT NULL, storing ``{}`` for jobs without a result."""
    for column in _COLUMNS:
        op.execute(f"UPDATE api_backtest_jobs SET {column} = '{{}}'::jsonb WHERE {column} IS NULL")
        op.alter_column("api_backtest_jobs", column, nullable=False)
