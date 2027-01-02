"""Execution modes (open / close), pre-close bars, scenario suites, factors table, job snapshots.

Revision ID: 0005_execution_modes_scenarios
Revises: 0004_nullable_backtest_results
Create Date: 2026-12-31
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005_execution_modes_scenarios"
down_revision: str | Sequence[str] | None = "0004_nullable_backtest_results"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NOW = sa.text("now()")
_DATASET = "dataset IN ('daily', 'preclose')"


def _dataset_col() -> sa.Column:
    return sa.Column("dataset", sa.Text(), server_default=sa.text("'daily'"), nullable=False)


def upgrade() -> None:
    """Create the new tables and columns; existing runs become ``open``, windows and jobs ``daily``."""
    op.create_table(
        "alpaca_bars_preclose",
        sa.Column("symbol_id", sa.BigInteger(), sa.ForeignKey("symbols.id", ondelete="CASCADE"), nullable=False),
        sa.Column("session_date", sa.Date(), nullable=False),
        sa.Column("feed", sa.Text(), nullable=False),
        *(sa.Column(c, sa.Double()) for c in ("open", "high", "low", "close", "volume", "vwap")),
        sa.Column("trade_count", sa.BigInteger()),
        sa.Column("ingested_at", sa.DateTime(timezone=True), server_default=_NOW, nullable=False),
        sa.PrimaryKeyConstraint("symbol_id", "session_date", "feed"),
    )
    op.create_index(
        "idx_alpaca_bars_preclose_feed_date", "alpaca_bars_preclose", ["feed", sa.literal_column("session_date DESC")]
    )
    op.create_table(
        "ff_factors_daily",
        sa.Column("session_date", sa.Date(), nullable=False),
        *(sa.Column(c, sa.Double(), nullable=False) for c in ("mkt_rf", "smb", "hml", "rf")),
        sa.PrimaryKeyConstraint("session_date"),
    )
    op.create_table(
        "api_scenario_suites",
        sa.Column("id", postgresql.UUID(as_uuid=True), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("alpha_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("api_alphas.id", ondelete="CASCADE"), nullable=False),
        sa.Column("tier", sa.Text(), nullable=False),
        sa.Column("config", postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("feasibility", postgresql.JSONB(), server_default=sa.text("'[]'::jsonb"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=_NOW, nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "idx_api_scenario_suites_alpha", "api_scenario_suites", ["alpha_id", sa.literal_column("created_at DESC")]
    )

    op.add_column("api_backtest_jobs", sa.Column("alpha_snapshot", postgresql.JSONB(), nullable=True))
    op.add_column("api_backtest_jobs", sa.Column("suite_id", postgresql.UUID(as_uuid=True), nullable=True))
    op.add_column("api_backtest_jobs", sa.Column("scenario_key", sa.Text(), nullable=True))
    op.create_foreign_key(
        None, "api_backtest_jobs", "api_scenario_suites", ["suite_id"], ["id"], ondelete="CASCADE"
    )
    op.create_index("idx_api_backtest_jobs_suite", "api_backtest_jobs", ["suite_id"])

    op.add_column("api_ingest_jobs", _dataset_col())
    op.create_check_constraint("dataset", "api_ingest_jobs", _DATASET)
    op.add_column("bar_ingest_windows", _dataset_col())
    op.create_check_constraint("dataset", "bar_ingest_windows", _DATASET)
    op.drop_constraint("pk_bar_ingest_windows", "bar_ingest_windows", type_="primary")
    op.create_primary_key(None, "bar_ingest_windows", ["symbol_id", "feed", "start_date", "end_date", "dataset"])

    op.add_column("live_runs", sa.Column("mode", sa.Text(), server_default=sa.text("'open'"), nullable=False))
    op.create_check_constraint("mode", "live_runs", "mode IN ('open', 'close')")
    op.drop_constraint("uq_live_runs_book_id_session_date", "live_runs", type_="unique")
    op.create_unique_constraint(None, "live_runs", ["book_id", "session_date", "mode"])
    op.add_column("live_orders", sa.Column("signal_price", sa.Double(), nullable=True))


def downgrade() -> None:
    """Drop everything added here; ``close`` runs and ``preclose`` windows are deleted."""
    op.drop_column("live_orders", "signal_price")
    op.execute("DELETE FROM live_runs WHERE mode <> 'open'")
    op.drop_constraint("uq_live_runs_book_id_session_date_mode", "live_runs", type_="unique")
    op.create_unique_constraint(None, "live_runs", ["book_id", "session_date"])
    op.drop_column("live_runs", "mode")
    op.execute("DELETE FROM bar_ingest_windows WHERE dataset <> 'daily'")
    op.drop_constraint("pk_bar_ingest_windows", "bar_ingest_windows", type_="primary")
    op.create_primary_key(None, "bar_ingest_windows", ["symbol_id", "feed", "start_date", "end_date"])
    op.drop_column("bar_ingest_windows", "dataset")
    op.drop_column("api_ingest_jobs", "dataset")
    op.drop_index("idx_api_backtest_jobs_suite", "api_backtest_jobs")
    for column in ("scenario_key", "suite_id", "alpha_snapshot"):
        op.drop_column("api_backtest_jobs", column)
    for table in ("api_scenario_suites", "ff_factors_daily", "alpaca_bars_preclose"):
        op.drop_table(table)
