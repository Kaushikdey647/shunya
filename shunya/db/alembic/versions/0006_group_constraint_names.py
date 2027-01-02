"""Rename ``sector_*`` constraint keys in stored configs: they apply to any group column.

Revision ID: 0006_group_constraint_names
Revises: 0005_execution_modes_scenarios
Create Date: 2026-12-31
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0006_group_constraint_names"
down_revision: str | Sequence[str] | None = "0005_execution_modes_scenarios"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_KEYS = (
    ("sector_gross_cap_fraction", "group_gross_cap_fraction"),
    ("sector_cap_mode", "group_gross_cap_mode"),
    ("sector_group_column", "group_column"),
)
_COLUMNS = (
    ("api_backtest_jobs", "request_payload"),
    ("api_backtest_jobs", "result_payload"),
    ("api_scenario_suites", "config"),
    ("live_strategy_versions", "constraints"),
)


def _rename(pairs: Sequence[tuple[str, str]]) -> None:
    for table, column in _COLUMNS:
        for old, new in pairs:
            op.execute(
                f"UPDATE {table} SET {column} = replace({column}::text, '\"{old}\":', '\"{new}\":')::jsonb "
                f"WHERE {column}::text LIKE '%\"{old}\":%'"
            )


def upgrade() -> None:
    """Rename the keys."""
    _rename(_KEYS)


def downgrade() -> None:
    """Restore the old keys."""
    _rename([(new, old) for old, new in _KEYS])
