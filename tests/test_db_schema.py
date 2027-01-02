"""Offline checks of the Alembic baseline (``alembic upgrade head --sql``; no database needed)."""

from __future__ import annotations

import io

import pytest
from alembic import command
from alembic.script import ScriptDirectory

from shunya.db.migrate import alembic_config
from shunya.db.models import Base


@pytest.fixture(scope="module")
def baseline_sql() -> str:
    cfg = alembic_config("postgresql://offline@localhost/offline")
    cfg.output_buffer = io.StringIO()
    command.upgrade(cfg, "head", sql=True)
    return cfg.output_buffer.getvalue()


def test_alembic_revision_chain() -> None:
    script = ScriptDirectory.from_config(alembic_config())
    assert [r.revision for r in script.walk_revisions()] == [
        "0009_live_fills",
        "0008_ingest_marker",
        "0007_algorithm_files",
        "0006_group_constraint_names",
        "0005_execution_modes_scenarios",
        "0004_nullable_backtest_results",
        "0003_live_strategy_constraints",
        "0002_drop_non_us_equity_indexes",
        "0001_baseline",
    ]


def test_baseline_creates_every_model_table(baseline_sql: str) -> None:
    for table in Base.metadata.sorted_tables:
        if table.info.get("is_view"):
            assert f"CREATE VIEW {table.name} AS" in baseline_sql
        else:
            assert f"CREATE TABLE {table.name} (" in baseline_sql, table.name


def test_backtest_results_are_nullable(baseline_sql: str) -> None:
    """A queued job has no result yet; NOT NULL here made every ``POST /backtests`` fail."""
    for column in ("result_payload", "result_summary"):
        assert Base.metadata.tables["api_backtest_jobs"].c[column].nullable
        assert f"ALTER TABLE api_backtest_jobs ALTER COLUMN {column} DROP NOT NULL" in baseline_sql


def test_baseline_timescale_objects_and_seeds(baseline_sql: str) -> None:
    assert "CREATE EXTENSION IF NOT EXISTS timescaledb" in baseline_sql
    assert "create_hypertable('alpaca_bars_daily', 'session_date'" in baseline_sql
    assert "CREATE FUNCTION refresh_symbol_data_coverage" in baseline_sql
    # Fresh installs seed 5 US indexes; 0002 deletes any legacy non-US rows.
    assert baseline_sql.count("INSERT INTO equity_indexes") == 5
    assert "DELETE FROM equity_indexes WHERE code IN" in baseline_sql
    for seed in ("INSERT INTO api_runtime_config", "INSERT INTO live_control", "INSERT INTO live_heartbeat"):
        assert seed in baseline_sql
    assert "('SP100', 'S&P 100; members copied" in baseline_sql
