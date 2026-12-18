"""Apply Alembic migrations programmatically (used by ``shunya-timescale migrate`` and the live API)."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config

SCRIPT_LOCATION = Path(__file__).resolve().parent / "alembic"

# Created by create_hypertable, not by the models.
_TIMESCALE_INDEXES = {"alpaca_bars_daily_session_date_idx"}


def include_object(obj, name, type_, reflected, compare_to) -> bool:
    """Autogenerate filter: skip views (written by hand in revisions) and Timescale-generated indexes."""
    if type_ == "table" and obj.info.get("is_view"):
        return False
    return not (type_ == "index" and name in _TIMESCALE_INDEXES)


def alembic_config(url: str | None = None) -> Config:
    """Alembic config pointing at the packaged scripts; ``url`` overrides ``DATABASE_URL``."""
    cfg = Config()
    cfg.set_main_option("script_location", str(SCRIPT_LOCATION))
    if url:
        cfg.attributes["url"] = url
    return cfg


def upgrade(url: str | None = None, revision: str = "head") -> None:
    """Upgrade the database at ``url`` (default :func:`shunya.db.engine.database_url`) to ``revision``."""
    command.upgrade(alembic_config(url), revision)
