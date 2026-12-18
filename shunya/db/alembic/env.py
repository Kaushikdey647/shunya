"""Alembic environment: target metadata is :data:`shunya.db.models.Base.metadata`.

The URL comes from ``config.attributes["url"]`` (set by :func:`shunya.db.migrate.upgrade`), then
``sqlalchemy.url`` in the ini, then :func:`shunya.db.engine.database_url`.
"""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from shunya.db.engine import database_url, sqlalchemy_url
from shunya.db.migrate import include_object
from shunya.db.models import Base

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata

def _url() -> str:
    url = config.attributes.get("url") or config.get_main_option("sqlalchemy.url")
    return sqlalchemy_url(url) if url else database_url()


def run_migrations_offline() -> None:
    """Emit SQL to stdout (``alembic upgrade head --sql``)."""
    context.configure(
        url=_url(),
        target_metadata=target_metadata,
        include_object=include_object,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Apply migrations over a live connection."""
    connectable = create_engine(_url(), poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata, include_object=include_object)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
