"""Database URL resolution for SQLAlchemy / Alembic."""

from __future__ import annotations

import os


def database_url() -> str:
    """``DATABASE_URL`` or ``SHUNYA_DATABASE_URL`` as a SQLAlchemy URL using the psycopg (v3) driver."""
    url = os.environ.get("DATABASE_URL") or os.environ.get("SHUNYA_DATABASE_URL")
    if not url:
        raise ValueError(
            "Set DATABASE_URL or SHUNYA_DATABASE_URL (e.g. postgresql://postgres:postgres@localhost:5432/shunya)"
        )
    return sqlalchemy_url(url)


def sqlalchemy_url(url: str) -> str:
    """Rewrite ``postgres://`` / ``postgresql://`` DSNs to ``postgresql+psycopg://``."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url
