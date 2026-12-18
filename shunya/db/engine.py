"""The single database URL resolver and SQLAlchemy engine for Shunya (API, data layer, live runner)."""

from __future__ import annotations

import os
from contextlib import contextmanager
from functools import lru_cache
from typing import Iterator

from sqlalchemy import Connection, Engine, create_engine
from sqlalchemy.orm import Session


def database_url() -> str:
    """``DATABASE_URL`` or ``SHUNYA_DATABASE_URL`` as given; raise ``RuntimeError`` when neither is set."""
    url = os.environ.get("DATABASE_URL") or os.environ.get("SHUNYA_DATABASE_URL")
    if not url:
        raise RuntimeError(
            "Set DATABASE_URL or SHUNYA_DATABASE_URL (e.g. postgresql://postgres:postgres@localhost:5432/shunya)"
        )
    return url


def sqlalchemy_url(url: str) -> str:
    """Rewrite ``postgres://`` / ``postgresql://`` DSNs to ``postgresql+psycopg://``."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url


@lru_cache(maxsize=None)
def _engine(url: str) -> Engine:
    try:
        return create_engine(url, pool_pre_ping=True)
    except ModuleNotFoundError as exc:
        raise ImportError("Install the timescale extra: pip install 'shunya-py[timescale]'") from exc


def get_engine(url: str | None = None) -> Engine:
    """Process-wide engine for ``url`` (default :func:`database_url`); one pool per distinct URL."""
    return _engine(sqlalchemy_url(url or database_url()))


@contextmanager
def connect(url: str | None = None) -> Iterator[Connection]:
    """Connection in a transaction: commits on clean exit, rolls back on error."""
    with get_engine(url).begin() as conn:
        yield conn


@contextmanager
def session_scope(url: str | None = None) -> Iterator[Session]:
    """ORM session in a transaction: commits on clean exit, rolls back on error."""
    with Session(get_engine(url)) as session, session.begin():
        yield session
