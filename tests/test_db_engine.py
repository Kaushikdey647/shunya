"""``shunya.db.engine``: URL resolution and engine caching (no database needed)."""

from __future__ import annotations

import pytest

from shunya.db.engine import database_url, get_engine, sqlalchemy_url


def test_database_url_order_and_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SHUNYA_DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError):
        database_url()
    monkeypatch.setenv("SHUNYA_DATABASE_URL", "postgresql://b/b")
    assert database_url() == "postgresql://b/b"
    monkeypatch.setenv("DATABASE_URL", "postgresql://a/a")
    assert database_url() == "postgresql://a/a"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("postgresql://u@h/d", "postgresql+psycopg://u@h/d"),
        ("postgres://u@h/d", "postgresql+psycopg://u@h/d"),
        ("postgresql+psycopg://u@h/d", "postgresql+psycopg://u@h/d"),
    ],
)
def test_sqlalchemy_url(raw: str, expected: str) -> None:
    assert sqlalchemy_url(raw) == expected


def test_get_engine_is_cached_per_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u@localhost:1/x")
    engine = get_engine()
    assert engine is get_engine("postgres://u@localhost:1/x")
    assert engine.url.drivername == "postgresql+psycopg"
    assert get_engine("postgresql://u@localhost:1/y") is not engine
