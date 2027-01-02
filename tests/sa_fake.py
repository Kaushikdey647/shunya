"""In-memory stand-ins for a SQLAlchemy ``Engine`` / ``Connection`` (no database).

Statements are compiled with the PostgreSQL dialect and recorded as ``(kind, sql, params)`` where
``kind`` is ``"many"`` for executemany (list of dicts) and ``"one"`` otherwise. ``rows`` maps an
SQL substring to the result rows of matching statements (first match wins); give rows as dicts
when the code reads them with ``.mappings()``.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any
from collections.abc import Iterator, Sequence

from sqlalchemy.dialects import postgresql

_DIALECT = postgresql.dialect()


class FakeResult:
    returns_rows = True

    def __init__(self, rows: Sequence[tuple | dict]) -> None:
        self._maps = [r for r in rows if isinstance(r, dict)]
        self._rows = [tuple(r.values()) if isinstance(r, dict) else tuple(r) for r in rows]
        self.rowcount = len(self._rows)

    def mappings(self) -> list[dict]:
        return list(self._maps)

    def __iter__(self) -> Iterator[tuple]:
        return iter(self._rows)

    def all(self) -> list[tuple]:
        return list(self._rows)

    def one(self) -> tuple:
        return self._rows[0]

    def first(self) -> tuple | None:
        return self._rows[0] if self._rows else None

    def scalar(self) -> Any:
        return self._rows[0][0] if self._rows else None

    def scalar_one(self) -> Any:
        return self._rows[0][0]

    def scalars(self) -> FakeScalars:
        return FakeScalars([r[0] for r in self._rows])


class FakeScalars(list):
    def all(self) -> list[Any]:
        return list(self)

    def first(self) -> Any:
        return self[0] if self else None


class FakeConnection:
    def __init__(self, rows: dict[str, list[tuple]] | None = None, log: list | None = None) -> None:
        self.rows = rows or {}
        self.log: list[tuple[str, str, Any]] = [] if log is None else log

    def execute(self, stmt: Any, params: Any = None) -> FakeResult:
        compiled = stmt.compile(dialect=_DIALECT)
        sql = " ".join(str(compiled).split())
        if isinstance(params, list):
            self.log.append(("many", sql, params))
        else:
            self.log.append(("one", sql, {**compiled.params, **(params or {})}))
        return FakeResult(next((v for k, v in self.rows.items() if k in sql), []))

    def scalar(self, stmt: Any, params: Any = None) -> Any:
        return self.execute(stmt, params).scalar()

    def scalars(self, stmt: Any, params: Any = None) -> FakeScalars:
        return self.execute(stmt, params).scalars()

    def calls(self, prefix: str) -> list[tuple[str, str, Any]]:
        return [e for e in self.log if e[1].startswith(prefix)]


class FakeEngine(FakeConnection):
    """Each ``begin()`` is one transaction on the shared log; ``commits`` counts them."""

    def __init__(self, rows: dict[str, list[tuple]] | None = None) -> None:
        super().__init__(rows)
        self.commits = 0

    @contextmanager
    def begin(self) -> Iterator[FakeConnection]:
        yield self
        self.commits += 1

    connect = begin
