"""Shared engine connection helpers for live store mixins."""

from __future__ import annotations

from typing import Any, Optional

from shunya.db.engine import connect, database_url


class LiveStoreBase:
    """One short transaction per call on the shared engine (daily cadence)."""

    def __init__(self, dsn: str | None = None) -> None:
        self._dsn = dsn or database_url()

    def _execute(self, stmt: Any, params: Any = None) -> list[Any]:
        """Run ``stmt`` in its own transaction; rows as mappings (empty for statements without rows)."""
        with connect(self._dsn) as conn:
            res = conn.execute(stmt, params)
            return list(res.mappings()) if res.returns_rows else []

    def _first(self, stmt: Any) -> Optional[Any]:
        """First row of ``stmt`` as a mapping, or ``None``."""
        rows = self._execute(stmt)
        return rows[0] if rows else None
