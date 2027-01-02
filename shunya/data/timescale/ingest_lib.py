"""``symbols`` upsert helper shared by the ingest and sync CLIs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sqlalchemy import Connection, func
from sqlalchemy.dialects.postgresql import insert

from shunya.db.models import Symbol

_BATCH = 5000
_NAME_MAX = 2048


def ensure_symbols(
    conn: Connection,
    tickers: Sequence[str],
    *,
    display_names: Mapping[str, str | None] | None = None,
) -> dict[str, int]:
    """Upsert tickers into ``symbols``; return mapping ``ticker -> symbol_id``.

    When ``display_names`` is set, non-empty values update ``symbols.name`` on insert/conflict.
    """
    names = {str(k): str(v or "").strip()[:_NAME_MAX] or None for k, v in (display_names or {}).items()}
    out: dict[str, int] = {}
    rows = [{"ticker": t, "name": names.get(t)} for t in dict.fromkeys(map(str, tickers))]
    for k in range(0, len(rows), _BATCH):
        stmt = insert(Symbol).values(rows[k : k + _BATCH])
        # Setting the name (or keeping it) makes RETURNING yield the ids of existing rows too.
        stmt = stmt.on_conflict_do_update(
            index_elements=[Symbol.ticker], set_={"name": func.coalesce(stmt.excluded.name, Symbol.name)}
        )
        out.update({t: int(i) for t, i in conn.execute(stmt.returning(Symbol.ticker, Symbol.id)).all()})
    return out
