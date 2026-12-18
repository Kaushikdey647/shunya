"""``symbols`` upsert helper shared by the ingest and sync CLIs."""

from __future__ import annotations

from typing import Mapping, Sequence

from sqlalchemy import Connection, func
from sqlalchemy.dialects.postgresql import insert

from shunya.db.models import Symbol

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
    out: dict[str, int] = {}
    dn = display_names or {}
    for t in tickers:
        tick = str(t)
        nm = str(dn.get(tick) or "").strip()[:_NAME_MAX]
        stmt = insert(Symbol).values(ticker=tick, name=nm or None)
        # A no-op SET (ticker = excluded.ticker) makes RETURNING yield the existing row's id.
        set_ = {"ticker": stmt.excluded.ticker}
        if nm:
            set_["name"] = func.coalesce(func.nullif(stmt.excluded.name, ""), Symbol.name)
        out[tick] = int(
            conn.execute(
                stmt.on_conflict_do_update(index_elements=[Symbol.ticker], set_=set_).returning(Symbol.id)
            ).scalar_one()
        )
    return out
