"""Symbol reference queries for instrument search."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import case, or_, select

from shunya.db.engine import connect
from shunya.db.models import Symbol

_SEARCH_LIMIT = 25


@dataclass(frozen=True)
class InstrumentSearchRow:
    """One symbols-table hit for search."""

    ticker: str
    name: str | None
    mic: str | None


def search_symbol_rows(q: str, *, dsn: str | None = None) -> list[InstrumentSearchRow]:
    """
    ILIKE search on ``symbols.ticker`` / ``symbols.name``.

    Prefers rows with ``has_alpaca_data``. Empty ``q`` → empty list.
    Raises ``RuntimeError`` when the DSN is unset; other DB errors propagate.
    """
    query = q.strip()
    if not query:
        return []

    pattern, prefix = f"%{query}%", f"{query}%"
    stmt = (
        select(Symbol.ticker, Symbol.name, Symbol.mic)
        .where(or_(Symbol.ticker.ilike(pattern), Symbol.name.ilike(pattern)))
        .order_by(
            case((Symbol.has_alpaca_data, 0), else_=1),
            case((Symbol.ticker.ilike(prefix), 0), else_=1),
            Symbol.ticker,
        )
        .limit(_SEARCH_LIMIT)
    )
    with connect(dsn) as conn:
        rows = conn.execute(stmt).all()
    out: list[InstrumentSearchRow] = []
    for ticker, name, mic in rows:
        if not isinstance(ticker, str):
            continue
        out.append(
            InstrumentSearchRow(
                ticker=ticker,
                name=name if isinstance(name, str) else None,
                mic=mic if isinstance(mic, str) else None,
            )
        )
    return out
