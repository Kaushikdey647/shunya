"""Instrument search over the local ``symbols`` table (Alpaca/SEC reference)."""

from __future__ import annotations

import logging
from typing import Any

from api.schemas.models import InstrumentSearchQuote, InstrumentSearchResponse
from api.services.market_symbols import SYMBOL_RE

_log = logging.getLogger(__name__)

_SEARCH_LIMIT = 25


def search_instruments_from_db(q: str, *, dsn: str | None = None) -> InstrumentSearchResponse:
    """
    ILIKE search on ``symbols.ticker`` / ``symbols.name``.

    Prefers rows with ``has_alpaca_data``. Returns quotes only (empty news/nav).
    """
    query = q.strip()
    if not query:
        return InstrumentSearchResponse(quotes=[], news=[], nav_links=[])

    if dsn is None:
        from shunya.data.timescale.dbutil import get_database_url

        try:
            dsn = get_database_url()
        except ValueError:
            _log.warning("instrument search: database not configured")
            return InstrumentSearchResponse(quotes=[], news=[], nav_links=[])

    pattern = f"%{query}%"
    sql = """
        SELECT ticker, name, exchange
        FROM symbols
        WHERE ticker ILIKE %s OR name ILIKE %s
        ORDER BY
            CASE WHEN has_alpaca_data THEN 0 ELSE 1 END,
            CASE WHEN ticker ILIKE %s THEN 0 ELSE 1 END,
            ticker
        LIMIT %s
    """
    prefix = f"{query}%"
    rows: list[tuple[Any, ...]] = []
    try:
        import psycopg

        with psycopg.connect(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (pattern, pattern, prefix, _SEARCH_LIMIT))
                rows = list(cur.fetchall())
    except Exception as exc:  # noqa: BLE001
        _log.warning("instrument search query failed: %s", exc)
        return InstrumentSearchResponse(quotes=[], news=[], nav_links=[])

    quotes: list[InstrumentSearchQuote] = []
    seen: set[str] = set()
    for ticker, name, exchange in rows:
        if not isinstance(ticker, str):
            continue
        sym = ticker.strip().upper()
        if not SYMBOL_RE.match(sym) or sym in seen:
            continue
        seen.add(sym)
        quotes.append(
            InstrumentSearchQuote(
                symbol=sym,
                shortname=name if isinstance(name, str) else None,
                longname=name if isinstance(name, str) else None,
                exchange=exchange if isinstance(exchange, str) else None,
                quote_type=None,
            )
        )
    return InstrumentSearchResponse(quotes=quotes, news=[], nav_links=[])
