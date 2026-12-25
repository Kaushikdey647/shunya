"""Instrument search: shape DB rows into API DTOs."""

from __future__ import annotations

import logging

from api.repositories.instruments import search_symbol_rows
from api.schemas import InstrumentSearchQuote, InstrumentSearchResponse
from api.services.market_symbols import SYMBOL_RE

_log = logging.getLogger(__name__)


def search_instruments_from_db(q: str, *, dsn: str | None = None) -> InstrumentSearchResponse:
    """
    ILIKE search on ``symbols.ticker`` / ``symbols.name``.

    Prefers rows with ``has_alpaca_data``. Returns quotes only (empty news/nav).
    """
    try:
        rows = search_symbol_rows(q, dsn=dsn)
    except RuntimeError:
        _log.warning("instrument search: database not configured")
        return InstrumentSearchResponse(quotes=[], news=[], nav_links=[])
    except Exception as exc:  # noqa: BLE001 — per-request isolation; empty quotes to the client
        _log.warning("instrument search query failed: %s", exc)
        return InstrumentSearchResponse(quotes=[], news=[], nav_links=[])

    quotes: list[InstrumentSearchQuote] = []
    seen: set[str] = set()
    for row in rows:
        sym = row.ticker.strip().upper()
        if not SYMBOL_RE.match(sym) or sym in seen:
            continue
        seen.add(sym)
        quotes.append(
            InstrumentSearchQuote(
                symbol=sym,
                shortname=row.name,
                longname=row.name,
                exchange=row.mic,
                quote_type=None,
            )
        )
    return InstrumentSearchResponse(quotes=quotes, news=[], nav_links=[])
