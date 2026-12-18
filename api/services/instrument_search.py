"""Instrument search over the local ``symbols`` table (Alpaca/SEC reference)."""

from __future__ import annotations

import logging

from sqlalchemy import case, or_, select

from api.schemas import InstrumentSearchQuote, InstrumentSearchResponse
from api.services.market_symbols import SYMBOL_RE
from shunya.db.engine import connect
from shunya.db.models import Symbol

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
    try:
        with connect(dsn) as conn:
            rows = conn.execute(stmt).all()
    except RuntimeError:
        _log.warning("instrument search: database not configured")
        return InstrumentSearchResponse(quotes=[], news=[], nav_links=[])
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
