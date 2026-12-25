"""SQL loads for the data coverage dashboard (no bucketing / risk compute)."""

from __future__ import annotations

from datetime import date
from typing import Any

from sqlalchemy import BigInteger, Connection, func, select

from shunya.db.models import AlpacaBarDaily as B, Symbol, symbol_reference as R
from shunya.enums import Feed


def feed_bar_date_range(conn: Connection, feed: Feed) -> tuple[date | None, date | None]:
    """Min/max ``session_date`` for ``feed`` across all symbols."""
    return conn.execute(
        select(func.min(B.session_date), func.max(B.session_date)).where(B.feed == feed)
    ).one()


def symbol_bar_stats(conn: Connection, feed: Feed) -> list[Any]:
    """Per-ticker ``(ticker, first_session, last_session, bar_count)`` ordered by ticker."""
    return list(
        conn.execute(
            select(Symbol.ticker, func.min(B.session_date), func.max(B.session_date), func.count().cast(BigInteger))
            .join(Symbol, Symbol.id == B.symbol_id)
            .where(B.feed == feed)
            .group_by(Symbol.id, Symbol.ticker)
            .order_by(Symbol.ticker.asc())
        ).all()
    )


def presence_bucket_rows(conn: Connection, feed: Feed, tickers: list[str], gran: str) -> list[Any]:
    """Distinct ``(ticker, date_trunc(gran, session_date))`` presence rows."""
    return list(
        conn.execute(
            select(Symbol.ticker, func.date_trunc(gran, B.session_date))
            .distinct()
            .join(Symbol, Symbol.id == B.symbol_id)
            .where(B.feed == feed, Symbol.ticker.in_(tickers))
        ).all()
    )


def classification_labels(conn: Connection, tickers: list[str]) -> list[Any]:
    """``(sector, industry)`` labels for ``tickers`` (coalesced to Unknown)."""
    return list(
        conn.execute(
            select(func.coalesce(R.c.sector, "Unknown"), func.coalesce(R.c.industry, "Unknown")).where(
                R.c.ticker.in_(tickers)
            )
        ).all()
    )
