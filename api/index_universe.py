"""Timescale queries for index constituents and OHLCV sanity checks."""

from __future__ import annotations

from typing import Any

import pandas as pd
from psycopg.rows import dict_row

from api.db import resolve_database_url
from shunya.data.market_data.settings import market_data_settings
from shunya.enums import Feed


def index_exists(index_code: str) -> bool:
    """Return whether ``equity_indexes`` contains the normalized index code."""
    import psycopg

    code = index_code.strip().upper()
    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM equity_indexes WHERE code = %s LIMIT 1",
                (code,),
            )
            return cur.fetchone() is not None


def constituent_tickers(index_code: str) -> list[str]:
    """List member tickers from ``symbol_index_membership`` ordered by ticker."""
    code = index_code.strip().upper()
    import psycopg

    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT s.ticker
                FROM symbol_index_membership m
                JOIN symbols s ON s.id = m.symbol_id
                WHERE m.index_code = %s
                ORDER BY s.ticker
                """,
                (code,),
            )
            rows = cur.fetchall()
    return [str(r[0]) for r in rows]


def list_indices_for_api() -> list[dict[str, Any]]:
    """Rows for GET /indices: every ``equity_indexes`` code with its member count."""
    import psycopg

    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT e.code, e.display_name,
                       (SELECT COUNT(*)::int FROM symbol_index_membership m
                        WHERE m.index_code = e.code) AS member_count
                FROM equity_indexes e
                ORDER BY e.display_name
                """
            )
            return [dict(r) for r in cur.fetchall()]


def ohlcv_bar_counts_in_window(
    tickers: list[str],
    *,
    start_date: str,
    end_date: str,
    feed: Feed | None = None,
) -> dict[str, int]:
    """Return ``ticker -> valid daily bar count`` in ``alpaca_bars_daily`` for ``[start_date, end_date)``.

    ``0`` if the symbol or its bars are missing. ``feed`` defaults to
    :attr:`MarketDataSettings.stored_feed <shunya.data.market_data.settings.MarketDataSettings>`.
    """
    feed = feed or market_data_settings().stored_feed
    if not tickers:
        return {}
    import psycopg

    d0 = pd.Timestamp(start_date).date()
    d1 = pd.Timestamp(end_date).date()
    if d1 <= d0:
        raise ValueError("end_date must be after start_date")

    out: dict[str, int] = {str(t): 0 for t in tickers}
    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT s.ticker,
                       COUNT(b.session_date) FILTER (
                         WHERE b.open IS NOT NULL
                           AND b.high IS NOT NULL
                           AND b.low IS NOT NULL
                           AND b.close IS NOT NULL
                           AND b.volume IS NOT NULL
                           AND b.volume >= 0
                       )::bigint AS n
                FROM symbols s
                LEFT JOIN alpaca_bars_daily b ON b.symbol_id = s.id
                  AND b.feed = %s
                  AND b.session_date >= %s
                  AND b.session_date < %s
                WHERE s.ticker = ANY(%s)
                GROUP BY s.ticker
                """,
                (feed, d0, d1, list(tickers)),
            )
            for r in cur.fetchall():
                out[str(r[0])] = int(r[1])
    return out


def tickers_with_ohlcv_in_window(
    tickers: list[str],
    *,
    start_date: str,
    end_date: str,
    feed: Feed | None = None,
) -> list[str]:
    """Constituents that have at least one daily bar in the window (stable sort)."""
    counts = ohlcv_bar_counts_in_window(tickers, start_date=start_date, end_date=end_date, feed=feed)
    return sorted(t for t in tickers if counts.get(str(t), 0) >= 1)


def validate_ohlcv_window(
    tickers: list[str],
    *,
    start_date: str,
    end_date: str,
    feed: Feed | None = None,
) -> None:
    """
    Ensure each ticker has at least one daily bar in [start, end).

    Raises ValueError with a short message if any ticker is missing data.
    """
    if not tickers:
        raise ValueError("empty ticker list for OHLCV validation")
    feed = feed or market_data_settings().stored_feed

    rows = ohlcv_bar_counts_in_window(tickers, start_date=start_date, end_date=end_date, feed=feed)
    missing = [t for t in tickers if rows.get(t, 0) < 1]
    if missing:
        sample = ", ".join(missing[:8])
        more = f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""
        raise ValueError(
            f"No daily bars in range for {len(missing)} ticker(s) (feed={feed!r}): {sample}{more}"
        )
