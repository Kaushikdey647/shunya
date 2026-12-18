"""Timescale queries for index constituents and OHLCV sanity checks."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy import BigInteger, and_, func, select

from shunya.data.market_data.settings import market_data_settings
from shunya.db.engine import connect
from shunya.db.models import AlpacaBarDaily as B, EquityIndex, Symbol, SymbolIndexMembership as IM
from shunya.enums import Feed


def index_exists(index_code: str) -> bool:
    """Return whether ``equity_indexes`` contains the normalized index code."""
    code = index_code.strip().upper()
    with connect() as conn:
        return conn.scalar(select(EquityIndex.code).where(EquityIndex.code == code)) is not None


def constituent_tickers(index_code: str) -> list[str]:
    """List member tickers from ``symbol_index_membership`` ordered by ticker."""
    code = index_code.strip().upper()
    stmt = select(Symbol.ticker).join(IM, IM.symbol_id == Symbol.id).where(IM.index_code == code).order_by(Symbol.ticker)
    with connect() as conn:
        return [str(t) for t in conn.scalars(stmt)]


def list_indices_for_api() -> list[dict[str, Any]]:
    """Rows for GET /indices: every ``equity_indexes`` code with its member count."""
    member_count = (
        select(func.count()).select_from(IM).where(IM.index_code == EquityIndex.code).scalar_subquery()
    )
    stmt = select(EquityIndex.code, EquityIndex.display_name, member_count.label("member_count")).order_by(
        EquityIndex.display_name
    )
    with connect() as conn:
        return [dict(r) for r in conn.execute(stmt).mappings()]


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
    d0 = pd.Timestamp(start_date).date()
    d1 = pd.Timestamp(end_date).date()
    if d1 <= d0:
        raise ValueError("end_date must be after start_date")

    valid_bar = and_(
        B.open.is_not(None),
        B.high.is_not(None),
        B.low.is_not(None),
        B.close.is_not(None),
        B.volume.is_not(None),
        B.volume >= 0,
    )
    stmt = (
        select(Symbol.ticker, func.count(B.session_date).filter(valid_bar).cast(BigInteger))
        .outerjoin(B, and_(B.symbol_id == Symbol.id, B.feed == feed, B.session_date >= d0, B.session_date < d1))
        .where(Symbol.ticker.in_(list(tickers)))
        .group_by(Symbol.ticker)
    )
    out: dict[str, int] = {str(t): 0 for t in tickers}
    with connect() as conn:
        for ticker, n in conn.execute(stmt):
            out[str(ticker)] = int(n)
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
