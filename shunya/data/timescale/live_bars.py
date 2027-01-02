"""Bars for a live order cycle: top up the database once, then read it exactly as a backtest does."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any
from collections.abc import Sequence

from sqlalchemy import Engine

from shunya.enums import BarDataset, ExecutionMode, Feed

from . import alpaca_ingest as ai
from .alpaca_provider import TimescaleAlpacaProvider
from .ingest_lib import ensure_symbols

_log = logging.getLogger(__name__)
# Re-read this many days of actions so dividends and splits announced since the last ingest are applied.
_ACTION_DAYS = 7


def _missing_range(engine: Engine, tickers: Sequence[str], start: date, end: date, **kw: Any) -> tuple[date, date, list[str]] | None:
    """Smallest range that covers every gap, and the tickers that have one."""
    with engine.connect() as conn:
        gaps = ai.missing_coverage(conn, tickers, start, end, **kw)
    if not gaps:
        return None
    return min(lo for g in gaps.values() for lo, _ in g), max(hi for g in gaps.values() for _, hi in g), sorted(gaps)


def ensure_history(  # noqa: PLR0913
    engine: Engine,
    clients: tuple[Any, Any, Any],
    tickers: Sequence[str],
    start: date,
    end: date,
    mode: ExecutionMode,
    *,
    now: datetime | None = None,
    feed: Feed = Feed.SIP,
) -> None:
    """Download the closed sessions of ``[start, end]`` that are not stored yet (idempotent).

    Pre-close bars take seconds per session, so ``close``-mode history has to be loaded before the submit window.
    """
    trading, data, corp = clients
    log = _log.info
    with engine.begin() as conn:
        ai.sync_calendar(conn, trading, end - timedelta(days=10), end)
        ids = ensure_symbols(conn, list(tickers))
    gap = _missing_range(engine, tickers, start, end, feed=feed, now=now)
    if gap:
        log("live bars: daily %s..%s for %d symbols", *gap[:2], len(gap[2]))
        ai.run_ingest(
            engine, trading, data, corp, gap[0], gap[1], tickers=gap[2], feed=feed,
            corporate_actions=False, now=now, log=log,
        )
    if mode is ExecutionMode.CLOSE:
        gap = _missing_range(engine, tickers, start, end, feed=feed, dataset=BarDataset.PRECLOSE, now=now)
        if gap:
            log("live bars: pre-close %s..%s for %d symbols", *gap[:2], len(gap[2]))
            ai.ingest_preclose_bars(engine, data, {t: ids[t] for t in gap[2]}, gap[0], gap[1], feed=feed, now=now, log=log)


def ensure_live_bars(  # noqa: PLR0913
    engine: Engine,
    clients: tuple[Any, Any, Any],
    tickers: Sequence[str],
    signal_date: date,
    lookback_days: int,
    mode: ExecutionMode,
    *,
    now: datetime | None = None,
    feed: Feed = Feed.SIP,
) -> None:
    """Everything a signal on ``signal_date`` needs: missing history, corporate actions, today's pre-close bar.

    ``open`` needs daily bars through ``signal_date``. ``close`` needs pre-close bars through ``signal_date``
    and the daily bars before it, which carry the auction prices and the closes behind dividend factors.
    """
    _, data, corp = clients
    close = mode is ExecutionMode.CLOSE
    # In close mode today's session is still open: history ends yesterday and today is always fetched.
    end = signal_date - timedelta(days=1) if close else signal_date
    ensure_history(engine, clients, tickers, signal_date - timedelta(days=lookback_days), end, mode, now=now, feed=feed)
    if close:
        with engine.begin() as conn:
            ai.sync_calendar(conn, clients[0], signal_date, signal_date)
            ids = ensure_symbols(conn, list(tickers))
        ai.ingest_preclose_bars(engine, data, ids, signal_date, signal_date, feed=feed, now=now, log=_log.info)
    ai.ingest_corporate_actions(
        engine, corp, signal_date - timedelta(days=_ACTION_DAYS), signal_date, feed=feed, symbols=list(tickers), log=_log.info
    )


def live_provider(mode: ExecutionMode, *, feed: Feed = Feed.SIP) -> TimescaleAlpacaProvider:
    """The provider backtests use, so a live signal is computed from the same rows and adjustments."""
    return TimescaleAlpacaProvider(feed=feed, execution_mode=mode)


__all__ = ["ensure_history", "ensure_live_bars", "live_provider"]
