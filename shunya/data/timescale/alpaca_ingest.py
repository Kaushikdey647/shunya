"""Alpaca daily-bar ingest orchestration (``shunya-timescale ingest-bars`` / ``update-daily``).

Split layout:
- :mod:`.alpaca_fetch` — Alpaca REST only (bars, calendar, inactive assets, corporate actions)
- :mod:`.alpaca_write` — Timescale upserts / coverage / symbol selection
- this module — ``ingest_bars``, ``ingest_corporate_actions``, ``update_daily``, ``run_ingest``

Public names stay importable from here for CLI, API and tests.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from sqlalchemy import Engine

from shunya.enums import Feed

from .alpaca_fetch import (
    ACTION_COLUMNS,
    BAR_CHUNK,
    CA_WINDOW_DAYS,
    NY,
    SIP_DELAY,
    SIP_HISTORY_START,
    BarRow,
    alpaca_clients,
    alpaca_inactive_assets,
    bar_request_bounds,
    fetch_corporate_actions,
    fetch_daily_bars,
    flatten_actions,
    session_date_of,
)
from .alpaca_write import (
    add_inactive_assets,
    closed_session_dates,
    last_closed_date,
    last_closed_sessions,
    missing_coverage,
    recompute_factors,
    refresh_coverage,
    symbols_to_ingest,
    sync_calendar,
    upsert_actions,
    upsert_bar_rows,
)
from .ingest_lib import ensure_symbols

_BAR_FIELDS = ("open", "high", "low", "close", "volume", "vwap", "trade_count")

__all__ = [
    "ACTION_COLUMNS",
    "BAR_CHUNK",
    "CA_WINDOW_DAYS",
    "NY",
    "SIP_DELAY",
    "SIP_HISTORY_START",
    "BarRow",
    "add_inactive_assets",
    "alpaca_clients",
    "alpaca_inactive_assets",
    "bar_request_bounds",
    "closed_session_dates",
    "fetch_corporate_actions",
    "fetch_daily_bars",
    "flatten_actions",
    "ingest_bars",
    "ingest_corporate_actions",
    "last_closed_date",
    "last_closed_sessions",
    "missing_coverage",
    "recompute_factors",
    "refresh_coverage",
    "run_ingest",
    "session_date_of",
    "symbols_to_ingest",
    "sync_calendar",
    "update_daily",
    "upsert_actions",
]


def ingest_bars(
    engine: Engine,
    data_client: Any,
    symbol_ids: Mapping[str, int],
    start: date,
    end: date,
    *,
    feed: Feed = Feed.SIP,
    now: Optional[datetime] = None,
    chunk: int = BAR_CHUNK,
    log: Callable[[str], None] = print,
    on_progress: Optional[Callable[[int, int, int], None]] = None,
) -> dict[str, Any]:
    """Fetch and upsert raw bars (idempotent; late corrections overwrite), then refresh coverage.

    Needs ``market_sessions`` for the range (see :func:`sync_calendar`): bars of sessions not yet
    closed past the SIP delay are dropped. Each chunk commits on its own, together with its
    ``bar_ingest_windows`` rows (``start`` .. last closed session), and then calls
    ``on_progress(done_symbols, total_symbols, bars)``. ``empty`` lists symbols that returned no bars,
    ``invalid`` those Alpaca rejected (a subset of ``empty``).
    """
    with engine.begin() as conn:
        closed = closed_session_dates(conn, start, end, now=now)
    tickers = sorted(symbol_ids)
    stats: dict[str, Any] = {"requested": len(tickers), "bars": 0, "empty": [], "invalid": []}
    got: set[str] = set()
    done = 0

    def _on_invalid(symbol: str) -> None:
        stats["invalid"].append(symbol)
        log(f"skipped {symbol}: not a valid Alpaca symbol")

    for part, rows in fetch_daily_bars(
        data_client, tickers, start, end, feed=feed, now=now, chunk=chunk, on_invalid=_on_invalid
    ):
        kept = [r for r in rows if r.session_date in closed]
        bar_rows = [
            {"symbol_id": symbol_ids[r.ticker], "session_date": r.session_date, "feed": feed}
            | {f: getattr(r, f) for f in _BAR_FIELDS}
            for r in kept
        ]
        with engine.begin() as conn:
            windows = None
            if closed:
                windows = [
                    {"symbol_id": symbol_ids[t], "feed": feed, "start_date": start, "end_date": max(closed)}
                    for t in part
                ]
            upsert_bar_rows(conn, bar_rows, windows=windows)
        got.update(r.ticker for r in kept)
        done += len(part)
        stats["bars"] += len(kept)
        log(f"bars: {stats['bars']} ({len(got)}/{len(tickers)} symbols)")
        if on_progress is not None:
            on_progress(done, len(tickers), stats["bars"])
    stats["empty"] = [t for t in tickers if t not in got]
    with engine.begin() as conn:
        refresh_coverage(conn, feed, [symbol_ids[t] for t in sorted(got)])
    return stats


def ingest_corporate_actions(
    engine: Engine,
    corp_client: Any,
    start: date,
    end: date,
    *,
    feed: Feed = Feed.SIP,
    symbols: Optional[Sequence[str]] = None,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Upsert actions for ``[start, end]`` (symbols linked by ticker), then recompute factors."""
    n = 0
    for rows in fetch_corporate_actions(corp_client, start, end, symbols=symbols):
        with engine.begin() as conn:
            upsert_actions(conn, rows)
        n += len(rows)
        log(f"corporate actions: {n}")
    with engine.begin() as conn:
        refactored = recompute_factors(conn, start, end, feed=feed)
    return {"actions": n, "factors": refactored}


def update_daily(
    engine: Engine,
    trading_client: Any,
    data_client: Any,
    corp_client: Any,
    *,
    sessions: int = 5,
    feed: Feed = Feed.SIP,
    now: Optional[datetime] = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Cron job after the close: re-fetch the last ``sessions`` closed sessions for tradable symbols.

    Overwrites late corrections, then pulls corporate actions for the same window and refreshes
    factors and coverage. New tickers need an explicit ``ingest-bars`` backfill first.
    """
    now = now or datetime.now(timezone.utc)
    today = now.astimezone(NY).date()
    with engine.begin() as conn:
        sync_calendar(conn, trading_client, today - timedelta(days=sessions * 2 + 10), today)
        closed = last_closed_sessions(conn, sessions, now=now)
        if not closed:
            raise RuntimeError("no closed sessions in the calendar window")
        symbol_ids = symbols_to_ingest(conn, "tradable")
    start, end = closed[0], closed[-1]
    log(f"update-daily: {start}..{end}, {len(symbol_ids)} symbols")
    stats = ingest_bars(engine, data_client, symbol_ids, start, end, feed=feed, now=now, log=log)
    stats["corporate_actions"] = ingest_corporate_actions(engine, corp_client, start, end, feed=feed, log=log)
    return stats


def run_ingest(
    engine: Engine,
    trading_client: Any,
    data_client: Any,
    corp_client: Any,
    start: date,
    end: date,
    *,
    tickers: Optional[Sequence[str]] = None,
    scope: str = "tradable",
    limit: Optional[int] = None,
    offset: int = 0,
    feed: Feed = Feed.SIP,
    corporate_actions: bool = True,
    now: Optional[datetime] = None,
    log: Callable[[str], None] = print,
    on_phase: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[int, int, int], None]] = None,
) -> dict[str, Any]:
    """Calendar, then bars for ``tickers`` (upserted into ``symbols``) or the DB ``scope``, then corporate actions.

    Corporate actions are requested for ``tickers`` only when given, else for all symbols.
    ``on_phase`` receives ``calendar``, ``bars``, ``corporate_actions``.
    """
    phase = on_phase or (lambda _p: None)
    phase("calendar")
    with engine.begin() as conn:
        sync_calendar(conn, trading_client, start, end)
        if tickers:
            symbol_ids = ensure_symbols(conn, list(tickers))
        else:
            symbol_ids = symbols_to_ingest(conn, scope, limit=limit, offset=offset)
    phase("bars")
    stats = ingest_bars(engine, data_client, symbol_ids, start, end, feed=feed, now=now, log=log, on_progress=on_progress)
    if corporate_actions:
        phase("corporate_actions")
        stats["corporate_actions"] = ingest_corporate_actions(
            engine, corp_client, start, end, feed=feed, symbols=tickers or None, log=log
        )
    return stats
