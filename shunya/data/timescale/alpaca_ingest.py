"""Alpaca daily-bar ingest orchestration (``shunya-timescale ingest-bars`` / ``update-daily``).

Split layout:
- :mod:`.alpaca_fetch` — Alpaca REST only (bars, calendar, inactive assets, corporate actions)
- :mod:`.alpaca_write` — Timescale upserts / coverage / symbol selection
- this module — ``ingest_bars``, ``ingest_corporate_actions``, ``update_daily``, ``run_ingest``

Public names stay importable from here for CLI, API and tests.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, UTC
from typing import Any
from collections.abc import Callable, Mapping, Sequence

from sqlalchemy import Engine

from shunya.enums import BarDataset, Feed

from .alpaca_fetch import (
    ACTION_COLUMNS,
    BAR_CHUNK,
    CA_PROCESS_LAG_DAYS,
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
    fetch_preclose_bars,
    flatten_actions,
    liquid_symbols,
    session_date_of,
)
from .alpaca_write import (
    action_symbols,
    add_inactive_assets,
    closed_session_dates,
    last_closed_date,
    last_closed_sessions,
    link_actions,
    missing_coverage,
    preclose_sessions,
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
    "ingest_preclose_bars",
    "last_closed_date",
    "last_closed_sessions",
    "liquid_symbols",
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


def _bar_dicts(rows: Sequence[BarRow], symbol_ids: Mapping[str, int], feed: Feed) -> list[dict[str, Any]]:
    return [
        {"symbol_id": symbol_ids[r.ticker], "session_date": r.session_date, "feed": feed}
        | {f: getattr(r, f) for f in _BAR_FIELDS}
        for r in rows
    ]


def ingest_bars(  # noqa: PLR0913
    engine: Engine,
    data_client: Any,
    symbol_ids: Mapping[str, int],
    start: date,
    end: date,
    *,
    feed: Feed = Feed.SIP,
    now: datetime | None = None,
    chunk: int = BAR_CHUNK,
    log: Callable[[str], None] = print,
    on_progress: Callable[[int, int, int], None] | None = None,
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
        with engine.begin() as conn:
            windows = None
            if closed:
                windows = [
                    {
                        "symbol_id": symbol_ids[t], "feed": feed, "start_date": start, "end_date": max(closed),
                        "dataset": BarDataset.DAILY,
                    }
                    for t in part
                ]
            upsert_bar_rows(conn, _bar_dicts(kept, symbol_ids, feed), windows=windows)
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


def ingest_preclose_bars(  # noqa: PLR0913
    engine: Engine,
    data_client: Any,
    symbol_ids: Mapping[str, int],
    start: date,
    end: date,
    *,
    feed: Feed = Feed.SIP,
    skip_loaded: bool = False,
    now: datetime | None = None,
    log: Callable[[str], None] = print,
    on_progress: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    """Fetch and upsert pre-close bars (``close``-mode signals) session by session; idempotent.

    Needs ``market_sessions`` for the range. ``bar_ingest_windows`` rows are written with every batch; with
    ``skip_loaded``, sessions they cover for every symbol are not fetched again, so a rerun continues an
    interrupted load. ``on_progress`` receives sessions, not symbols.
    """
    tickers = sorted(symbol_ids)
    with engine.begin() as conn:
        sessions = preclose_sessions(conn, start, end, now=now)
        if skip_loaded:
            missing = missing_coverage(conn, tickers, start, end, feed=feed, dataset=BarDataset.PRECLOSE, now=now)
            gaps = {gap for ranges in missing.values() for gap in ranges}
            sessions = [s for s in sessions if any(lo <= s[0] <= hi for lo, hi in gaps)]
    stats: dict[str, Any] = {"requested": len(tickers), "bars": 0, "empty": [], "invalid": []}
    got: set[str] = set()
    done = 0
    for days, rows in fetch_preclose_bars(
        data_client, tickers, sessions, feed=feed, now=now, on_invalid=stats["invalid"].append
    ):
        windows = [
            {
                "symbol_id": i,
                "feed": feed,
                "start_date": days[0] if done else start,
                "end_date": days[-1],
                "dataset": BarDataset.PRECLOSE,
            }
            for i in symbol_ids.values()
        ]
        with engine.begin() as conn:
            upsert_bar_rows(conn, _bar_dicts(rows, symbol_ids, feed), dataset=BarDataset.PRECLOSE, windows=windows)
        got.update(r.ticker for r in rows)
        done += len(days)
        stats["bars"] += len(rows)
        log(f"pre-close bars: {stats['bars']} ({done}/{len(sessions)} sessions)")
        if on_progress is not None:
            on_progress(done, len(sessions), stats["bars"])
    stats["invalid"] = sorted(set(stats["invalid"]))
    stats["empty"] = [t for t in tickers if t not in got]
    return stats


def ingest_corporate_actions(  # noqa: PLR0913
    engine: Engine,
    corp_client: Any,
    start: date,
    end: date,
    *,
    feed: Feed = Feed.SIP,
    symbols: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Upsert actions for ``[start, end]`` of ``symbols`` (default: every symbol with bars).

    Links them across ticker changes, then recomputes factors.

    Alpaca filters on the process date, so the request runs :data:`CA_PROCESS_LAG_DAYS` past ``end`` to
    include dividends that went ex inside the range and pay later.
    """
    n = 0
    lo, hi = start, end
    until = end + timedelta(days=CA_PROCESS_LAG_DAYS)
    if symbols is None:
        # Ticker changes first: they decide which old names belong to the symbols we hold.
        for rows in fetch_corporate_actions(corp_client, start, until, renames_only=True):
            with engine.begin() as conn:
                upsert_actions(conn, rows)
    with engine.begin() as conn:
        wanted = action_symbols(conn, symbols)
    # Alpaca lists actions of every mutual fund and OTC security; only those of symbols with bars are kept.
    for rows in fetch_corporate_actions(corp_client, start, until, symbols=sorted(wanted) if symbols else None):
        rows = [r for r in rows if r[2] in wanted]
        ex_dates = [date.fromisoformat(str(r[4])) for r in rows]
        lo, hi = min([lo, *ex_dates]), max([hi, *ex_dates])
        with engine.begin() as conn:
            upsert_actions(conn, rows)
        n += len(rows)
        log(f"corporate actions: {n}")
    with engine.begin() as conn:
        link_actions(conn)
        refactored = recompute_factors(conn, lo, hi, feed=feed)
    return {"actions": n, "factors": refactored}


def update_daily(  # noqa: PLR0913
    engine: Engine,
    trading_client: Any,
    data_client: Any,
    corp_client: Any,
    *,
    sessions: int = 5,
    feed: Feed = Feed.SIP,
    now: datetime | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Cron job after the close: re-fetch the last ``sessions`` closed sessions for tracked symbols.

    Tracked means tradable with stored bars, or a member of an index or saved universe; a new ticker needs an explicit ``ingest-bars`` backfill first.
    Overwrites late corrections, extends pre-close bars of the symbols that have them, then pulls corporate
    actions for the same window and refreshes factors and coverage.
    """
    now = now or datetime.now(UTC)
    today = now.astimezone(NY).date()
    with engine.begin() as conn:
        sync_calendar(conn, trading_client, today - timedelta(days=sessions * 2 + 10), today)
        closed = last_closed_sessions(conn, sessions, now=now)
        if not closed:
            raise RuntimeError("no closed sessions in the calendar window")
        symbol_ids = symbols_to_ingest(conn, "tracked")
        preclose_ids = symbols_to_ingest(conn, "preclose")
    start, end = closed[0], closed[-1]
    log(f"update-daily: {start}..{end}, {len(symbol_ids)} symbols")
    stats = ingest_bars(engine, data_client, symbol_ids, start, end, feed=feed, now=now, log=log)
    if preclose_ids:
        pre = ingest_preclose_bars(engine, data_client, preclose_ids, start, end, feed=feed, now=now, log=log)
        stats["preclose_bars"] = pre["bars"]
    stats["corporate_actions"] = ingest_corporate_actions(engine, corp_client, start, end, feed=feed, log=log)
    return stats


def run_ingest(  # noqa: PLR0913
    engine: Engine,
    trading_client: Any,
    data_client: Any,
    corp_client: Any,
    start: date,
    end: date,
    *,
    tickers: Sequence[str] | None = None,
    scope: str = "tradable",
    limit: int | None = None,
    offset: int = 0,
    feed: Feed = Feed.SIP,
    dataset: BarDataset = BarDataset.DAILY,
    top: int | None = None,
    corporate_actions: bool = True,
    now: datetime | None = None,
    log: Callable[[str], None] = print,
    on_phase: Callable[[str], None] | None = None,
    on_progress: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    """Calendar, then bars for ``tickers`` (upserted into ``symbols``) or the DB ``scope``, then corporate actions.

    ``dataset=preclose`` loads the daily bars and the pre-close bars (a ``close`` backtest needs both).
    ``top`` narrows the symbols to those ever among the ``top`` by monthly dollar volume in the range.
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
    if top is not None:
        phase("liquidity")
        keep = liquid_symbols(data_client, sorted(symbol_ids), start, end, top=top, now=now)
        log(f"liquid symbols: {len(keep)} of {len(symbol_ids)} (top {top} of any month)")
        symbol_ids = {t: symbol_ids[t] for t in keep}
    phase("bars")
    stats = ingest_bars(engine, data_client, symbol_ids, start, end, feed=feed, now=now, log=log, on_progress=on_progress)
    if dataset is BarDataset.PRECLOSE:
        phase("preclose_bars")
        pre = ingest_preclose_bars(
            engine, data_client, symbol_ids, start, end, feed=feed, skip_loaded=True, now=now, log=log,
            on_progress=on_progress,
        )
        stats["preclose_bars"] = pre["bars"]
    if corporate_actions:
        phase("corporate_actions")
        stats["corporate_actions"] = ingest_corporate_actions(
            engine, corp_client, start, end, feed=feed, symbols=tickers or None, log=log
        )
    return stats
