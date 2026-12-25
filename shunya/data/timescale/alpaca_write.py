"""Timescale DB writes for Alpaca ingest: calendar, bars, windows, actions, coverage, symbols."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Mapping, Optional, Sequence

from sqlalchemy import BigInteger, Connection, and_, bindparam, func, literal, not_, select, true, update
from sqlalchemy.dialects.postgresql import ARRAY, insert

from shunya.data.adjustments import event_factors
from shunya.db.models import (
    AlpacaBarDaily as B,
    AlpacaCorporateAction as A,
    BarIngestWindow as W,
    MarketSession as MS,
    Symbol,
    SymbolIndexMembership,
)
from shunya.enums import Feed

from .alpaca_fetch import ACTION_COLUMNS, NY, SIP_DELAY, SIP_HISTORY_START, fetch_calendar_rows

_BAR_FIELDS = ("open", "high", "low", "close", "volume", "vwap", "trade_count")


def _execute_many(conn: Connection, stmt: Any, rows: Sequence[Mapping[str, Any]]) -> None:
    """Executemany that skips empty batches (an empty parameter list would run the statement once)."""
    if rows:
        conn.execute(stmt, list(rows))


def _upsert_bars_stmt() -> Any:
    stmt = insert(B)
    set_ = {f: stmt.excluded[f] for f in _BAR_FIELDS}
    return stmt.on_conflict_do_update(
        index_elements=[B.symbol_id, B.session_date, B.feed], set_={**set_, "ingested_at": func.now()}
    )


def _upsert_windows_stmt() -> Any:
    return insert(W).on_conflict_do_update(
        index_elements=[W.symbol_id, W.feed, W.start_date, W.end_date], set_={"ingested_at": func.now()}
    )


def _upsert_actions_stmt() -> Any:
    stmt = insert(A)
    cols = [c for c in ACTION_COLUMNS if c != "id"] + ["symbol_id"]
    return stmt.on_conflict_do_update(
        index_elements=[A.id], set_={**{c: stmt.excluded[c] for c in cols}, "ingested_at": func.now()}
    )


def upsert_calendar_sessions(conn: Connection, rows: Sequence[Mapping[str, Any]]) -> int:
    """Upsert ``market_sessions`` rows (naive Eastern open/close)."""
    stmt = insert(MS)
    stmt = stmt.on_conflict_do_update(
        index_elements=[MS.session_date], set_={"open_at": stmt.excluded.open_at, "close_at": stmt.excluded.close_at}
    )
    _execute_many(conn, stmt, rows)
    return len(rows)


def sync_calendar(conn: Connection, trading_client: Any, start: date, end: date) -> int:
    """Fetch Alpaca calendar then upsert into ``market_sessions``."""
    return upsert_calendar_sessions(conn, fetch_calendar_rows(trading_client, start, end))


def _closed_by(now: datetime) -> Any:
    return MS.close_at + literal(SIP_DELAY) <= now


def last_closed_sessions(conn: Connection, n: int, *, now: Optional[datetime] = None) -> list[date]:
    """The latest ``n`` sessions whose close is at least ``SIP_DELAY`` ago, ascending."""
    now = now or datetime.now(timezone.utc)
    stmt = select(MS.session_date).where(_closed_by(now)).order_by(MS.session_date.desc()).limit(int(n))
    return sorted(conn.execute(stmt).scalars())


def closed_session_dates(conn: Connection, start: date, end: date, *, now: Optional[datetime] = None) -> set[date]:
    """Calendar sessions in ``[start, end]`` that are finished and past the SIP delay (partial bars excluded)."""
    now = now or datetime.now(timezone.utc)
    stmt = select(MS.session_date).where(MS.session_date.between(start, end), _closed_by(now))
    return set(conn.execute(stmt).scalars())


def add_inactive_assets(conn: Connection, assets: Mapping[str, tuple[str, str]]) -> int:
    """Insert delisted tickers (``active=false``, ``alpaca_asset_id`` as identity); never touch tradable rows.

    A ticker already in ``symbols`` keeps its row, so a reused ticker is not split into two entities
    (known gap: an old issuer's bars share the row of the current holder).
    """
    rows = [
        {"ticker": sym, "name": name or None, "alpaca_asset_id": aid, "active": False}
        for sym, (aid, name) in assets.items()
    ]
    stmt = insert(Symbol)
    stmt = stmt.on_conflict_do_update(
        index_elements=[Symbol.ticker],
        set_={"alpaca_asset_id": stmt.excluded.alpaca_asset_id},
        where=and_(not_(Symbol.is_alpaca_tradable), Symbol.alpaca_asset_id.is_(None)),
    )
    _execute_many(conn, stmt, rows)
    return len(rows)


_SCOPES = {"tradable": Symbol.is_alpaca_tradable, "data": Symbol.has_alpaca_data, "all": true()}


def symbols_to_ingest(
    conn: Connection, scope: str, *, limit: Optional[int] = None, offset: int = 0
) -> dict[str, int]:
    """``ticker -> symbol_id``: ``tradable`` (live + daily update), ``data`` (has bars) or ``all`` (probe delisted too)."""
    stmt = select(Symbol.ticker, Symbol.id).where(_SCOPES[scope]).order_by(Symbol.ticker)
    if limit is not None:
        stmt = stmt.limit(int(limit))
    if offset:
        stmt = stmt.offset(int(offset))
    return {str(t): int(i) for t, i in conn.execute(stmt).all()}


def index_tickers(conn: Connection, index_code: str) -> list[str]:
    """Current members of ``index_code`` (e.g. ``SP500``) from ``symbol_index_membership``; empty when unknown."""
    stmt = (
        select(Symbol.ticker)
        .join(SymbolIndexMembership, SymbolIndexMembership.symbol_id == Symbol.id)
        .where(SymbolIndexMembership.index_code == index_code.upper())
        .order_by(Symbol.ticker)
    )
    return [str(t) for (t,) in conn.execute(stmt).all()]


def refresh_coverage(conn: Connection, feed: Feed, symbol_ids: Sequence[int]) -> None:
    """Recompute ``symbol_data_coverage`` and ``symbols.has_alpaca_data`` for ``symbol_ids``."""
    conn.execute(select(func.refresh_symbol_data_coverage(feed, literal(list(symbol_ids), ARRAY(BigInteger)))))


def upsert_bar_rows(
    conn: Connection,
    bar_rows: Sequence[Mapping[str, Any]],
    *,
    windows: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Upsert daily bars and optional ``bar_ingest_windows`` in one connection."""
    _execute_many(conn, _upsert_bars_stmt(), bar_rows)
    if windows:
        _execute_many(conn, _upsert_windows_stmt(), windows)


def upsert_actions(conn: Connection, rows: Sequence[tuple]) -> None:
    """Upsert :func:`~.alpaca_fetch.flatten_actions` rows; ``symbol_id`` looked up by ticker (NULL when unknown)."""
    if not rows:
        return
    dicts = [dict(zip(ACTION_COLUMNS, r, strict=True)) for r in rows]
    tickers = sorted({d["symbol"] for d in dicts})
    ids = dict(conn.execute(select(Symbol.ticker, Symbol.id).where(Symbol.ticker.in_(tickers))).all())
    _execute_many(conn, _upsert_actions_stmt(), [d | {"symbol_id": ids.get(d["symbol"])} for d in dicts])


def recompute_factors(conn: Connection, start: date, end: date, *, feed: Feed = Feed.SIP) -> int:
    """Set ``price_factor`` / ``volume_factor`` for actions with ``ex_date`` in the range from stored raw bars.

    Run after bars are ingested: cash dividends need the raw close before the ex date.
    """
    prev_close = (
        select(B.close)
        .where(B.symbol_id == A.symbol_id, B.feed == feed, B.session_date < A.ex_date)
        .order_by(B.session_date.desc())
        .limit(1)
        .lateral("p")
    )
    stmt = (
        select(A.id, A.action_type, A.old_rate, A.new_rate, A.rate, prev_close.c.close)
        .select_from(A)
        .outerjoin(prev_close, true())
        .where(A.ex_date.between(start, end))
    )
    updates = []
    for aid, atype, old_rate, new_rate, rate, close in conn.execute(stmt).all():
        f = event_factors(atype, old_rate=old_rate, new_rate=new_rate, rate=rate, prev_close=close)
        updates.append({"b_id": aid, "b_pf": f[0] if f else None, "b_vf": f[1] if f else None})
    set_factors = (
        update(A)
        .where(A.id == bindparam("b_id"))
        .values(price_factor=bindparam("b_pf"), volume_factor=bindparam("b_vf"))
    )
    _execute_many(conn, set_factors, updates)
    return len(updates)


def last_closed_date(now: Optional[datetime] = None) -> date:
    """Latest calendar date whose regular session (16:00 ET) closed at least ``SIP_DELAY`` ago."""
    ny = (now or datetime.now(timezone.utc)).astimezone(NY) - SIP_DELAY
    return ny.date() if ny.hour >= 16 else ny.date() - timedelta(days=1)


def _uncovered(windows: Sequence[tuple[date, date]], start: date, end: date) -> list[tuple[date, date]]:
    """Sub-ranges of ``[start, end]`` not inside any window (inclusive dates)."""
    gaps: list[tuple[date, date]] = []
    cursor = start
    for lo, hi in sorted(windows):
        if lo > cursor:
            gaps.append((cursor, min(lo - timedelta(days=1), end)))
        cursor = max(cursor, hi + timedelta(days=1))
        if cursor > end:
            return gaps
    if cursor <= end:
        gaps.append((cursor, end))
    return gaps


def _gap_has_session(
    gap: tuple[date, date], sessions: Sequence[date], cal: tuple[Optional[date], Optional[date]]
) -> bool:
    """A gap matters if it holds a known session, or a weekday outside the synced calendar."""
    lo, hi = gap
    if any(lo <= s <= hi for s in sessions):
        return True
    cal_lo, cal_hi = cal
    d = lo
    while d <= hi:
        unknown = cal_lo is None or d < cal_lo or d > cal_hi
        if unknown and d.weekday() < 5:
            return True
        d += timedelta(days=1)
    return False


def missing_coverage(
    conn: Connection,
    tickers: Sequence[str],
    start: date,
    end: date,
    *,
    feed: Feed = Feed.SIP,
    now: Optional[datetime] = None,
) -> dict[str, list[tuple[date, date]]]:
    """``ticker -> uncovered ranges`` of ``[start, end]`` (clamped to SIP history and closed sessions).

    Coverage is what ingest attempted (``bar_ingest_windows``), not which bars exist, so a symbol
    that has no bars for an attempted range is complete. Tickers absent from the result are covered.
    """
    start = max(start, SIP_HISTORY_START)
    end = min(end, last_closed_date(now))
    tickers = list(dict.fromkeys(str(t) for t in tickers))
    if not tickers or end < start:
        return {}
    window_stmt = (
        select(Symbol.ticker, W.start_date, W.end_date)
        .join(Symbol, Symbol.id == W.symbol_id)
        .where(W.feed == feed, Symbol.ticker.in_(tickers), W.end_date >= start, W.start_date <= end)
    )
    windows: dict[str, list[tuple[date, date]]] = {}
    for t, lo, hi in conn.execute(window_stmt).all():
        windows.setdefault(str(t), []).append((lo, hi))
    sessions = list(conn.execute(select(MS.session_date).where(MS.session_date.between(start, end))).scalars())
    cal = conn.execute(select(func.min(MS.session_date), func.max(MS.session_date))).one()
    out: dict[str, list[tuple[date, date]]] = {}
    for t in tickers:
        gaps = [g for g in _uncovered(windows.get(t, []), start, end) if _gap_has_session(g, sessions, tuple(cal))]
        if gaps:
            out[t] = gaps
    return out
