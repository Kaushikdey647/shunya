"""Alpaca daily-bar ingest into ``alpaca_bars_daily`` (``shunya-timescale ingest-bars`` / ``update-daily``).

Raw (``adjustment=raw``) SIP daily bars, the trading calendar, corporate actions and per-event
adjustment factors. Symbols without bars are reported as data (``empty``), never as errors; coverage
and ``symbols.has_alpaca_data`` are refreshed from what was stored (``refresh_symbol_data_coverage``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from sqlalchemy import BigInteger, Connection, Engine, and_, bindparam, func, literal, not_, select, true, update
from sqlalchemy.dialects.postgresql import ARRAY, insert

from shunya.data.adjustments import event_factors
from shunya.db.models import (
    AlpacaBarDaily as B,
    AlpacaCorporateAction as A,
    BarIngestWindow as W,
    MarketSession as MS,
    Symbol,
)
from shunya.enums import Feed

from .ingest_lib import ensure_symbols

NY = ZoneInfo("America/New_York")
# SIP is delayed 15 minutes on the free plan; requests must end before that.
SIP_DELAY = timedelta(minutes=16)
SIP_HISTORY_START = date(2016, 1, 1)
BAR_CHUNK = 100
# Alpaca limits the corporate-actions date range per request (assumed 90 days; needs-paper-verification).
CA_WINDOW_DAYS = 90

# alpaca-py ``CorporateActionsSet`` keys → stored ``action_type``.
_ACTION_TYPES = {
    "forward_splits": "forward_split",
    "reverse_splits": "reverse_split",
    "unit_splits": "unit_split",
    "stock_dividends": "stock_dividend",
    "cash_dividends": "cash_dividend",
    "spin_offs": "spin_off",
    "cash_mergers": "cash_merger",
    "stock_mergers": "stock_merger",
    "stock_and_cash_mergers": "stock_and_cash_merger",
    "redemptions": "redemption",
    "name_changes": "name_change",
    "worthless_removals": "worthless_removal",
    "rights_distributions": "rights_distribution",
}

_BAR_FIELDS = ("open", "high", "low", "close", "volume", "vwap", "trade_count")
# Column order of :func:`flatten_actions` rows.
ACTION_COLUMNS = (
    "id", "action_type", "symbol", "other_symbol", "ex_date", "process_date", "record_date",
    "payable_date", "old_rate", "new_rate", "rate", "special", "payload",
)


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


@dataclass(frozen=True)
class BarRow:
    """One raw daily bar keyed by ticker and exchange session date."""

    ticker: str
    session_date: date
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: Optional[float]
    trade_count: Optional[int]


def session_date_of(ts: datetime) -> date:
    """Alpaca stamps daily bars at the session's midnight Eastern; map back to that date."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(NY).date()


def bar_request_bounds(start: date, end: date, *, now: Optional[datetime] = None) -> tuple[datetime, datetime]:
    """``(start, end)`` datetimes for a SIP request; ``end`` is clamped to at least 15 minutes ago."""
    now = now or datetime.now(timezone.utc)
    s = datetime(start.year, start.month, start.day, tzinfo=NY)
    e = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=NY)
    return s, min(e, now - SIP_DELAY)


def alpaca_clients() -> tuple[Any, Any, Any]:
    """``(trading, historical data, corporate actions)`` clients from ``APCA_*`` env keys.

    Market data is not served from the paper sandbox host, so the data client always uses live
    data endpoints (paper keys work there).
    """
    from shunya.integration.alpaca_settings import (
        build_corporate_actions_client,
        build_stock_historical_data_client,
        build_trading_client,
        load_alpaca_settings_from_env,
    )

    st = load_alpaca_settings_from_env()
    return (
        build_trading_client(st),
        build_stock_historical_data_client(replace(st, paper=False)),
        build_corporate_actions_client(st),
    )


def _chunks(seq: Sequence[str], n: int) -> Iterable[Sequence[str]]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def fetch_daily_bars(
    data_client: Any,
    tickers: Sequence[str],
    start: date,
    end: date,
    *,
    feed: Feed = Feed.SIP,
    now: Optional[datetime] = None,
    chunk: int = BAR_CHUNK,
) -> Iterable[tuple[Sequence[str], List[BarRow]]]:
    """Yield ``(chunk_tickers, rows)`` of raw daily bars, chunked by symbols (alpaca-py paginates dates)."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    s, e = bar_request_bounds(start, end, now=now)
    if e <= s:
        return
    for part in _chunks(list(tickers), chunk):
        req = StockBarsRequest(
            symbol_or_symbols=list(part),
            timeframe=TimeFrame.Day,
            start=s,
            end=e,
            adjustment=Adjustment.RAW,
            feed=DataFeed(feed),
        )
        data: Mapping[str, Any] = data_client.get_stock_bars(req).data
        rows = [
            BarRow(
                ticker=sym,
                session_date=session_date_of(b.timestamp),
                open=b.open,
                high=b.high,
                low=b.low,
                close=b.close,
                volume=b.volume,
                vwap=b.vwap,
                trade_count=None if b.trade_count is None else int(b.trade_count),
            )
            for sym, bars in data.items()
            for b in bars
        ]
        yield part, rows


# --- calendar ---------------------------------------------------------------------------------


def sync_calendar(conn: Connection, trading_client: Any, start: date, end: date) -> int:
    """Upsert Alpaca ``/v2/calendar`` sessions (naive Eastern open/close) into ``market_sessions``."""
    from alpaca.trading.requests import GetCalendarRequest

    days = trading_client.get_calendar(GetCalendarRequest(start=start, end=end))
    rows = [
        {"session_date": d.date, "open_at": d.open.replace(tzinfo=NY), "close_at": d.close.replace(tzinfo=NY)}
        for d in days
    ]
    stmt = insert(MS)
    stmt = stmt.on_conflict_do_update(
        index_elements=[MS.session_date], set_={"open_at": stmt.excluded.open_at, "close_at": stmt.excluded.close_at}
    )
    _execute_many(conn, stmt, rows)
    return len(rows)


def _closed_by(now: datetime) -> Any:
    return MS.close_at + literal(SIP_DELAY) <= now


def last_closed_sessions(conn: Connection, n: int, *, now: Optional[datetime] = None) -> List[date]:
    """The latest ``n`` sessions whose close is at least ``SIP_DELAY`` ago, ascending."""
    now = now or datetime.now(timezone.utc)
    stmt = select(MS.session_date).where(_closed_by(now)).order_by(MS.session_date.desc()).limit(int(n))
    return sorted(conn.execute(stmt).scalars())


def closed_session_dates(conn: Connection, start: date, end: date, *, now: Optional[datetime] = None) -> set[date]:
    """Calendar sessions in ``[start, end]`` that are finished and past the SIP delay (partial bars excluded)."""
    now = now or datetime.now(timezone.utc)
    stmt = select(MS.session_date).where(MS.session_date.between(start, end), _closed_by(now))
    return set(conn.execute(stmt).scalars())


# --- symbols ----------------------------------------------------------------------------------


def alpaca_inactive_assets(trading_client: Any) -> Dict[str, tuple[str, str]]:
    """``symbol -> (asset id, name)`` for inactive (delisted) US equities."""
    from alpaca.trading.enums import AssetClass, AssetStatus
    from alpaca.trading.requests import GetAssetsRequest

    assets = trading_client.get_all_assets(
        GetAssetsRequest(status=AssetStatus.INACTIVE, asset_class=AssetClass.US_EQUITY)
    )
    return {str(a.symbol).upper(): (str(a.id), str(a.name or "")) for a in assets}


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
) -> Dict[str, int]:
    """``ticker -> symbol_id``: ``tradable`` (live + daily update), ``data`` (has bars) or ``all`` (probe delisted too)."""
    stmt = select(Symbol.ticker, Symbol.id).where(_SCOPES[scope]).order_by(Symbol.ticker)
    if limit is not None:
        stmt = stmt.limit(int(limit))
    if offset:
        stmt = stmt.offset(int(offset))
    return {str(t): int(i) for t, i in conn.execute(stmt).all()}


# --- bars -------------------------------------------------------------------------------------


def refresh_coverage(conn: Connection, feed: Feed, symbol_ids: Sequence[int]) -> None:
    """Recompute ``symbol_data_coverage`` and ``symbols.has_alpaca_data`` for ``symbol_ids``."""
    conn.execute(select(func.refresh_symbol_data_coverage(feed, literal(list(symbol_ids), ARRAY(BigInteger)))))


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
    ``on_progress(done_symbols, total_symbols, bars)``. ``empty`` lists symbols that returned no bars.
    """
    with engine.begin() as conn:
        closed = closed_session_dates(conn, start, end, now=now)
    tickers = sorted(symbol_ids)
    stats: dict[str, Any] = {"requested": len(tickers), "bars": 0, "empty": []}
    got: set[str] = set()
    done = 0
    for part, rows in fetch_daily_bars(data_client, tickers, start, end, feed=feed, now=now, chunk=chunk):
        kept = [r for r in rows if r.session_date in closed]
        bar_rows = [
            {"symbol_id": symbol_ids[r.ticker], "session_date": r.session_date, "feed": feed}
            | {f: getattr(r, f) for f in _BAR_FIELDS}
            for r in kept
        ]
        with engine.begin() as conn:
            _execute_many(conn, _upsert_bars_stmt(), bar_rows)
            if closed:
                windows = [
                    {"symbol_id": symbol_ids[t], "feed": feed, "start_date": start, "end_date": max(closed)}
                    for t in part
                ]
                _execute_many(conn, _upsert_windows_stmt(), windows)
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


# --- corporate actions ------------------------------------------------------------------------


def _first(row: Mapping[str, Any], *names: str) -> Any:
    for n in names:
        if row.get(n) is not None:
            return row[n]
    return None


def flatten_actions(action_set: Any) -> List[tuple]:
    """alpaca-py ``CorporateActionsSet`` → row tuples (one per action).

    ``symbol`` is the affected (old / source / acquiree) ticker and ``other_symbol`` the new / acquirer one.
    ``ex_date`` falls back to ``effective_date`` then ``process_date``. Actions without an id or any date are skipped.
    Columns follow :data:`ACTION_COLUMNS`.
    """
    out: List[tuple] = []
    for key, actions in (action_set.data or {}).items():
        atype = _ACTION_TYPES.get(key, key)
        for a in actions:
            row = a.model_dump(mode="json")
            symbol = _first(row, "symbol", "source_symbol", "old_symbol", "acquiree_symbol")
            ex = _first(row, "ex_date", "effective_date", "process_date")
            if not row.get("id") or not symbol or not ex:
                continue
            if atype == "spin_off":
                old_rate, new_rate = row.get("source_rate"), row.get("new_rate")
            else:
                old_rate, new_rate = row.get("old_rate"), row.get("new_rate")
            out.append(
                (
                    row["id"],
                    atype,
                    str(symbol).upper(),
                    _first(row, "new_symbol", "acquirer_symbol"),
                    ex,
                    row.get("process_date"),
                    row.get("record_date"),
                    row.get("payable_date"),
                    old_rate,
                    new_rate,
                    _first(row, "rate", "cash_rate"),
                    row.get("special"),
                    row,
                )
            )
    return out


def fetch_corporate_actions(
    corp_client: Any, start: date, end: date, *, symbols: Optional[Sequence[str]] = None
) -> Iterable[List[tuple]]:
    """Yield action rows per ``CA_WINDOW_DAYS`` window (all types; all symbols unless ``symbols``)."""
    from alpaca.data.requests import CorporateActionsRequest

    lo = start
    while lo <= end:
        hi = min(lo + timedelta(days=CA_WINDOW_DAYS - 1), end)
        req = CorporateActionsRequest(symbols=list(symbols) if symbols else None, start=lo, end=hi)
        yield flatten_actions(corp_client.get_corporate_actions(req))
        lo = hi + timedelta(days=1)


def upsert_actions(conn: Connection, rows: Sequence[tuple]) -> None:
    """Upsert :func:`flatten_actions` rows; ``symbol_id`` is looked up from ``symbol`` (NULL when unknown)."""
    if not rows:
        return
    dicts = [dict(zip(ACTION_COLUMNS, r)) for r in rows]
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


# --- daily cron -------------------------------------------------------------------------------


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


# --- backfill (CLI ingest-bars, API downloads) ------------------------------------------------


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


# --- coverage ---------------------------------------------------------------------------------


def last_closed_date(now: Optional[datetime] = None) -> date:
    """Latest calendar date whose regular session (16:00 ET) closed at least ``SIP_DELAY`` ago."""
    ny = (now or datetime.now(timezone.utc)).astimezone(NY) - SIP_DELAY
    return ny.date() if ny.hour >= 16 else ny.date() - timedelta(days=1)


def _uncovered(windows: Sequence[tuple[date, date]], start: date, end: date) -> List[tuple[date, date]]:
    """Sub-ranges of ``[start, end]`` not inside any window (inclusive dates)."""
    gaps: List[tuple[date, date]] = []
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
) -> Dict[str, List[tuple[date, date]]]:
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
    windows: Dict[str, List[tuple[date, date]]] = {}
    for t, lo, hi in conn.execute(window_stmt).all():
        windows.setdefault(str(t), []).append((lo, hi))
    sessions = list(conn.execute(select(MS.session_date).where(MS.session_date.between(start, end))).scalars())
    cal = conn.execute(select(func.min(MS.session_date), func.max(MS.session_date))).one()
    out: Dict[str, List[tuple[date, date]]] = {}
    for t in tickers:
        gaps = [g for g in _uncovered(windows.get(t, []), start, end) if _gap_has_session(g, sessions, tuple(cal))]
        if gaps:
            out[t] = gaps
    return out
