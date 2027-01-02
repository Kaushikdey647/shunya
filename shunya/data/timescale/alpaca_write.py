"""Timescale DB writes for Alpaca ingest: calendar, bars, windows, actions, coverage, symbols."""

from __future__ import annotations

from datetime import date, datetime, timedelta, UTC
from typing import Any
from collections.abc import Mapping, Sequence

from sqlalchemy import BigInteger, Connection, Date, Double, Text, and_, bindparam, exists, func, literal, not_, or_, select, true, update
from sqlalchemy.dialects.postgresql import ARRAY, insert
from sqlalchemy.orm import aliased

from shunya.data.adjustments import event_factors, gap_factors, is_unvalued_spin_off
from shunya.db.models import (
    AlpacaBarDaily as B,
    AlpacaBarPreclose,
    AlpacaCorporateAction as A,
    ApiUniverseMember,
    BarIngestWindow as W,
    MarketSession as MS,
    Symbol,
    SymbolIndexMembership,
)
from shunya.enums import BarDataset, Feed
from shunya.time.cutoffs import PRECLOSE_DELAY, PRECLOSE_LEAD, SIP_DELAY

from .alpaca_fetch import ACTION_COLUMNS, NY, SIP_HISTORY_START, fetch_calendar_rows

_BAR_FIELDS = ("open", "high", "low", "close", "volume", "vwap", "trade_count")


def _execute_many(conn: Connection, stmt: Any, rows: Sequence[Mapping[str, Any]]) -> None:
    """Executemany that skips empty batches (an empty parameter list would run the statement once)."""
    if rows:
        conn.execute(stmt, list(rows))


_BAR_TABLES = {BarDataset.DAILY: B, BarDataset.PRECLOSE: AlpacaBarPreclose}
_BAR_COLUMN_TYPES = {
    "symbol_id": BigInteger, "session_date": Date, "feed": Text, **dict.fromkeys(_BAR_FIELDS, Double),
    "trade_count": BigInteger,
}


def _upsert_bars_stmt(dataset: BarDataset) -> Any:
    """Upsert whose parameters are one array per column (an order of magnitude faster than executemany)."""
    table = _BAR_TABLES[dataset]
    columns = [func.unnest(bindparam(c, type_=ARRAY(t))).label(c) for c, t in _BAR_COLUMN_TYPES.items()]
    stmt = insert(table).from_select(list(_BAR_COLUMN_TYPES), select(*columns), include_defaults=False)
    set_ = {f: stmt.excluded[f] for f in _BAR_FIELDS}
    return stmt.on_conflict_do_update(
        index_elements=[table.symbol_id, table.session_date, table.feed], set_={**set_, "ingested_at": func.now()}
    )


def _upsert_windows_stmt() -> Any:
    return insert(W).on_conflict_do_update(
        index_elements=[W.symbol_id, W.feed, W.start_date, W.end_date, W.dataset], set_={"ingested_at": func.now()}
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


def last_closed_sessions(conn: Connection, n: int, *, now: datetime | None = None) -> list[date]:
    """The latest ``n`` sessions whose close is at least ``SIP_DELAY`` ago, ascending."""
    now = now or datetime.now(UTC)
    stmt = select(MS.session_date).where(_closed_by(now)).order_by(MS.session_date.desc()).limit(int(n))
    return sorted(conn.execute(stmt).scalars())


def closed_session_dates(conn: Connection, start: date, end: date, *, now: datetime | None = None) -> set[date]:
    """Calendar sessions in ``[start, end]`` that are finished and past the SIP delay (partial bars excluded)."""
    now = now or datetime.now(UTC)
    stmt = select(MS.session_date).where(MS.session_date.between(start, end), _closed_by(now))
    return set(conn.execute(stmt).scalars())


def preclose_sessions(
    conn: Connection, start: date, end: date, *, now: datetime | None = None
) -> list[tuple[date, datetime, datetime]]:
    """``(date, open_at, close_at)`` of sessions in the range whose pre-close bar is already available."""
    now = now or datetime.now(UTC)
    stmt = (
        select(MS.session_date, MS.open_at, MS.close_at)
        .where(
            MS.session_date.between(start, end), MS.close_at - literal(PRECLOSE_LEAD) + literal(PRECLOSE_DELAY) <= now
        )
        .order_by(MS.session_date)
    )
    return [tuple(r) for r in conn.execute(stmt).all()]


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


# Members of an index or a saved universe stay up to date after Alpaca stops trading them. Otherwise their missing
# newest session would block every backtest of that universe.
_LISTED_MEMBER = and_(
    or_(
        select(SymbolIndexMembership.symbol_id).where(SymbolIndexMembership.symbol_id == Symbol.id).exists(),
        select(ApiUniverseMember.symbol_id).where(ApiUniverseMember.symbol_id == Symbol.id).exists(),
    ),
    select(W.symbol_id).where(W.symbol_id == Symbol.id, W.dataset == BarDataset.DAILY).exists(),
)
_SCOPES = {
    "tradable": Symbol.is_alpaca_tradable,
    "data": Symbol.has_alpaca_data,
    "tracked": or_(and_(Symbol.is_alpaca_tradable, Symbol.has_alpaca_data), _LISTED_MEMBER),
    "preclose": and_(
        or_(Symbol.is_alpaca_tradable, _LISTED_MEMBER),
        select(W.symbol_id).where(W.symbol_id == Symbol.id, W.dataset == BarDataset.PRECLOSE).exists(),
    ),
    # Every Alpaca asset, delisted included; OTC-style and unit symbols with punctuation are left out.
    "assets": and_(Symbol.alpaca_asset_id.is_not(None), Symbol.ticker.regexp_match("^[A-Z]+([.][A-Z])?$")),
    "all": true(),
}


def symbols_to_ingest(
    conn: Connection, scope: str, *, limit: int | None = None, offset: int = 0
) -> dict[str, int]:
    """``ticker -> symbol_id``: scopes are the keys of ``_SCOPES``."""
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
    dataset: BarDataset = BarDataset.DAILY,
    windows: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Upsert bars of ``dataset`` and optional ``bar_ingest_windows`` in one connection."""
    if bar_rows:
        conn.execute(_upsert_bars_stmt(dataset), {c: [r[c] for r in bar_rows] for c in _BAR_COLUMN_TYPES})
    if windows:
        _execute_many(conn, _upsert_windows_stmt(), windows)


def current_symbol(symbol: str, on: date, renames: Mapping[str, Sequence[tuple[date, str]]]) -> str:
    """Today's ticker of the security that traded as ``symbol`` on ``on``.

    Alpaca serves the whole bar history under the latest ticker but files old corporate actions under the
    ticker of their time. ``renames`` maps an old ticker to its ``(process_date, new ticker)`` changes.
    """
    for _ in range(10):  # a chain longer than this would be a cycle
        later = sorted((d, new) for d, new in renames.get(symbol, ()) if d >= on)
        if not later:
            break
        on, symbol = later[0][0] + timedelta(days=1), later[0][1]
    return symbol


def action_symbols(conn: Connection, tickers: Sequence[str] | None = None) -> set[str]:
    """Tickers whose corporate actions matter: ``tickers`` (default: every symbol with ingested bars) and the
    names they traded under before. Call after renames are stored."""
    if tickers is None:
        ingested = select(W.symbol_id).where(W.dataset == BarDataset.DAILY).distinct()
        tickers = list(conn.execute(select(Symbol.ticker).where(Symbol.id.in_(ingested))).scalars())
    old_names: dict[str, set[str]] = {}
    for old, new in conn.execute(
        select(A.symbol, A.other_symbol).where(A.action_type == "name_change", A.other_symbol.is_not(None))
    ).all():
        old_names.setdefault(new, set()).add(old)
    out: set[str] = set()
    todo = list(tickers)
    while todo:
        t = todo.pop()
        if t not in out:
            out.add(t)
            todo.extend(old_names.get(t, ()))
    return out


def link_actions(conn: Connection) -> int:
    """Point ``symbol_id`` of every action at the entity holding the bars, following ticker changes."""
    renames: dict[str, list[tuple[date, str]]] = {}
    stmt = select(A.symbol, A.other_symbol, A.ex_date).where(A.action_type == "name_change", A.other_symbol.is_not(None))
    for old, new, day in conn.execute(stmt).all():
        renames.setdefault(old, []).append((day, new))
    if not renames:
        return 0
    actions = conn.execute(
        select(A.id, A.symbol, A.ex_date, A.symbol_id).where(A.symbol.in_(sorted(renames)), A.action_type != "name_change")
    ).all()
    target = {aid: current_symbol(sym, ex, renames) for aid, sym, ex, _ in actions}
    ids = dict(conn.execute(select(Symbol.ticker, Symbol.id).where(Symbol.ticker.in_(sorted(set(target.values()))))).all())
    moves = [
        {"b_id": aid, "b_sid": ids[target[aid]]}
        for aid, _, _, sid in actions
        if target[aid] in ids and ids[target[aid]] != sid
    ]
    _execute_many(conn, update(A).where(A.id == bindparam("b_id")).values(symbol_id=bindparam("b_sid")), moves)
    return len(moves)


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

    Run after bars are ingested: cash dividends need the raw close before the ex date, spin-offs also the
    new security's first open, and splits are checked against the price move they claim to explain.
    """
    prev_close = (
        select(B.close)
        .where(B.symbol_id == A.symbol_id, B.feed == feed, B.session_date < A.ex_date)
        .order_by(B.session_date.desc())
        .limit(1)
        .lateral("p")
    )

    def _first_open(name: str, base: Any) -> Any:
        return (
            base.where(
                B.feed == feed,
                B.session_date.between(A.ex_date, A.ex_date + literal(7)),
            )
            .order_by(B.session_date)
            .limit(1)
            .lateral(name)
        )

    ex_open = _first_open("x", select(B.open).where(B.symbol_id == A.symbol_id))
    other_open = _first_open(
        "o", select(B.open).join(Symbol, Symbol.id == B.symbol_id).where(Symbol.ticker == A.other_symbol)
    )
    # Alpaca files most stock dividends a second time as a cash dividend with the same rate.
    stock = aliased(A)
    is_stock_dividend_copy = and_(
        A.action_type == "cash_dividend",
        exists().where(
            stock.action_type == "stock_dividend",
            stock.symbol == A.symbol,
            stock.ex_date == A.ex_date,
            func.abs(stock.rate - A.rate) < 1e-3,
        ),
    )
    stmt = (
        select(
            A.id, A.action_type, A.old_rate, A.new_rate, A.rate, prev_close.c.close, ex_open.c.open, other_open.c.open,
            is_stock_dividend_copy, A.symbol_id, A.ex_date,
        )
        .select_from(A)
        .outerjoin(prev_close, true())
        .outerjoin(ex_open, true())
        .outerjoin(other_open, and_(true(), A.action_type == "spin_off"))
        .where(A.ex_date.between(start, end))
    )
    factors: dict[str, tuple[float, float] | None] = {}
    explained: set[tuple[int, date]] = set()
    unvalued: list[tuple[str, tuple[int, date], float | None, float | None]] = []
    for aid, atype, old_rate, new_rate, rate, close, opened, spun, is_copy, sid, day in conn.execute(stmt).all():
        f = None if is_copy else event_factors(
            atype, old_rate=old_rate, new_rate=new_rate, rate=rate, prev_close=close, ex_open=opened, spin_off_price=spun
        )
        factors[aid] = f
        if f and atype != "cash_dividend":
            explained.add((sid, day))
        elif f is None and is_unvalued_spin_off(atype, old_rate, new_rate):
            unvalued.append((aid, (sid, day), close, opened))
    # At most one action per symbol and day may claim the overnight drop.
    for aid, key, close, opened in unvalued:
        if key not in explained and (f := gap_factors(close, opened)):
            factors[aid] = f
            explained.add(key)
    updates = [{"b_id": aid, "b_pf": f[0] if f else None, "b_vf": f[1] if f else None} for aid, f in factors.items()]
    set_factors = (
        update(A)
        .where(A.id == bindparam("b_id"))
        .values(price_factor=bindparam("b_pf"), volume_factor=bindparam("b_vf"))
    )
    _execute_many(conn, set_factors, updates)
    return len(updates)


def last_closed_date(now: datetime | None = None) -> date:
    """Latest calendar date whose regular session (16:00 ET) closed at least ``SIP_DELAY`` ago."""
    ny = (now or datetime.now(UTC)).astimezone(NY) - SIP_DELAY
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
    gap: tuple[date, date], sessions: Sequence[date], cal: tuple[date | None, date | None]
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


def missing_coverage(  # noqa: PLR0913
    conn: Connection,
    tickers: Sequence[str],
    start: date,
    end: date,
    *,
    feed: Feed = Feed.SIP,
    dataset: BarDataset = BarDataset.DAILY,
    now: datetime | None = None,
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
        .where(W.feed == feed, W.dataset == dataset, Symbol.ticker.in_(tickers), W.end_date >= start, W.start_date <= end)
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
