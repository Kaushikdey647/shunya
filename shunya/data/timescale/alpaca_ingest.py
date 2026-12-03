"""Alpaca daily-bar ingest into ``alpaca_bars_daily`` (``shunya-timescale ingest-bars`` / ``update-daily``).

Raw (``adjustment=raw``) SIP daily bars, the trading calendar, corporate actions and per-event
adjustment factors. Symbols without bars are reported as data (``empty``), never as errors; coverage
and ``symbols.has_alpaca_data`` are refreshed from what was stored (``refresh_symbol_data_coverage``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from shunya.data.adjustments import event_factors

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

UPSERT_BARS_SQL = """
INSERT INTO alpaca_bars_daily (symbol_id, session_date, feed, open, high, low, close, volume, vwap, trade_count)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (symbol_id, session_date, feed) DO UPDATE SET
    open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low, close = EXCLUDED.close,
    volume = EXCLUDED.volume, vwap = EXCLUDED.vwap, trade_count = EXCLUDED.trade_count,
    ingested_at = now()
"""

UPSERT_ACTION_SQL = """
INSERT INTO alpaca_corporate_actions (
    id, action_type, symbol, symbol_id, other_symbol, ex_date, process_date, record_date, payable_date,
    old_rate, new_rate, rate, special, payload
) VALUES (%s, %s, %s, (SELECT id FROM symbols WHERE ticker = %s), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
ON CONFLICT (id) DO UPDATE SET
    action_type = EXCLUDED.action_type, symbol = EXCLUDED.symbol, symbol_id = EXCLUDED.symbol_id,
    other_symbol = EXCLUDED.other_symbol, ex_date = EXCLUDED.ex_date, process_date = EXCLUDED.process_date,
    record_date = EXCLUDED.record_date, payable_date = EXCLUDED.payable_date, old_rate = EXCLUDED.old_rate,
    new_rate = EXCLUDED.new_rate, rate = EXCLUDED.rate, special = EXCLUDED.special,
    payload = EXCLUDED.payload, ingested_at = now()
"""

_FACTOR_INPUT_SQL = """
SELECT a.id, a.action_type, a.old_rate, a.new_rate, a.rate, p.close
FROM alpaca_corporate_actions a
LEFT JOIN LATERAL (
    SELECT b.close FROM alpaca_bars_daily b
    WHERE b.symbol_id = a.symbol_id AND b.feed = %s AND b.session_date < a.ex_date
    ORDER BY b.session_date DESC LIMIT 1
) p ON true
WHERE a.ex_date BETWEEN %s AND %s
"""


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


def _chunks(seq: Sequence[str], n: int) -> Iterable[Sequence[str]]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def fetch_daily_bars(
    data_client: Any,
    tickers: Sequence[str],
    start: date,
    end: date,
    *,
    feed: str = "sip",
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


def sync_calendar(cur: Any, trading_client: Any, start: date, end: date) -> int:
    """Upsert Alpaca ``/v2/calendar`` sessions (naive Eastern open/close) into ``market_sessions``."""
    from alpaca.trading.requests import GetCalendarRequest

    days = trading_client.get_calendar(GetCalendarRequest(start=start, end=end))
    rows = [(d.date, d.open.replace(tzinfo=NY), d.close.replace(tzinfo=NY)) for d in days]
    cur.executemany(
        """
        INSERT INTO market_sessions (session_date, open_at, close_at) VALUES (%s, %s, %s)
        ON CONFLICT (session_date) DO UPDATE SET open_at = EXCLUDED.open_at, close_at = EXCLUDED.close_at
        """,
        rows,
    )
    return len(rows)


def last_closed_sessions(cur: Any, n: int, *, now: Optional[datetime] = None) -> List[date]:
    """The latest ``n`` sessions whose close is at least ``SIP_DELAY`` ago, ascending."""
    now = now or datetime.now(timezone.utc)
    cur.execute(
        "SELECT session_date FROM market_sessions WHERE close_at + %s <= %s ORDER BY session_date DESC LIMIT %s",
        (SIP_DELAY, now, int(n)),
    )
    return sorted(r[0] for r in cur.fetchall())


def closed_session_dates(cur: Any, start: date, end: date, *, now: Optional[datetime] = None) -> set[date]:
    """Calendar sessions in ``[start, end]`` that are finished and past the SIP delay (partial bars excluded)."""
    now = now or datetime.now(timezone.utc)
    cur.execute(
        "SELECT session_date FROM market_sessions "
        "WHERE session_date BETWEEN %s AND %s AND close_at + %s <= %s",
        (start, end, SIP_DELAY, now),
    )
    return {r[0] for r in cur.fetchall()}


# --- symbols ----------------------------------------------------------------------------------


def alpaca_inactive_assets(trading_client: Any) -> Dict[str, tuple[str, str]]:
    """``symbol -> (asset id, name)`` for inactive (delisted) US equities."""
    from alpaca.trading.enums import AssetClass, AssetStatus
    from alpaca.trading.requests import GetAssetsRequest

    assets = trading_client.get_all_assets(
        GetAssetsRequest(status=AssetStatus.INACTIVE, asset_class=AssetClass.US_EQUITY)
    )
    return {str(a.symbol).upper(): (str(a.id), str(a.name or "")) for a in assets}


def add_inactive_assets(cur: Any, assets: Mapping[str, tuple[str, str]]) -> int:
    """Insert delisted tickers (``active=false``, ``alpaca_asset_id`` as identity); never touch tradable rows.

    A ticker already in ``symbols`` keeps its row, so a reused ticker is not split into two entities
    (known gap: an old issuer's bars share the row of the current holder).
    """
    rows = [(sym, name or None, aid) for sym, (aid, name) in assets.items()]
    cur.executemany(
        """
        INSERT INTO symbols (ticker, name, alpaca_asset_id, active) VALUES (%s, %s, %s, false)
        ON CONFLICT (ticker) DO UPDATE SET alpaca_asset_id = EXCLUDED.alpaca_asset_id
        WHERE NOT symbols.is_alpaca_tradable AND symbols.alpaca_asset_id IS NULL
        """,
        rows,
    )
    return len(rows)


def symbols_to_ingest(cur: Any, scope: str, *, limit: Optional[int] = None, offset: int = 0) -> Dict[str, int]:
    """``ticker -> symbol_id``: ``tradable`` (live + daily update), ``data`` (has bars) or ``all`` (probe delisted too)."""
    where = {"tradable": "is_alpaca_tradable", "data": "has_alpaca_data", "all": "true"}[scope]
    sql = f"SELECT ticker, id FROM symbols WHERE {where} ORDER BY ticker"
    params: list[int] = []
    if limit is not None:
        sql += " LIMIT %s"
        params.append(int(limit))
    if offset:
        sql += " OFFSET %s"
        params.append(int(offset))
    cur.execute(sql, params)
    return {str(t): int(i) for t, i in cur.fetchall()}


# --- bars -------------------------------------------------------------------------------------


def ingest_bars(
    conn: Any,
    data_client: Any,
    symbol_ids: Mapping[str, int],
    start: date,
    end: date,
    *,
    feed: str = "sip",
    now: Optional[datetime] = None,
    chunk: int = BAR_CHUNK,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Fetch and upsert raw bars (idempotent; late corrections overwrite), then refresh coverage.

    Needs ``market_sessions`` for the range (see :func:`sync_calendar`): bars of sessions not yet
    closed past the SIP delay are dropped. Each chunk commits on its own. ``empty`` lists symbols
    that returned no bars in the range.
    """
    with conn.cursor() as cur:
        closed = closed_session_dates(cur, start, end, now=now)
    tickers = sorted(symbol_ids)
    stats: dict[str, Any] = {"requested": len(tickers), "bars": 0, "empty": []}
    got: set[str] = set()
    for part, rows in fetch_daily_bars(data_client, tickers, start, end, feed=feed, now=now, chunk=chunk):
        kept = [r for r in rows if r.session_date in closed]
        with conn.cursor() as cur:
            cur.executemany(
                UPSERT_BARS_SQL,
                [
                    (symbol_ids[r.ticker], r.session_date, feed, r.open, r.high, r.low, r.close, r.volume, r.vwap, r.trade_count)
                    for r in kept
                ],
            )
        conn.commit()
        got.update(r.ticker for r in kept)
        stats["bars"] += len(kept)
        log(f"bars: {stats['bars']} ({len(got)}/{len(tickers)} symbols)")
    stats["empty"] = [t for t in tickers if t not in got]
    with conn.cursor() as cur:
        cur.execute("SELECT refresh_symbol_data_coverage(%s, %s)", (feed, [symbol_ids[t] for t in sorted(got)]))
    conn.commit()
    return stats


# --- corporate actions ------------------------------------------------------------------------


def _first(row: Mapping[str, Any], *names: str) -> Any:
    for n in names:
        if row.get(n) is not None:
            return row[n]
    return None


def flatten_actions(action_set: Any) -> List[tuple]:
    """alpaca-py ``CorporateActionsSet`` → rows for :data:`UPSERT_ACTION_SQL` (one per action).

    ``symbol`` is the affected (old / source / acquiree) ticker and ``other_symbol`` the new / acquirer one.
    ``ex_date`` falls back to ``effective_date`` then ``process_date``. Actions without an id or any date are skipped.
    """
    import json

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
                    json.dumps(row),
                )
            )
    return out


def fetch_corporate_actions(corp_client: Any, start: date, end: date) -> Iterable[List[tuple]]:
    """Yield action rows per ``CA_WINDOW_DAYS`` window (all symbols, all types)."""
    from alpaca.data.requests import CorporateActionsRequest

    lo = start
    while lo <= end:
        hi = min(lo + timedelta(days=CA_WINDOW_DAYS - 1), end)
        yield flatten_actions(corp_client.get_corporate_actions(CorporateActionsRequest(start=lo, end=hi)))
        lo = hi + timedelta(days=1)


def recompute_factors(cur: Any, start: date, end: date, *, feed: str = "sip") -> int:
    """Set ``price_factor`` / ``volume_factor`` for actions with ``ex_date`` in the range from stored raw bars.

    Run after bars are ingested: cash dividends need the raw close before the ex date.
    """
    cur.execute(_FACTOR_INPUT_SQL, (feed, start, end))
    updates = []
    for aid, atype, old_rate, new_rate, rate, prev_close in cur.fetchall():
        f = event_factors(atype, old_rate=old_rate, new_rate=new_rate, rate=rate, prev_close=prev_close)
        updates.append((f[0] if f else None, f[1] if f else None, aid))
    cur.executemany(
        "UPDATE alpaca_corporate_actions SET price_factor = %s, volume_factor = %s WHERE id = %s", updates
    )
    return len(updates)


def ingest_corporate_actions(
    conn: Any,
    corp_client: Any,
    start: date,
    end: date,
    *,
    feed: str = "sip",
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Upsert actions for ``[start, end]`` (symbols linked by ticker), then recompute factors."""
    n = 0
    for rows in fetch_corporate_actions(corp_client, start, end):
        with conn.cursor() as cur:
            cur.executemany(UPSERT_ACTION_SQL, rows)
        conn.commit()
        n += len(rows)
        log(f"corporate actions: {n}")
    with conn.cursor() as cur:
        refactored = recompute_factors(cur, start, end, feed=feed)
    conn.commit()
    return {"actions": n, "factors": refactored}


# --- daily cron -------------------------------------------------------------------------------


def update_daily(
    conn: Any,
    trading_client: Any,
    data_client: Any,
    corp_client: Any,
    *,
    sessions: int = 5,
    feed: str = "sip",
    now: Optional[datetime] = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Cron job after the close: re-fetch the last ``sessions`` closed sessions for tradable symbols.

    Overwrites late corrections, then pulls corporate actions for the same window and refreshes
    factors and coverage. New tickers need an explicit ``ingest-bars`` backfill first.
    """
    now = now or datetime.now(timezone.utc)
    today = now.astimezone(NY).date()
    with conn.cursor() as cur:
        sync_calendar(cur, trading_client, today - timedelta(days=sessions * 2 + 10), today)
        closed = last_closed_sessions(cur, sessions, now=now)
        if not closed:
            raise RuntimeError("no closed sessions in the calendar window")
        symbol_ids = symbols_to_ingest(cur, "tradable")
    conn.commit()
    start, end = closed[0], closed[-1]
    log(f"update-daily: {start}..{end}, {len(symbol_ids)} symbols")
    stats = ingest_bars(conn, data_client, symbol_ids, start, end, feed=feed, now=now, log=log)
    stats["corporate_actions"] = ingest_corporate_actions(conn, corp_client, start, end, feed=feed, log=log)
    return stats
