"""Alpaca REST fetch only (no DB writes): bars, calendar rows, inactive assets, corporate actions."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, UTC
from typing import Any, NotRequired, TypedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

from shunya.enums import Feed
from shunya.time.cutoffs import PRECLOSE_DELAY, PRECLOSE_LEAD, SIP_DELAY

NY = ZoneInfo("America/New_York")
SIP_HISTORY_START = date(2016, 1, 1)
BAR_CHUNK = 100
FETCH_WORKERS = 4
# Alpaca counts the underlying minute bars against its 10,000-row page: one call serves ~25 symbol-sessions of
# half-hour bars whatever the request shape, so 100 symbols cost ~4 calls per session. More workers do not help
# (measured: the same 3,100 symbol-sessions a minute with 4 and 8), and deriving the bar from the daily one is wrong:
# daily volume includes extended hours, which put it 6% off at the median and over 50% for one bar in twenty.
PRECLOSE_CHUNK = 800
PRECLOSE_COMMIT_SESSIONS = 20
LIQUID_CHUNK = 400
CA_WINDOW_DAYS = 90
# Alpaca files a dividend under its process (pay) date, weeks after the ex date.
CA_PROCESS_LAG_DAYS = 90
_INVALID_SYMBOL = re.compile(r"invalid symbol: ([^\s\"}]+)")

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

# Column order of :func:`flatten_actions` rows.
ACTION_COLUMNS = (
    "id", "action_type", "symbol", "other_symbol", "ex_date", "process_date", "record_date",
    "payable_date", "old_rate", "new_rate", "rate", "special", "payload",
)


class RawBar(TypedDict):
    """One bar as Alpaca's JSON has it (the data client runs with ``raw_data=True``)."""

    t: str
    o: float
    h: float
    l: float  # noqa: E741 — Alpaca's key
    c: float
    v: float
    vw: NotRequired[float]
    n: NotRequired[int]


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
    vwap: float | None
    trade_count: int | None


def session_date_of(ts: datetime) -> date:
    """Alpaca stamps daily bars at the session's midnight Eastern; map back to that date."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return ts.astimezone(NY).date()


def bar_request_bounds(start: date, end: date, *, now: datetime | None = None) -> tuple[datetime, datetime]:
    """``(start, end)`` datetimes for a SIP request; ``end`` is clamped to at least 15 minutes ago."""
    now = now or datetime.now(UTC)
    s = datetime(start.year, start.month, start.day, tzinfo=NY)
    e = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=NY)
    return s, min(e, now - SIP_DELAY)


def alpaca_clients() -> tuple[Any, Any, Any]:
    """``(trading, historical data, corporate actions)`` clients from ``APCA_*`` env keys.

    Paper keys work on the regular market-data endpoints. The data client returns raw dicts: building
    a pydantic model per bar dominates a multi-year ingest. Rate-limited requests wait out the minute.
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
        build_stock_historical_data_client(st, raw_data=True, retry_wait_seconds=15),
        build_corporate_actions_client(st, retry_wait_seconds=15),
    )


def _chunks(seq: Sequence[Any], n: int) -> Iterable[Sequence[Any]]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def _bars_without_invalid_symbols(
    fetch: Callable[[list[str]], Mapping[str, Any]], symbols: Sequence[str], on_invalid: Callable[[str], None]
) -> Mapping[str, Any]:
    """``fetch(symbols)``, dropping each symbol Alpaca rejects.

    One malformed symbol fails the whole request (400 ``invalid symbol: X``, one symbol per error).
    """
    from alpaca.common.exceptions import APIError

    left = list(symbols)
    while left:
        try:
            return fetch(left)
        except APIError as exc:
            m = _INVALID_SYMBOL.search(str(exc))
            if m is None or m.group(1) not in left:
                raise
            left.remove(m.group(1))
            on_invalid(m.group(1))
    return {}


def _bar_requests(
    data_client: Any,
    requests: Sequence[tuple[Sequence[str], datetime, datetime]],
    timeframe: Any,
    feed: Feed,
    on_invalid: Callable[[str], None],
) -> Iterable[Mapping[str, Sequence[RawBar]]]:
    """Raw bars of each ``(symbols, start, end)`` request in order, fetched :data:`FETCH_WORKERS` at a time."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest

    def _one(request: tuple[Sequence[str], datetime, datetime]) -> Mapping[str, Any]:
        symbols, s, e = request

        def _fetch(left: list[str]) -> Mapping[str, Any]:
            return data_client.get_stock_bars(
                StockBarsRequest(
                    symbol_or_symbols=left, timeframe=timeframe, start=s, end=e,
                    adjustment=Adjustment.RAW, feed=DataFeed(feed),
                )
            )

        return _bars_without_invalid_symbols(_fetch, symbols, on_invalid)

    with ThreadPoolExecutor(FETCH_WORKERS) as pool:
        # Bounded batches: a slow database must not let fetched bars pile up in memory.
        for batch in _chunks(requests, FETCH_WORKERS * 2):
            yield from pool.map(_one, batch)


def _raw_time(bar: RawBar) -> datetime:
    return datetime.fromisoformat(str(bar["t"]).replace("Z", "+00:00"))


def _bar_row(ticker: str, day: date, bar: RawBar) -> BarRow:
    """Raw Alpaca bar → :class:`BarRow`; JSON gives whole prices as ints."""
    o, h, lo, c, v = (float(bar[k]) for k in ("o", "h", "l", "c", "v"))
    vw, n = bar.get("vw"), bar.get("n")
    return BarRow(ticker, day, o, h, lo, c, v, None if vw is None else float(vw), None if n is None else int(n))


def fetch_daily_bars(  # noqa: PLR0913
    data_client: Any,
    tickers: Sequence[str],
    start: date,
    end: date,
    *,
    feed: Feed = Feed.SIP,
    now: datetime | None = None,
    chunk: int = BAR_CHUNK,
    on_invalid: Callable[[str], None] = lambda _symbol: None,
) -> Iterable[tuple[Sequence[str], list[BarRow]]]:
    """Yield ``(chunk_tickers, rows)`` of raw daily bars, chunked by symbols (alpaca-py paginates dates).

    ``data_client`` must return raw responses (see :func:`alpaca_clients`). Symbols Alpaca rejects go to
    ``on_invalid`` and yield no rows; the rest of their chunk is still fetched.
    """
    from alpaca.data.timeframe import TimeFrame

    s, e = bar_request_bounds(start, end, now=now)
    if e <= s:
        return
    parts = list(_chunks(list(tickers), chunk))
    results = _bar_requests(data_client, [(p, s, e) for p in parts], TimeFrame.Day, feed, on_invalid)
    for part, data in zip(parts, results, strict=True):
        yield part, [
            _bar_row(sym, session_date_of(_raw_time(b)), b)
            for sym, bars in data.items()
            for b in bars
        ]


def preclose_cutoff(close_at: datetime) -> datetime:
    """Last instant a ``close``-mode signal may see: 30 minutes before the close (15:30 ET, 12:30 on half days).

    The bar is complete 15 minutes later when the free SIP plan serves it, before Alpaca's CLS cutoff at 15:50 ET.
    """
    return close_at - PRECLOSE_LEAD


def aggregate_intraday(ticker: str, day: date, bars: Sequence[RawBar]) -> BarRow | None:
    """One daily-shaped bar from time-ordered intraday bars; ``None`` without any volume."""
    bars = [b for b in bars if b["v"] > 0]
    if not bars:
        return None
    volume = sum(b["v"] for b in bars)
    return _bar_row(
        ticker,
        day,
        {
            "t": bars[0]["t"], "o": bars[0]["o"], "h": max(b["h"] for b in bars), "l": min(b["l"] for b in bars), "c": bars[-1]["c"],
            "v": volume, "vw": sum((b.get("vw") or b["c"]) * b["v"] for b in bars) / volume,
            "n": sum(b.get("n") or 0 for b in bars),
        },
    )


def fetch_preclose_bars(  # noqa: PLR0913
    data_client: Any,
    tickers: Sequence[str],
    sessions: Sequence[tuple[date, datetime, datetime]],
    *,
    feed: Feed = Feed.SIP,
    now: datetime | None = None,
    on_invalid: Callable[[str], None] = lambda _symbol: None,
) -> Iterable[tuple[list[date], list[BarRow]]]:
    """Yield ``(sessions, rows)`` of bars aggregated from the open up to :func:`preclose_cutoff`.

    ``sessions`` are ``(date, open_at, close_at)``; those whose cutoff is not yet past the SIP delay are
    skipped. Requests are one session each, so extended-hours bars are never downloaded.
    """
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    now = now or datetime.now(UTC)
    due = [(d, o, preclose_cutoff(c)) for d, o, c in sessions if preclose_cutoff(c) + PRECLOSE_DELAY <= now]
    parts = list(_chunks(list(tickers), PRECLOSE_CHUNK))
    # ``end`` is inclusive on bar start times: stop just before the bar that opens at the cutoff.
    requests = [(p, o, cut - timedelta(seconds=1)) for _, o, cut in due for p in parts]
    half_hour = TimeFrame(30, TimeFrameUnit.Minute)
    results = iter(_bar_requests(data_client, requests, half_hour, feed, on_invalid))
    for batch in _chunks(due, PRECLOSE_COMMIT_SESSIONS):
        rows = []
        for day, _, _ in batch:
            for _part in parts:
                rows += [r for sym, bars in next(results).items() if (r := aggregate_intraday(sym, day, bars))]
        yield [d for d, _, _ in batch], rows


def liquid_symbols(  # noqa: PLR0913
    data_client: Any, tickers: Sequence[str], start: date, end: date, *, top: int, now: datetime | None = None
) -> list[str]:
    """Symbols among the ``top`` by dollar volume in any calendar month of the range (monthly SIP bars).

    Delisted names qualify through the months they traded, so the choice does not depend on today's listings.
    """
    from alpaca.data.timeframe import TimeFrame

    s, e = bar_request_bounds(start, end, now=now)
    months: dict[str, list[tuple[float, str]]] = {}
    parts = list(_chunks(list(tickers), LIQUID_CHUNK))
    for data in _bar_requests(data_client, [(p, s, e) for p in parts], TimeFrame.Month, Feed.SIP, lambda _s: None):
        for sym, bars in data.items():
            for b in bars:
                months.setdefault(str(b["t"])[:7], []).append((float(b.get("vw") or b["c"]) * b["v"], sym))
    return sorted({sym for ranked in months.values() for _, sym in sorted(ranked, reverse=True)[:top]})


def fetch_calendar_rows(trading_client: Any, start: date, end: date) -> list[dict[str, Any]]:
    """Alpaca ``/v2/calendar`` sessions as dicts ready for ``market_sessions`` upsert."""
    from alpaca.trading.requests import GetCalendarRequest

    days = trading_client.get_calendar(GetCalendarRequest(start=start, end=end))
    return [
        {"session_date": d.date, "open_at": d.open.replace(tzinfo=NY), "close_at": d.close.replace(tzinfo=NY)}
        for d in days
    ]


def raw_us_equity_assets(trading_client: Any, status: str) -> list[Mapping[str, Any]]:
    """Raw ``/v2/assets`` rows (``status`` = ``active``/``inactive``).

    Bypasses ``TradingClient.get_all_assets``: its pydantic ``Exchange`` enum rejects new venues (e.g. ``TXSE``)
    and fails the whole list.
    """
    return trading_client.get("/assets", {"status": status, "asset_class": "us_equity"})


def alpaca_inactive_assets(trading_client: Any) -> dict[str, tuple[str, str]]:
    """``symbol -> (asset id, name)`` for inactive (delisted) US equities."""
    return {
        str(a["symbol"]).upper(): (str(a["id"]), str(a.get("name") or ""))
        for a in raw_us_equity_assets(trading_client, "inactive")
    }


def _first(row: Mapping[str, Any], *names: str) -> Any:
    for n in names:
        if row.get(n) is not None:
            return row[n]
    return None


def flatten_actions(action_set: Any) -> list[tuple]:
    """alpaca-py ``CorporateActionsSet`` → row tuples (one per action).

    ``symbol`` is the affected (old / source / acquiree) ticker and ``other_symbol`` the new / acquirer one.
    ``ex_date`` falls back to ``effective_date`` then ``process_date``. Actions without an id or any date are skipped.
    Columns follow :data:`ACTION_COLUMNS`.
    """
    out: list[tuple] = []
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
    corp_client: Any,
    start: date,
    end: date,
    *,
    symbols: Sequence[str] | None = None,
    renames_only: bool = False,
) -> Iterable[list[tuple]]:
    """Yield action rows per ``CA_WINDOW_DAYS`` window (all symbols unless ``symbols``)."""
    from alpaca.data.enums import CorporateActionsType
    from alpaca.data.requests import CorporateActionsRequest

    types = [CorporateActionsType.NAME_CHANGE] if renames_only else None

    span = timedelta(days=CA_WINDOW_DAYS)
    starts = [start + i * span for i in range((end - start) // span + 1)]

    def _fetch(lo: date) -> list[tuple]:
        hi = min(lo + span - timedelta(days=1), end)
        # The SDK's default limit of 1000 is a total, not a page size: it silently drops the rest of the window.
        req = CorporateActionsRequest(
            symbols=list(symbols) if symbols else None, types=types, start=lo, end=hi, limit=None
        )
        return flatten_actions(corp_client.get_corporate_actions(req))

    with ThreadPoolExecutor(FETCH_WORKERS) as pool:
        yield from pool.map(_fetch, starts)
