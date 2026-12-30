"""Alpaca REST fetch only (no DB writes): bars, calendar rows, inactive assets, corporate actions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from shunya.enums import Feed

NY = ZoneInfo("America/New_York")
# SIP is delayed 15 minutes on the free plan; requests must end before that.
SIP_DELAY = timedelta(minutes=16)
SIP_HISTORY_START = date(2016, 1, 1)
BAR_CHUNK = 100
# Alpaca limits the corporate-actions date range per request (assumed 90 days; needs-paper-verification).
CA_WINDOW_DAYS = 90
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

    Paper keys work on the regular market-data endpoints.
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
        build_stock_historical_data_client(st),
        build_corporate_actions_client(st),
    )


def _chunks(seq: Sequence[str], n: int) -> Iterable[Sequence[str]]:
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


def fetch_daily_bars(
    data_client: Any,
    tickers: Sequence[str],
    start: date,
    end: date,
    *,
    feed: Feed = Feed.SIP,
    now: Optional[datetime] = None,
    chunk: int = BAR_CHUNK,
    on_invalid: Callable[[str], None] = lambda _symbol: None,
) -> Iterable[tuple[Sequence[str], list[BarRow]]]:
    """Yield ``(chunk_tickers, rows)`` of raw daily bars, chunked by symbols (alpaca-py paginates dates).

    Symbols Alpaca rejects go to ``on_invalid`` and yield no rows; the rest of their chunk is still fetched.
    """
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    s, e = bar_request_bounds(start, end, now=now)
    if e <= s:
        return

    def _fetch(symbols: list[str]) -> Mapping[str, Any]:
        req = StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=TimeFrame.Day,
            start=s,
            end=e,
            adjustment=Adjustment.RAW,
            feed=DataFeed(feed),
        )
        return data_client.get_stock_bars(req).data

    for part in _chunks(list(tickers), chunk):
        data = _bars_without_invalid_symbols(_fetch, part, on_invalid)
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
    corp_client: Any, start: date, end: date, *, symbols: Optional[Sequence[str]] = None
) -> Iterable[list[tuple]]:
    """Yield action rows per ``CA_WINDOW_DAYS`` window (all types; all symbols unless ``symbols``)."""
    from alpaca.data.requests import CorporateActionsRequest

    lo = start
    while lo <= end:
        hi = min(lo + timedelta(days=CA_WINDOW_DAYS - 1), end)
        req = CorporateActionsRequest(symbols=list(symbols) if symbols else None, start=lo, end=hi)
        yield flatten_actions(corp_client.get_corporate_actions(req))
        lo = hi + timedelta(days=1)
