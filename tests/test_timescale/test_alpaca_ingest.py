"""Alpaca ingest with real alpaca-py models and fake clients/connections (no network, no database)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, UTC
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.models.corporate_actions import CorporateActionsSet
from alpaca.data.timeframe import TimeFrameUnit

from shunya.data.timescale import alpaca_fetch as af, alpaca_ingest as ai, alpaca_write as aw
from tests.sa_fake import FakeConnection, FakeEngine

# Alpaca stamps daily bars at the session's midnight Eastern (05:00Z in winter).
_BARS_RAW = {
    "AAPL": [
        {"t": "2024-01-03T05:00:00Z", "o": 187.15, "h": 188.44, "l": 183.89, "c": 184.25, "v": 58414460, "n": 656956, "vw": 185.5},
        {"t": "2024-01-04T05:00:00Z", "o": 182.15, "h": 183.09, "l": 180.88, "c": 181.91, "v": 71983570, "n": 666780, "vw": 181.9},
    ],
    "MSFT": [
        {"t": "2024-01-04T05:00:00Z", "o": 383.18, "h": 383.18, "l": 379.0, "c": 380.37, "v": 20000000, "n": 400000, "vw": 381.0},
    ],
}


class _DataClient:
    def __init__(self) -> None:
        self.requests: list = []

    def get_stock_bars(self, req: Any) -> dict:  # a ``raw_data=True`` client returns plain dicts
        self.requests.append(req)
        syms = req.symbol_or_symbols
        return {s: _BARS_RAW[s] for s in syms if s in _BARS_RAW}


def _bar_rows(conn: FakeConnection, table: str = "alpaca_bars_daily") -> list[dict]:
    """Bars written by the array upserts, one dict per row."""
    names = ("symbol_id", "session_date", "feed", "open", "high", "low", "close", "volume", "vwap", "trade_count")
    return [
        dict(zip(names, row, strict=True))
        for _, _, p in conn.calls(f"INSERT INTO {table} ")
        for row in zip(*(p[n] for n in names), strict=True)
    ]


def test_session_date_of_maps_to_exchange_date() -> None:
    assert ai.session_date_of(datetime(2024, 1, 3, 5, tzinfo=UTC)) == date(2024, 1, 3)
    assert ai.session_date_of(datetime(2024, 7, 3, 4, tzinfo=UTC)) == date(2024, 7, 3)  # EDT


def test_bar_request_end_is_clamped_to_sip_delay() -> None:
    now = datetime(2024, 1, 5, 21, 0, tzinfo=UTC)
    _, end = ai.bar_request_bounds(date(2024, 1, 1), date(2024, 1, 5), now=now)
    assert end == now - timedelta(minutes=16)
    _, end = ai.bar_request_bounds(date(2024, 1, 1), date(2024, 1, 3), now=now)
    assert end == datetime(2024, 1, 3, 23, 59, 59, tzinfo=ai.NY)  # old enough: not clamped


def test_fetch_daily_bars_requests_raw_sip_and_chunks() -> None:
    client = _DataClient()
    now = datetime(2024, 2, 1, tzinfo=UTC)
    out = list(ai.fetch_daily_bars(client, ["AAPL", "MSFT", "ZZZZ"], date(2024, 1, 1), date(2024, 1, 31), now=now, chunk=2))
    assert sorted(len(r.symbol_or_symbols) for r in client.requests) == [1, 2]
    req = client.requests[0]
    assert req.feed == DataFeed.SIP and req.adjustment == Adjustment.RAW
    assert req.timeframe.unit == TimeFrameUnit.Day
    rows = [r for _, rs in out for r in rs]
    aapl = [r for r in rows if r.ticker == "AAPL"]
    assert [r.session_date for r in aapl] == [date(2024, 1, 3), date(2024, 1, 4)]
    assert (aapl[0].vwap, aapl[0].trade_count) == (185.5, 656956)


def test_ingest_bars_skips_open_session_reports_empty_and_refreshes_coverage() -> None:
    # Only the 3rd is a closed session in the calendar; the 4th is still open / inside the SIP delay.
    conn = FakeEngine({"FROM market_sessions": [(date(2024, 1, 3),)]})
    ids = {"AAPL": 1, "MSFT": 2, "ZZZZ": 3}
    stats = ai.ingest_bars(
        conn, _DataClient(), ids, date(2024, 1, 3), date(2024, 1, 4),
        now=datetime(2024, 1, 4, 15, tzinfo=UTC), log=lambda m: None,
    )
    assert _bar_rows(conn) == [
        {
            "symbol_id": 1, "session_date": date(2024, 1, 3), "feed": "sip", "open": 187.15, "high": 188.44,
            "low": 183.89, "close": 184.25, "volume": 58414460, "vwap": 185.5, "trade_count": 656956,
        }
    ]
    assert stats["bars"] == 1
    assert stats["empty"] == ["MSFT", "ZZZZ"]
    (_, _, params), = conn.calls("SELECT refresh_symbol_data_coverage")
    assert list(params.values()) == ["sip", [1]]


ID_s1 = "00000000-0000-0000-0000-000000000001"
ID_d1 = "00000000-0000-0000-0000-000000000002"
ID_o1 = "00000000-0000-0000-0000-000000000003"
ID_m1 = "00000000-0000-0000-0000-000000000004"
_CA_RAW = {
    "forward_splits": [
        {"id": "00000000-0000-0000-0000-000000000001", "symbol": "NVDA", "cusip": "x", "new_rate": 10, "old_rate": 1, "process_date": "2024-06-10", "ex_date": "2024-06-10"}
    ],
    "cash_dividends": [
        {"id": "00000000-0000-0000-0000-000000000002", "symbol": "AAPL", "cusip": "x", "rate": 0.24, "special": False, "foreign": False,
         "process_date": "2024-02-15", "ex_date": "2024-02-09"}
    ],
    "spin_offs": [
        {"id": "00000000-0000-0000-0000-000000000003", "source_symbol": "GE", "source_cusip": "x", "source_rate": 1, "new_symbol": "GEV", "new_cusip": "y",
         "new_rate": 0.25, "process_date": "2024-04-02", "ex_date": "2024-04-02"}
    ],
    "cash_mergers": [
        {"id": "00000000-0000-0000-0000-000000000004", "acquirer_symbol": "ACQ", "acquirer_cusip": "x", "acquiree_symbol": "TGT", "acquiree_cusip": "y",
         "rate": 12.5, "process_date": "2024-03-01", "effective_date": "2024-03-04"}
    ],
}


def test_flatten_actions_maps_symbols_dates_and_rates() -> None:
    rows = {r[0]: r for r in ai.flatten_actions(CorporateActionsSet(_CA_RAW))}
    rows = {k: dict(zip(ai.ACTION_COLUMNS, r, strict=False)) for k, r in rows.items()}
    s1, d1, o1, m1 = rows[ID_s1], rows[ID_d1], rows[ID_o1], rows[ID_m1]
    assert (s1["action_type"], s1["symbol"], s1["other_symbol"], s1["ex_date"]) == ("forward_split", "NVDA", None, "2024-06-10")
    assert (s1["old_rate"], s1["new_rate"]) == (1, 10) and s1["payload"]["id"] == ID_s1
    assert d1["action_type"] == "cash_dividend" and d1["rate"] == 0.24 and d1["special"] is False
    assert o1["symbol"] == "GE" and o1["other_symbol"] == "GEV" and (o1["old_rate"], o1["new_rate"]) == (1, 0.25)
    assert m1["symbol"] == "TGT" and m1["other_symbol"] == "ACQ" and m1["ex_date"] == "2024-03-04" and m1["rate"] == 12.5


def test_upsert_actions_links_symbol_ids_by_ticker() -> None:
    conn = FakeConnection({"SELECT symbols.ticker, symbols.id": [("NVDA", 7)]})
    ai.upsert_actions(conn, ai.flatten_actions(CorporateActionsSet(_CA_RAW)))
    (_, sql, rows), = conn.calls("INSERT INTO alpaca_corporate_actions")
    by_id = {r["id"]: r for r in rows}
    assert by_id[ID_s1]["symbol_id"] == 7 and by_id[ID_d1]["symbol_id"] is None
    assert "ON CONFLICT (id) DO UPDATE" in sql
    ai.upsert_actions(conn, [])  # empty batch: no statement
    assert len(conn.calls("INSERT INTO alpaca_corporate_actions")) == 1


def test_fetch_corporate_actions_windows() -> None:
    seen: list = []
    limits: set = set()

    def get(req: Any) -> CorporateActionsSet:
        seen.append((req.start, req.end))
        limits.add(req.limit)
        return CorporateActionsSet({})

    client = SimpleNamespace(get_corporate_actions=get)
    list(ai.fetch_corporate_actions(client, date(2024, 1, 1), date(2024, 7, 1)))
    seen.sort()  # windows are fetched in parallel
    assert limits == {None}  # the SDK default stops after 1000 actions in total
    assert seen[0] == (date(2024, 1, 1), date(2024, 3, 30))
    assert seen[-1][1] == date(2024, 7, 1)
    assert all(b == a + timedelta(days=1) for (_, a), (b, _) in zip(seen, seen[1:], strict=False))


def test_recompute_factors_uses_prev_close_for_cash_dividends() -> None:
    day = date(2023, 5, 1)
    conn = FakeConnection(
        {
            "FROM alpaca_corporate_actions": [
                # id, type, old rate, new rate, cash, close before ex, open on ex, first open of the spin-off, duplicate, symbol, ex date
                ("s1", "forward_split", 1.0, 4.0, None, 500.0, 126.0, None, False, 1, day),
                ("d1", "cash_dividend", None, None, 1.0, 100.0, 99.0, None, False, 2, day),
                ("d2", "cash_dividend", None, None, 1.0, None, None, None, False, 3, day),  # no prior bar
                ("o1", "spin_off", 1.0, 0.25, None, 160.0, 130.0, 128.0, False, 4, day),  # GE / GEV: 0.25 * 128 paid out
                ("o2", "spin_off", 1.0, 0.25, None, 160.0, 130.0, None, False, 5, day),  # no bars of the new security: the gap
                ("o3", "reverse_split", 1.0, 0.5, None, 160.0, 130.0, None, False, 5, day),  # same spin-off again
                ("d3", "cash_dividend", None, None, 1.1, 4.62, 4.24, None, True, 6, day),  # copy of a stock dividend
            ]
        }
    )
    assert ai.recompute_factors(conn, date(2020, 1, 1), date(2024, 1, 1)) == 7
    (_, _, updates), = conn.calls("UPDATE alpaca_corporate_actions")
    assert [(u["b_pf"], u["b_vf"], u["b_id"]) for u in updates] == [
        (0.25, 4.0, "s1"), (0.99, 1.0, "d1"), (None, None, "d2"), (0.8, 1.0, "o1"), (0.8125, 1.0, "o2"),
        (None, None, "o3"),
        (None, None, "d3"),
    ]


def test_add_inactive_assets_never_overrides_tradable() -> None:
    conn = FakeConnection()
    ai.add_inactive_assets(conn, {"OLD": ("id1", "Old Corp")})
    (_, sql, rows), = conn.calls("INSERT INTO symbols")
    assert rows == [{"ticker": "OLD", "name": "Old Corp", "alpaca_asset_id": "id1", "active": False}]
    assert "NOT symbols.is_alpaca_tradable" in sql


def test_update_daily_window_and_order() -> None:
    now = datetime(2024, 1, 5, 22, 0, tzinfo=UTC)  # Fri after the close
    cal = [SimpleNamespace(date=date(2024, 1, d), open=datetime(2024, 1, d, 9, 30), close=datetime(2024, 1, d, 16, 0)) for d in (3, 4, 5)]
    trading = SimpleNamespace(get_calendar=lambda req: cal)
    corp_reqs: list = []
    corp = SimpleNamespace(get_corporate_actions=lambda req: (corp_reqs.append((req.start, req.end)), CorporateActionsSet({}))[1])
    conn = FakeEngine(
        {
            "SELECT market_sessions.session_date, market_sessions.open_at": [],  # pre-close bars: nothing due
            "WHERE market_sessions.close_at": [(date(2024, 1, 5),), (date(2024, 1, 4),), (date(2024, 1, 3),)],
            "SELECT symbols.ticker, symbols.id FROM symbols": [("AAPL", 1)],
            "WHERE market_sessions.session_date BETWEEN": [(date(2024, 1, 3),), (date(2024, 1, 4),)],
        }
    )
    stats = ai.update_daily(conn, trading, _DataClient(), corp, sessions=3, now=now, log=lambda m: None)
    # Dividends are filed under their pay date, so the request runs past the window.
    assert corp_reqs[0][0] == date(2024, 1, 3) and corp_reqs[-1][1] == date(2024, 1, 5) + timedelta(days=90)
    assert stats["bars"] == 2 and stats["empty"] == []
    kinds = [e[1].split(" (")[0] for e in conn.log]
    assert kinds.index("INSERT INTO market_sessions") < kinds.index("INSERT INTO alpaca_bars_daily")


class _RejectingClient(_DataClient):
    """Alpaca fails the whole request and names one malformed symbol per error."""

    def get_stock_bars(self, req: Any) -> dict:
        bad = next((s for s in req.symbol_or_symbols if "-" in s), None)
        if bad:
            raise APIError(f'{{"message":"invalid symbol: {bad}"}}\n')
        return super().get_stock_bars(req)


def test_ingest_bars_skips_invalid_symbols_and_keeps_the_rest() -> None:
    conn = FakeEngine({"FROM market_sessions": [(date(2024, 1, 3),), (date(2024, 1, 4),)]})
    ids = {"AAPL": 1, "BRK-B": 2, "GS-PK": 3, "MSFT": 4}
    lines: list[str] = []
    stats = ai.ingest_bars(
        conn, _RejectingClient(), ids, date(2024, 1, 2), date(2024, 1, 5),
        now=datetime(2024, 2, 1, tzinfo=UTC), log=lines.append,
    )
    assert (stats["bars"], stats["invalid"], stats["empty"]) == (3, ["BRK-B", "GS-PK"], ["BRK-B", "GS-PK"])
    assert any("BRK-B" in m for m in lines)
    # Recorded as attempted, so a backtest that skips members without bars is not asked to download them again.
    windows = [r["symbol_id"] for _, _, rows in conn.calls("INSERT INTO bar_ingest_windows") for r in rows]
    assert windows == [1, 2, 3, 4]


def test_fetch_daily_bars_raises_other_api_errors() -> None:
    class _Down(_DataClient):
        def get_stock_bars(self, req: Any) -> dict:
            raise APIError('{"message":"forbidden."}')

    with pytest.raises(APIError, match="forbidden"):
        list(ai.fetch_daily_bars(_Down(), ["AAPL"], date(2024, 1, 1), date(2024, 1, 31)))


def test_ingest_bars_records_windows_and_reports_progress() -> None:
    conn = FakeEngine({"FROM market_sessions": [(date(2024, 1, 3),), (date(2024, 1, 4),)]})
    ids = {"AAPL": 1, "MSFT": 2, "ZZZZ": 3}
    progress: list = []
    ai.ingest_bars(
        conn, _DataClient(), ids, date(2024, 1, 2), date(2024, 1, 5), chunk=2,
        now=datetime(2024, 2, 1, tzinfo=UTC), log=lambda m: None,
        on_progress=lambda *a: progress.append(a),
    )
    assert progress == [(2, 3, 3), (3, 3, 3)]
    windows = [r for _, _, rows in conn.calls("INSERT INTO bar_ingest_windows") for r in rows]
    # Every requested symbol is recorded (ZZZZ had no bars), ending at the last closed session.
    assert windows == [
        {"symbol_id": i, "feed": "sip", "start_date": date(2024, 1, 2), "end_date": date(2024, 1, 4),
         "dataset": "daily"} for i in (1, 2, 3)
    ]
    assert conn.commits == 4  # calendar read, two chunks, coverage refresh


def test_run_ingest_order_and_scoped_corporate_actions() -> None:
    cal = [SimpleNamespace(date=date(2024, 1, 3), open=datetime(2024, 1, 3, 9, 30), close=datetime(2024, 1, 3, 16, 0))]
    corp_syms: list = []
    corp = SimpleNamespace(get_corporate_actions=lambda req: (corp_syms.append(req.symbols), CorporateActionsSet({}))[1])
    conn = FakeEngine({"INSERT INTO symbols": [("AAPL", 7)], "FROM market_sessions": [(date(2024, 1, 3),)]})
    phases: list = []
    ai.run_ingest(
        conn, SimpleNamespace(get_calendar=lambda req: cal), _DataClient(), corp,
        date(2024, 1, 3), date(2024, 1, 3), tickers=["AAPL"],
        now=datetime(2024, 2, 1, tzinfo=UTC), log=lambda m: None, on_phase=phases.append,
    )
    assert phases == ["calendar", "bars", "corporate_actions"]
    assert corp_syms and all(s == ["AAPL"] for s in corp_syms)
    assert _bar_rows(conn)[0]["symbol_id"] == 7


def test_last_closed_date_respects_close_and_sip_delay() -> None:
    assert ai.last_closed_date(datetime(2024, 1, 5, 21, 10, tzinfo=UTC)) == date(2024, 1, 4)  # 16:10 ET
    assert ai.last_closed_date(datetime(2024, 1, 5, 21, 20, tzinfo=UTC)) == date(2024, 1, 5)  # 16:20 ET


def test_missing_coverage_uses_attempted_windows_and_calendar() -> None:
    now = datetime(2024, 3, 1, tzinfo=UTC)
    sessions = [(date(2024, 1, d),) for d in (2, 3, 4, 5, 8, 9, 10, 11, 12)]
    conn = FakeConnection(
        {
            "FROM bar_ingest_windows": [
                ("AAPL", date(2024, 1, 2), date(2024, 1, 5)),
                ("AAPL", date(2024, 1, 8), date(2024, 1, 12)),  # weekend gap between windows: no session
                ("OLD", date(2024, 1, 2), date(2024, 1, 9)),  # delisted: attempted, no bars needed
            ],
            "WHERE market_sessions.session_date BETWEEN": sessions,
            "SELECT min(market_sessions.session_date)": [(date(2024, 1, 2), date(2024, 1, 12))],
        }
    )
    out = ai.missing_coverage(conn, ["AAPL", "OLD", "NEW"], date(2024, 1, 2), date(2024, 1, 12), now=now)
    assert "AAPL" not in out
    assert out["OLD"] == [(date(2024, 1, 10), date(2024, 1, 12))]
    assert out["NEW"] == [(date(2024, 1, 2), date(2024, 1, 12))]


def test_missing_coverage_flags_weekdays_beyond_synced_calendar() -> None:
    conn = FakeConnection(
        {
            "FROM bar_ingest_windows": [("AAPL", date(2024, 1, 2), date(2024, 1, 5))],
            "SELECT min(market_sessions.session_date)": [(date(2024, 1, 2), date(2024, 1, 5))],
        }
    )
    out = ai.missing_coverage(conn, ["AAPL"], date(2024, 1, 2), date(2024, 1, 9), now=datetime(2024, 3, 1, tzinfo=UTC))
    assert out == {"AAPL": [(date(2024, 1, 6), date(2024, 1, 9))]}
    # only a weekend past the calendar: nothing to fetch
    assert ai.missing_coverage(conn, ["AAPL"], date(2024, 1, 2), date(2024, 1, 7), now=datetime(2024, 3, 1, tzinfo=UTC)) == {}


# --- pre-close bars, liquidity, ticker changes ------------------------------------------------------


def _half_hours(day: str, n: int) -> list[dict]:
    """``n`` half-hour bars from 09:30 ET (14:30Z in winter): price climbs by 1, volume 100 each."""
    t0 = datetime.fromisoformat(f"{day}T14:30:00+00:00")
    return [
        {"t": (t0 + timedelta(minutes=30 * i)).isoformat().replace("+00:00", "Z"), "o": 10 + i, "h": 11.5 + i,
         "l": 9.5 + i, "c": 11 + i, "v": 100, "n": 5, "vw": 10.5 + i}
        for i in range(n)
    ]


def test_preclose_bars_stop_30_minutes_before_each_close() -> None:
    requests: list = []

    class _Client:
        def get_stock_bars(self, req: Any) -> dict:
            requests.append(req)
            return {"AAA": _half_hours("2024-07-02", 3)}

    sessions = [
        (date(2024, 7, 2), datetime(2024, 7, 2, 9, 30, tzinfo=ai.NY), datetime(2024, 7, 2, 16, 0, tzinfo=ai.NY)),
        (date(2024, 7, 3), datetime(2024, 7, 3, 9, 30, tzinfo=ai.NY), datetime(2024, 7, 3, 13, 0, tzinfo=ai.NY)),
        (date(2024, 7, 5), datetime(2024, 7, 5, 9, 30, tzinfo=ai.NY), datetime(2024, 7, 5, 16, 0, tzinfo=ai.NY)),
    ]
    now = datetime(2024, 7, 5, 15, 44, tzinfo=ai.NY)  # 15:30 is not yet 15 minutes old: the 5th must wait
    (days, rows), = af.fetch_preclose_bars(_Client(), ["AAA"], sessions, now=now)
    assert days == [date(2024, 7, 2), date(2024, 7, 3)]
    # alpaca-py stores naive UTC; the half day stops at 12:30 ET.
    assert [r.end.replace(tzinfo=UTC).astimezone(ai.NY).strftime("%d %H:%M:%S") for r in requests] == [
        "02 15:29:59", "03 12:29:59",
    ]
    r = rows[0]
    assert (r.open, r.high, r.low, r.close, r.volume, r.vwap, r.trade_count) == (10, 13.5, 9.5, 13, 300, 11.5, 15)


def test_liquid_symbols_ranks_each_month_and_keeps_delisted_names() -> None:
    monthly = {
        "OLD": [{"t": "2016-01-01T05:00:00Z", "c": 10, "vw": 10, "v": 1000}],  # delisted after one liquid month
        "BIG": [{"t": f"2016-0{m}-01T05:00:00Z", "c": 10, "vw": 10, "v": 500} for m in (1, 2)],
        "TINY": [{"t": f"2016-0{m}-01T05:00:00Z", "c": 1, "vw": 1, "v": 5} for m in (1, 2)],
    }
    client = SimpleNamespace(get_stock_bars=lambda req: {s: monthly[s] for s in req.symbol_or_symbols})
    assert ai.liquid_symbols(client, list(monthly), date(2016, 1, 1), date(2016, 2, 28), top=1) == ["BIG", "OLD"]


def test_current_symbol_follows_renames_only_after_the_action() -> None:
    renames = {"UTX": [(date(2020, 4, 3), "RTX")], "FB": [(date(2022, 6, 9), "META")]}
    assert aw.current_symbol("UTX", date(2020, 2, 13), renames) == "RTX"
    assert aw.current_symbol("UTX", date(2021, 1, 4), renames) == "UTX"  # ticker reused by someone else
    assert aw.current_symbol("RTX", date(2020, 2, 13), renames) == "RTX"


def test_link_actions_moves_old_ticker_dividends_to_the_entity_with_the_bars() -> None:
    conn = FakeConnection(
        {
            "alpaca_corporate_actions.action_type = ": [("UTX", "RTX", date(2020, 4, 3))],
            "alpaca_corporate_actions.action_type != ": [("d1", "UTX", date(2020, 2, 13), 1), ("d2", "UTX", date(2021, 2, 1), 1)],
            "FROM symbols": [("RTX", 2), ("UTX", 1)],
        }
    )
    assert aw.link_actions(conn) == 1
    (_, _, moves), = conn.calls("UPDATE alpaca_corporate_actions")
    assert moves == [{"b_id": "d1", "b_sid": 2}]


def test_action_symbols_include_every_earlier_name() -> None:
    conn = FakeConnection({"alpaca_corporate_actions.action_type = ": [("UTX", "RTX"), ("OLD", "UTX"), ("X", "Y")]})
    assert aw.action_symbols(conn, ["RTX", "AAPL"]) == {"RTX", "UTX", "OLD", "AAPL"}


def test_preclose_rerun_fetches_only_sessions_some_symbol_misses(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock

    from shunya.data.timescale import alpaca_ingest as mod

    days = [date(2024, 1, d) for d in (2, 3, 4, 5)]
    fetched: list[date] = []

    def fetch(_client, _tickers, sessions, **_kw):
        fetched.extend(s[0] for s in sessions)
        return iter(())

    monkeypatch.setattr(mod, "preclose_sessions", lambda *a, **k: [(d, None, None) for d in days])
    monkeypatch.setattr(mod, "missing_coverage", lambda *a, **k: {"BBB": [(date(2024, 1, 4), date(2024, 1, 5))]})
    monkeypatch.setattr(mod, "fetch_preclose_bars", fetch)
    args = (MagicMock(), None, {"AAA": 1, "BBB": 2}, days[0], days[-1])
    mod.ingest_preclose_bars(*args, skip_loaded=True)
    assert fetched == days[2:]
    fetched.clear()
    mod.ingest_preclose_bars(*args)
    assert fetched == days
