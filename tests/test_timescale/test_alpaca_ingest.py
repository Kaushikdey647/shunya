"""Alpaca ingest with real alpaca-py models and fake clients/cursors (no network, no database)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.models.bars import BarSet
from alpaca.data.models.corporate_actions import CorporateActionsSet
from alpaca.data.timeframe import TimeFrameUnit

from shunya.data.timescale import alpaca_ingest as ai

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


class _Cur:
    """Records statements; ``rows`` maps an SQL substring to ``fetchall`` results."""

    def __init__(self, log: list, rows: dict[str, list[tuple]] | None = None) -> None:
        self.log, self.rows, self._last = log, rows or {}, ""

    def __enter__(self) -> "_Cur":
        return self

    def __exit__(self, *a: Any) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self._last = " ".join(sql.split())
        self.log.append(("execute", self._last, params))

    def executemany(self, sql: str, rows: Any) -> None:
        self.log.append(("executemany", " ".join(sql.split()), list(rows)))

    def fetchall(self) -> list[tuple]:
        return next((v for k, v in self.rows.items() if k in self._last), [])

    def fetchone(self) -> tuple | None:
        rows = self.fetchall()
        return rows[0] if rows else None


class _Conn:
    def __init__(self, rows: dict[str, list[tuple]] | None = None) -> None:
        self.log: list = []
        self.rows = rows or {}
        self.commits = 0

    def cursor(self) -> _Cur:
        return _Cur(self.log, self.rows)

    def commit(self) -> None:
        self.commits += 1

    def calls(self, prefix: str) -> list:
        return [e for e in self.log if e[1].startswith(prefix)]


class _DataClient:
    def __init__(self) -> None:
        self.requests: list = []

    def get_stock_bars(self, req: Any) -> BarSet:
        self.requests.append(req)
        syms = req.symbol_or_symbols
        return BarSet({s: _BARS_RAW[s] for s in syms if s in _BARS_RAW})


def test_session_date_of_maps_to_exchange_date() -> None:
    assert ai.session_date_of(datetime(2024, 1, 3, 5, tzinfo=timezone.utc)) == date(2024, 1, 3)
    assert ai.session_date_of(datetime(2024, 7, 3, 4, tzinfo=timezone.utc)) == date(2024, 7, 3)  # EDT


def test_bar_request_end_is_clamped_to_sip_delay() -> None:
    now = datetime(2024, 1, 5, 21, 0, tzinfo=timezone.utc)
    _, end = ai.bar_request_bounds(date(2024, 1, 1), date(2024, 1, 5), now=now)
    assert end == now - timedelta(minutes=16)
    _, end = ai.bar_request_bounds(date(2024, 1, 1), date(2024, 1, 3), now=now)
    assert end == datetime(2024, 1, 3, 23, 59, 59, tzinfo=ai.NY)  # old enough: not clamped


def test_fetch_daily_bars_requests_raw_sip_and_chunks() -> None:
    client = _DataClient()
    now = datetime(2024, 2, 1, tzinfo=timezone.utc)
    out = list(ai.fetch_daily_bars(client, ["AAPL", "MSFT", "ZZZZ"], date(2024, 1, 1), date(2024, 1, 31), now=now, chunk=2))
    assert [len(r.symbol_or_symbols) for r in client.requests] == [2, 1]
    req = client.requests[0]
    assert req.feed == DataFeed.SIP and req.adjustment == Adjustment.RAW
    assert req.timeframe.unit == TimeFrameUnit.Day
    rows = [r for _, rs in out for r in rs]
    aapl = [r for r in rows if r.ticker == "AAPL"]
    assert [r.session_date for r in aapl] == [date(2024, 1, 3), date(2024, 1, 4)]
    assert (aapl[0].vwap, aapl[0].trade_count) == (185.5, 656956)


def test_ingest_bars_skips_open_session_reports_empty_and_refreshes_coverage() -> None:
    # Only the 3rd is a closed session in the calendar; the 4th is still open / inside the SIP delay.
    conn = _Conn({"FROM market_sessions": [(date(2024, 1, 3),)]})
    ids = {"AAPL": 1, "MSFT": 2, "ZZZZ": 3}
    stats = ai.ingest_bars(
        conn, _DataClient(), ids, date(2024, 1, 3), date(2024, 1, 4),
        now=datetime(2024, 1, 4, 15, tzinfo=timezone.utc), log=lambda m: None,
    )
    (_, _, rows), = conn.calls("INSERT INTO alpaca_bars_daily")
    assert rows == [(1, date(2024, 1, 3), "sip", 187.15, 188.44, 183.89, 184.25, 58414460, 185.5, 656956)]
    assert stats["bars"] == 1
    assert stats["empty"] == ["MSFT", "ZZZZ"]
    (_, _, params), = conn.calls("SELECT refresh_symbol_data_coverage")
    assert params == ("sip", [1])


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
    # (id, type, symbol, lookup, other, ex, process, record, payable, old, new, rate, special, payload)
    assert rows[ID_s1][1:6] == ("forward_split", "NVDA", "NVDA", None, "2024-06-10")
    assert (rows[ID_s1][9], rows[ID_s1][10]) == (1, 10)
    assert rows[ID_d1][1] == "cash_dividend" and rows[ID_d1][11] == 0.24 and rows[ID_d1][12] is False
    assert rows[ID_o1][2] == "GE" and rows[ID_o1][4] == "GEV" and (rows[ID_o1][9], rows[ID_o1][10]) == (1, 0.25)
    assert rows[ID_m1][2] == "TGT" and rows[ID_m1][4] == "ACQ" and rows[ID_m1][5] == "2024-03-04" and rows[ID_m1][11] == 12.5


def test_fetch_corporate_actions_windows() -> None:
    seen: list = []
    client = SimpleNamespace(get_corporate_actions=lambda req: (seen.append((req.start, req.end)), CorporateActionsSet({}))[1])
    list(ai.fetch_corporate_actions(client, date(2024, 1, 1), date(2024, 7, 1)))
    assert seen[0] == (date(2024, 1, 1), date(2024, 3, 30))
    assert seen[-1][1] == date(2024, 7, 1)
    assert all(b == a + timedelta(days=1) for (_, a), (b, _) in zip(seen, seen[1:]))


def test_recompute_factors_uses_prev_close_for_cash_dividends() -> None:
    conn = _Conn(
        {
            "FROM alpaca_corporate_actions": [
                ("s1", "forward_split", 1.0, 4.0, None, 500.0),
                ("d1", "cash_dividend", None, None, 1.0, 100.0),
                ("d2", "cash_dividend", None, None, 1.0, None),  # no prior bar
                ("o1", "spin_off", 1.0, 0.25, None, 50.0),  # not adjusted yet
            ]
        }
    )
    with conn.cursor() as cur:
        assert ai.recompute_factors(cur, date(2020, 1, 1), date(2024, 1, 1)) == 4
    (_, _, updates), = conn.calls("UPDATE alpaca_corporate_actions")
    assert updates == [(0.25, 4.0, "s1"), (0.99, 1.0, "d1"), (None, None, "d2"), (None, None, "o1")]


def test_add_inactive_assets_never_overrides_tradable() -> None:
    conn = _Conn()
    with conn.cursor() as cur:
        ai.add_inactive_assets(cur, {"OLD": ("id1", "Old Corp")})
    (_, sql, rows), = conn.calls("INSERT INTO symbols")
    assert rows == [("OLD", "Old Corp", "id1")]
    assert "NOT symbols.is_alpaca_tradable" in sql


def test_update_daily_window_and_order() -> None:
    now = datetime(2024, 1, 5, 22, 0, tzinfo=timezone.utc)  # Fri after the close
    cal = [SimpleNamespace(date=date(2024, 1, d), open=datetime(2024, 1, d, 9, 30), close=datetime(2024, 1, d, 16, 0)) for d in (3, 4, 5)]
    trading = SimpleNamespace(get_calendar=lambda req: cal)
    corp_reqs: list = []
    corp = SimpleNamespace(get_corporate_actions=lambda req: (corp_reqs.append((req.start, req.end)), CorporateActionsSet({}))[1])
    conn = _Conn(
        {
            "SELECT session_date FROM market_sessions WHERE close_at": [(date(2024, 1, 5),), (date(2024, 1, 4),), (date(2024, 1, 3),)],
            "SELECT ticker, id FROM symbols": [("AAPL", 1)],
            "SELECT session_date FROM market_sessions WHERE session_date BETWEEN": [(date(2024, 1, 3),), (date(2024, 1, 4),)],
        }
    )
    stats = ai.update_daily(conn, trading, _DataClient(), corp, sessions=3, now=now, log=lambda m: None)
    assert corp_reqs == [(date(2024, 1, 3), date(2024, 1, 5))]
    assert stats["bars"] == 2 and stats["empty"] == []
    kinds = [e[1].split(" (")[0] for e in conn.log if e[0] == "executemany"]
    assert kinds.index("INSERT INTO market_sessions") < kinds.index("INSERT INTO alpaca_bars_daily")


def test_ingest_bars_records_windows_and_reports_progress() -> None:
    conn = _Conn({"FROM market_sessions": [(date(2024, 1, 3),), (date(2024, 1, 4),)]})
    ids = {"AAPL": 1, "MSFT": 2, "ZZZZ": 3}
    progress: list = []
    ai.ingest_bars(
        conn, _DataClient(), ids, date(2024, 1, 2), date(2024, 1, 5), chunk=2,
        now=datetime(2024, 2, 1, tzinfo=timezone.utc), log=lambda m: None,
        on_progress=lambda *a: progress.append(a),
    )
    assert progress == [(2, 3, 3), (3, 3, 3)]
    windows = [r for _, _, rows in conn.calls("INSERT INTO bar_ingest_windows") for r in rows]
    # Every requested symbol is recorded (ZZZZ had no bars), ending at the last closed session.
    assert windows == [(i, "sip", date(2024, 1, 2), date(2024, 1, 4)) for i in (1, 2, 3)]


def test_run_ingest_order_and_scoped_corporate_actions() -> None:
    cal = [SimpleNamespace(date=date(2024, 1, 3), open=datetime(2024, 1, 3, 9, 30), close=datetime(2024, 1, 3, 16, 0))]
    corp_syms: list = []
    corp = SimpleNamespace(get_corporate_actions=lambda req: (corp_syms.append(req.symbols), CorporateActionsSet({}))[1])
    conn = _Conn({"INSERT INTO symbols": [(7,)], "FROM market_sessions": [(date(2024, 1, 3),)]})
    phases: list = []
    ai.run_ingest(
        conn, SimpleNamespace(get_calendar=lambda req: cal), _DataClient(), corp,
        date(2024, 1, 3), date(2024, 1, 3), tickers=["AAPL"],
        now=datetime(2024, 2, 1, tzinfo=timezone.utc), log=lambda m: None, on_phase=phases.append,
    )
    assert phases == ["calendar", "bars", "corporate_actions"]
    assert corp_syms == [["AAPL"]]
    (_, _, rows), = conn.calls("INSERT INTO alpaca_bars_daily")
    assert rows[0][0] == 7


def test_last_closed_date_respects_close_and_sip_delay() -> None:
    assert ai.last_closed_date(datetime(2024, 1, 5, 21, 10, tzinfo=timezone.utc)) == date(2024, 1, 4)  # 16:10 ET
    assert ai.last_closed_date(datetime(2024, 1, 5, 21, 20, tzinfo=timezone.utc)) == date(2024, 1, 5)  # 16:20 ET


def test_missing_coverage_uses_attempted_windows_and_calendar() -> None:
    now = datetime(2024, 3, 1, tzinfo=timezone.utc)
    sessions = [(date(2024, 1, d),) for d in (2, 3, 4, 5, 8, 9, 10, 11, 12)]
    conn = _Conn(
        {
            "FROM bar_ingest_windows": [
                ("AAPL", date(2024, 1, 2), date(2024, 1, 5)),
                ("AAPL", date(2024, 1, 8), date(2024, 1, 12)),  # weekend gap between windows: no session
                ("OLD", date(2024, 1, 2), date(2024, 1, 9)),  # delisted: attempted, no bars needed
            ],
            "WHERE session_date BETWEEN": sessions,
            "SELECT min(session_date)": [(date(2024, 1, 2), date(2024, 1, 12))],
        }
    )
    with conn.cursor() as cur:
        out = ai.missing_coverage(cur, ["AAPL", "OLD", "NEW"], date(2024, 1, 2), date(2024, 1, 12), now=now)
    assert "AAPL" not in out
    assert out["OLD"] == [(date(2024, 1, 10), date(2024, 1, 12))]
    assert out["NEW"] == [(date(2024, 1, 2), date(2024, 1, 12))]


def test_missing_coverage_flags_weekdays_beyond_synced_calendar() -> None:
    conn = _Conn(
        {
            "FROM bar_ingest_windows": [("AAPL", date(2024, 1, 2), date(2024, 1, 5))],
            "SELECT min(session_date)": [(date(2024, 1, 2), date(2024, 1, 5))],
        }
    )
    with conn.cursor() as cur:
        out = ai.missing_coverage(cur, ["AAPL"], date(2024, 1, 2), date(2024, 1, 9), now=datetime(2024, 3, 1, tzinfo=timezone.utc))
    assert out == {"AAPL": [(date(2024, 1, 6), date(2024, 1, 9))]}
    with conn.cursor() as cur:  # only a weekend past the calendar: nothing to fetch
        assert ai.missing_coverage(cur, ["AAPL"], date(2024, 1, 2), date(2024, 1, 7), now=datetime(2024, 3, 1, tzinfo=timezone.utc)) == {}
