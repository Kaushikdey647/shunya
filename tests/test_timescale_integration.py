"""Optional integration tests for Timescale read/write (Docker or DATABASE_URL)."""

from __future__ import annotations

import os

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine

from shunya.db.engine import sqlalchemy_url
from shunya.db.migrate import include_object, upgrade
from shunya.db.models import Base

pytestmark = pytest.mark.timescale


@pytest.fixture(scope="module")
def timescale_dsn() -> str:
    """Fresh Timescale image via testcontainers, or your local DATABASE_URL."""
    dsn = os.environ.get("DATABASE_URL") or os.environ.get("SHUNYA_DATABASE_URL")
    if dsn:
        yield str(dsn)
        return
    if os.environ.get("SHUNYA_RUN_TIMESCALE_CONTAINER") != "1":
        pytest.skip(
            "Set DATABASE_URL / SHUNYA_DATABASE_URL for a live DB, or "
            "SHUNYA_RUN_TIMESCALE_CONTAINER=1 to start a Timescale testcontainer (needs Docker)."
        )
    pytest.importorskip("psycopg")
    from testcontainers.postgres import PostgresContainer

    with PostgresContainer("timescale/timescaledb:latest-pg16") as postgres:
        url = postgres.get_connection_url()
        if "+psycopg2" in url:
            url = url.replace("postgresql+psycopg2", "postgresql", 1)
        yield url


def test_sec_reference_flag_and_view(timescale_dsn: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs inside one transaction and rolls back: the flag pass touches every symbols row."""
    import psycopg

    monkeypatch.setenv("DATABASE_URL", timescale_dsn)
    from shunya.data.timescale import reference_sync as rs

    upgrade()
    with psycopg.connect(timescale_dsn) as conn:
        try:
            with conn.cursor() as cur:
                rs.upsert_sec_tickers(
                    cur,
                    [
                        rs.SecTicker("__SHY_A__", "0009999991", "A CORP"),
                        rs.SecTicker("__SHY_B__", "0009999992", "B CORP"),
                    ],
                )
                rs.upsert_sec_company(
                    cur,
                    rs.parse_submissions(
                        {"cik": "0009999991", "sic": "3674", "sicDescription": "Semis", "ownerOrg": "04 Manufacturing"}
                    ),
                )
                rs.apply_alpaca_tradable(cur, {"__SHY_A__": "asset-a"})
                assert rs.tradable_symbols(cur, ["__SHY_A__", "__SHY_B__"]) == ["__SHY_A__"]
                cur.execute(
                    "SELECT ticker, sector, industry, is_alpaca_tradable FROM symbol_reference "
                    "WHERE ticker IN ('__SHY_A__', '__SHY_B__') ORDER BY ticker"
                )
                assert cur.fetchall() == [
                    ("__SHY_A__", "04 Manufacturing", "Semis", True),
                    ("__SHY_B__", None, None, False),
                ]
                pending = rs.ciks_needing_submissions(cur, refresh=False)
                assert "0009999992" in pending and "0009999991" not in pending
        finally:
            conn.rollback()


def test_alpaca_bars_coverage_refresh(timescale_dsn: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Coverage counts calendar gaps and sets has_alpaca_data; rolled back."""
    import psycopg

    monkeypatch.setenv("DATABASE_URL", timescale_dsn)

    upgrade()
    with psycopg.connect(timescale_dsn) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("INSERT INTO symbols (ticker) VALUES ('__SHY_COV__') RETURNING id")
                sid = cur.fetchone()[0]
                cur.execute("INSERT INTO symbols (ticker) VALUES ('__SHY_NODATA__') RETURNING id")
                sid_none = cur.fetchone()[0]
                for d in ("2099-01-05", "2099-01-06", "2099-01-07"):
                    cur.execute(
                        "INSERT INTO market_sessions VALUES (%s, %s::date + time '14:30', %s::date + time '21:00') "
                        "ON CONFLICT DO NOTHING",
                        (d, d, d),
                    )
                for d in ("2099-01-05", "2099-01-07"):  # 01-06 missing
                    cur.execute(
                        "INSERT INTO alpaca_bars_daily (symbol_id, session_date, feed, open, high, low, close, volume, vwap, trade_count) "
                        "VALUES (%s, %s, 'sip', 1, 1, 1, 1, 100, 1, 5)",
                        (sid, d),
                    )
                cur.execute("SELECT refresh_symbol_data_coverage('sip', %s)", ([sid, sid_none],))
                assert cur.fetchone()[0] == 1
                cur.execute(
                    "SELECT first_session::text, last_session::text, n_sessions, missing_sessions "
                    "FROM symbol_data_coverage WHERE symbol_id = %s AND feed = 'sip'",
                    (sid,),
                )
                assert cur.fetchone() == ("2099-01-05", "2099-01-07", 2, 1)
                cur.execute("SELECT id, has_alpaca_data FROM symbols WHERE id = ANY(%s) ORDER BY id", ([sid, sid_none],))
                assert dict(cur.fetchall()) == {sid: True, sid_none: False}
        finally:
            conn.rollback()


def test_alpaca_bar_upsert_and_action_factors(timescale_dsn: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real ingest SQL: bar upsert overwrites, action links to symbol, LATERAL prev-close factor; rolled back."""
    import json

    import psycopg

    monkeypatch.setenv("DATABASE_URL", timescale_dsn)
    from shunya.data.timescale import alpaca_ingest as ai

    upgrade()
    with psycopg.connect(timescale_dsn) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("INSERT INTO symbols (ticker) VALUES ('__SHY_ACT__') RETURNING id")
                sid = cur.fetchone()[0]
                bar = lambda d, c: (sid, d, "sip", c, c, c, c, 100, c, 5)  # noqa: E731
                cur.executemany(ai.UPSERT_BARS_SQL, [bar("2099-02-02", 99.0), bar("2099-02-03", 100.0)])
                cur.executemany(ai.UPSERT_BARS_SQL, [bar("2099-02-03", 101.0)])  # late correction
                cur.execute("SELECT count(*), max(close) FROM alpaca_bars_daily WHERE symbol_id = %s", (sid,))
                assert cur.fetchone() == (2, 101.0)
                act = ("00000000-0000-0000-0000-0000000000aa", "cash_dividend", "__SHY_ACT__", "__SHY_ACT__", None,
                       "2099-02-03", None, None, None, None, None, 1.0, False, json.dumps({}))
                cur.executemany(ai.UPSERT_ACTION_SQL, [act])
                assert ai.recompute_factors(cur, ai.date(2099, 2, 1), ai.date(2099, 2, 28)) >= 1
                cur.execute(
                    "SELECT symbol_id, price_factor FROM alpaca_corporate_actions WHERE id = %s", (act[0],)
                )
                assert cur.fetchone() == (sid, pytest.approx(1 - 1.0 / 99.0))
        finally:
            conn.rollback()


def test_timescale_alpaca_provider_reads_gaps_and_adjusts(timescale_dsn: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Provider SQL end to end: calendar outer join, split adjustment, no tradability filter; rolled back."""
    import psycopg

    monkeypatch.setenv("DATABASE_URL", timescale_dsn)
    from shunya.data.timescale.alpaca_provider import (
        _BARS_SQL, _CALENDAR_SQL, _EVENTS_SQL, _LAST_SESSION_SQL, assemble_panel,
    )
    from shunya.data.adjustments import AdjustmentEvent
    import pandas as pd

    upgrade()
    with psycopg.connect(timescale_dsn) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("INSERT INTO symbols (ticker, is_alpaca_tradable) VALUES ('__SHY_P__', false) RETURNING id")
                sid = cur.fetchone()[0]  # delisted-style row: not tradable, must still be readable
                for d in ("2098-03-02", "2098-03-03", "2098-03-04"):
                    cur.execute(
                        "INSERT INTO market_sessions VALUES (%s, %s::date + time '14:30', %s::date + time '21:00') ON CONFLICT DO NOTHING",
                        (d, d, d),
                    )
                for d in ("2098-03-02", "2098-03-04"):  # 03-03 missing
                    cur.execute(
                        "INSERT INTO alpaca_bars_daily VALUES (%s, %s, 'sip', 100, 100, 100, 100, 1000, 100, 5)", (sid, d)
                    )
                cur.execute("SELECT refresh_symbol_data_coverage('sip', %s)", ([sid],))
                cur.execute(
                    "INSERT INTO alpaca_corporate_actions (id, action_type, symbol, symbol_id, ex_date, payload, price_factor, volume_factor) "
                    "VALUES ('00000000-0000-0000-0000-0000000000bb', 'forward_split', '__SHY_P__', %s, '2098-03-04', '{}', 0.5, 2)",
                    (sid,),
                )
                args = (["__SHY_P__"], "sip", "2098-03-01", "2098-03-10")
                cur.execute(_BARS_SQL, args)
                bars = pd.DataFrame(cur.fetchall(), columns=["ticker", "session_date", "Open", "High", "Low", "Close", "Volume", "VWAP", "TradeCount"])
                cur.execute(_EVENTS_SQL, (["__SHY_P__"], "2098-03-01"))
                events = {t: [AdjustmentEvent(ex, a, float(pf), float(vf))] for t, ex, a, pf, vf in cur.fetchall()}
                cur.execute(_LAST_SESSION_SQL, (["__SHY_P__"], "sip"))
                last = dict(cur.fetchall())
                cur.execute(_CALENDAR_SQL, ("2098-03-01", "2098-03-10"))
                cal = pd.DatetimeIndex([r[0] for r in cur.fetchall()])
            out = assemble_panel(bars, events, last, cal, ["__SHY_P__"])
            assert len(out) == 3 and out["Close"].isna().sum() == 1
            assert out.loc["2098-03-02", "Close"] == 50.0 and out.loc["2098-03-04", "Close"] == 100.0
        finally:
            conn.rollback()


def test_latest_market_caps_shares_times_close(timescale_dsn: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Latest-filed SEC shares × latest raw close; symbols missing either are omitted; rolled back."""
    import psycopg

    monkeypatch.setenv("DATABASE_URL", timescale_dsn)
    from shunya.data.timescale.sec_facts_provider import latest_market_caps

    upgrade()
    with psycopg.connect(timescale_dsn) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("INSERT INTO sec_companies (cik) VALUES ('0009999993')")
                cur.execute("INSERT INTO symbols (ticker, cik) VALUES ('__SHY_MC__', '0009999993') RETURNING id")
                sid = cur.fetchone()[0]
                cur.execute("INSERT INTO symbols (ticker) VALUES ('__SHY_NOCIK__')")
                for filed, shares in (("2099-01-10", 1_000.0), ("2099-04-10", 2_000.0)):
                    cur.execute(
                        "INSERT INTO sec_facts (cik, taxonomy, concept, unit, period_end, val, filed, accn) "
                        "VALUES ('0009999993', 'dei', 'EntityCommonStockSharesOutstanding', 'shares', %s, %s, %s, %s)",
                        (filed, shares, filed, f"accn-{filed}"),
                    )
                for d, close in (("2099-05-01", 10.0), ("2099-05-02", 12.0)):
                    cur.execute(
                        "INSERT INTO alpaca_bars_daily (symbol_id, session_date, feed, open, high, low, close, volume) "
                        "VALUES (%s, %s, 'sip', %s, %s, %s, %s, 100)",
                        (sid, d, close, close, close, close),
                    )
                caps = latest_market_caps(cur, ["__SHY_MC__", "__SHY_NOCIK__"], feed="sip")
                assert caps == {"__SHY_MC__": pytest.approx(24_000.0)}
                assert latest_market_caps(cur, ["__SHY_MC__"], feed="iex") == {}
        finally:
            conn.rollback()


def test_baseline_matches_models(timescale_dsn: str) -> None:
    """After ``upgrade()``, autogenerate finds no difference between the DB and ``Base.metadata``."""
    upgrade(timescale_dsn)
    with create_engine(sqlalchemy_url(timescale_dsn)).connect() as conn:
        ctx = MigrationContext.configure(conn, opts={"include_object": include_object})
        assert compare_metadata(ctx, Base.metadata) == []
