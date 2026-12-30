"""Optional integration tests for Timescale read/write (Docker or DATABASE_URL)."""

from __future__ import annotations

import os
from contextlib import nullcontext
from datetime import date

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, create_engine, text

from shunya.data.timescale import alpaca_ingest as ai
from shunya.data.timescale import alpaca_write as aw
from shunya.data.timescale import reference_sync as rs
from shunya.data.timescale.alpaca_provider import assemble_panel, read_raw
from shunya.data.timescale.sec_facts_provider import latest_market_caps
from shunya.db.engine import get_engine, sqlalchemy_url
from shunya.db.migrate import include_object, upgrade
from shunya.db.models import Base
from shunya.enums import Feed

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


@pytest.fixture
def db(timescale_dsn: str) -> Connection:
    """Upgraded schema; every test runs in one transaction that is rolled back."""
    upgrade(timescale_dsn)
    with get_engine(timescale_dsn).connect() as conn:
        tx = conn.begin()
        try:
            yield conn
        finally:
            tx.rollback()


def _session(db: Connection, d: str) -> None:
    db.execute(
        text(
            "INSERT INTO market_sessions VALUES (CAST(:d AS date), CAST(:d AS date) + time '14:30', "
            "CAST(:d AS date) + time '21:00') ON CONFLICT DO NOTHING"
        ),
        {"d": d},
    )


def _symbol(db: Connection, ticker: str, **cols: object) -> int:
    names = ", ".join(["ticker", *cols])
    binds = ", ".join(f":{c}" for c in ["ticker", *cols])
    return db.execute(text(f"INSERT INTO symbols ({names}) VALUES ({binds}) RETURNING id"), {"ticker": ticker, **cols}).scalar_one()


def test_sec_reference_flag_and_view(db: Connection) -> None:
    """The flag pass touches every symbols row, hence the rolled-back transaction."""
    rs.upsert_sec_tickers(
        db, [rs.SecTicker("__SHY_A__", "0009999991", "A CORP"), rs.SecTicker("__SHY_B__", "0009999992", "B CORP")]
    )
    rs.upsert_sec_company(
        db,
        rs.parse_submissions({"cik": "0009999991", "sic": "3674", "sicDescription": "Semis", "ownerOrg": "04 Manufacturing"}),
    )
    rs.apply_alpaca_tradable(db, {"__SHY_A__": "asset-a"})
    assert rs.tradable_symbols(db, ["__SHY_A__", "__SHY_B__"]) == ["__SHY_A__"]
    rows = db.execute(
        text(
            "SELECT ticker, sector, industry, is_alpaca_tradable FROM symbol_reference "
            "WHERE ticker IN ('__SHY_A__', '__SHY_B__') ORDER BY ticker"
        )
    ).all()
    assert [tuple(r) for r in rows] == [("__SHY_A__", "04 Manufacturing", "Semis", True), ("__SHY_B__", None, None, False)]
    pending = rs.ciks_needing_submissions(db, refresh=False)
    assert "0009999992" in pending and "0009999991" not in pending


def test_alpaca_bars_coverage_refresh(db: Connection) -> None:
    """Coverage counts calendar gaps and sets has_alpaca_data."""
    sid, sid_none = _symbol(db, "__SHY_COV__"), _symbol(db, "__SHY_NODATA__")
    for d in ("2099-01-05", "2099-01-06", "2099-01-07"):
        _session(db, d)
    for d in ("2099-01-05", "2099-01-07"):  # 01-06 missing
        db.execute(
            text(
                "INSERT INTO alpaca_bars_daily (symbol_id, session_date, feed, open, high, low, close, volume, vwap, trade_count) "
                "VALUES (:sid, CAST(:d AS date), 'sip', 1, 1, 1, 1, 100, 1, 5)"
            ),
            {"sid": sid, "d": d},
        )
    ai.refresh_coverage(db, Feed.SIP, [sid, sid_none])
    cov = db.execute(
        text(
            "SELECT first_session::text, last_session::text, n_sessions, missing_sessions "
            "FROM symbol_data_coverage WHERE symbol_id = :sid AND feed = 'sip'"
        ),
        {"sid": sid},
    ).one()
    assert tuple(cov) == ("2099-01-05", "2099-01-07", 2, 1)
    flags = db.execute(text("SELECT id, has_alpaca_data FROM symbols WHERE id IN (:a, :b)"), {"a": sid, "b": sid_none})
    assert dict(flags.all()) == {sid: True, sid_none: False}


def test_alpaca_bar_upsert_and_action_factors(db: Connection) -> None:
    """Bar upsert overwrites, action links to symbol, LATERAL prev-close factor."""
    sid = _symbol(db, "__SHY_ACT__")

    def bar(d: str, c: float) -> dict:
        return {"symbol_id": sid, "session_date": date.fromisoformat(d), "feed": "sip", "open": c, "high": c,
                "low": c, "close": c, "volume": 100, "vwap": c, "trade_count": 5}

    db.execute(aw._upsert_bars_stmt(), [bar("2099-02-02", 99.0), bar("2099-02-03", 100.0)])
    db.execute(aw._upsert_bars_stmt(), [bar("2099-02-03", 101.0)])  # late correction
    agg = db.execute(text("SELECT count(*), max(close) FROM alpaca_bars_daily WHERE symbol_id = :sid"), {"sid": sid})
    assert tuple(agg.one()) == (2, 101.0)
    aid = "00000000-0000-0000-0000-0000000000aa"
    ai.upsert_actions(
        db, [(aid, "cash_dividend", "__SHY_ACT__", None, "2099-02-03", None, None, None, None, None, 1.0, False, {})]
    )
    assert ai.recompute_factors(db, date(2099, 2, 1), date(2099, 2, 28)) >= 1
    row = db.execute(text("SELECT symbol_id, price_factor FROM alpaca_corporate_actions WHERE id = :id"), {"id": aid})
    assert tuple(row.one()) == (sid, pytest.approx(1 - 1.0 / 99.0))


def test_timescale_alpaca_provider_reads_gaps_and_adjusts(db: Connection) -> None:
    """Provider reads end to end: calendar outer join, split adjustment, no tradability filter."""
    sid = _symbol(db, "__SHY_P__", is_alpaca_tradable=False)  # delisted-style row: must still be readable
    for d in ("2098-03-02", "2098-03-03", "2098-03-04"):
        _session(db, d)
    for d in ("2098-03-02", "2098-03-04"):  # 03-03 missing
        db.execute(
            text("INSERT INTO alpaca_bars_daily VALUES (:sid, CAST(:d AS date), 'sip', 100, 100, 100, 100, 1000, 100, 5)"),
            {"sid": sid, "d": d},
        )
    ai.refresh_coverage(db, Feed.SIP, [sid])
    db.execute(
        text(
            "INSERT INTO alpaca_corporate_actions (id, action_type, symbol, symbol_id, ex_date, payload, price_factor, volume_factor) "
            "VALUES ('00000000-0000-0000-0000-0000000000bb', 'forward_split', '__SHY_P__', :sid, '2098-03-04', '{}', 0.5, 2)"
        ),
        {"sid": sid},
    )
    bars, events, last, cal = read_raw(db, ["__SHY_P__"], Feed.SIP, date(2098, 3, 1), date(2098, 3, 10))
    out = assemble_panel(bars, events, last, cal, ["__SHY_P__"])
    assert len(out) == 3 and out["Close"].isna().sum() == 1
    assert out.loc["2098-03-02", "Close"] == 50.0 and out.loc["2098-03-04", "Close"] == 100.0


def test_latest_market_caps_shares_times_close(db: Connection) -> None:
    """Latest-filed SEC shares × latest raw close; symbols missing either are omitted."""
    db.execute(text("INSERT INTO sec_companies (cik) VALUES ('0009999993')"))
    sid = _symbol(db, "__SHY_MC__", cik="0009999993")
    _symbol(db, "__SHY_NOCIK__")
    for filed, shares in (("2099-01-10", 1_000.0), ("2099-04-10", 2_000.0)):
        db.execute(
            text(
                "INSERT INTO sec_facts (cik, taxonomy, concept, unit, period_end, val, filed, accn) "
                "VALUES ('0009999993', 'dei', 'EntityCommonStockSharesOutstanding', 'shares', "
                "CAST(:f AS date), :v, CAST(:f AS date), :a)"
            ),
            {"f": filed, "v": shares, "a": f"accn-{filed}"},
        )
    for d, close in (("2099-05-01", 10.0), ("2099-05-02", 12.0)):
        db.execute(
            text(
                "INSERT INTO alpaca_bars_daily (symbol_id, session_date, feed, open, high, low, close, volume) "
                "VALUES (:sid, CAST(:d AS date), 'sip', :c, :c, :c, :c, 100)"
            ),
            {"sid": sid, "d": d, "c": close},
        )
    caps = latest_market_caps(db, ["__SHY_MC__", "__SHY_NOCIK__"], feed=Feed.SIP)
    assert caps == {"__SHY_MC__": pytest.approx(24_000.0)}
    assert latest_market_caps(db, ["__SHY_MC__"], feed=Feed.IEX) == {}


def test_baseline_matches_models(timescale_dsn: str) -> None:
    """After ``upgrade()``, autogenerate finds no difference between the DB and ``Base.metadata``."""
    upgrade(timescale_dsn)
    with create_engine(sqlalchemy_url(timescale_dsn)).connect() as conn:
        ctx = MigrationContext.configure(conn, opts={"include_object": include_object})
        assert compare_metadata(ctx, Base.metadata) == []


def test_index_sync_replaces_members_and_cleans_sp100_universe(timescale_dsn: str) -> None:
    """Stale vendor symbols leave the index and the seeded universe; real assets added by users stay."""
    from shunya.data.timescale.index_membership_sync import sync_symbol_index_memberships

    upgrade(timescale_dsn)
    engine = get_engine(timescale_dsn)

    class _OneTransaction:  # the sync opens its own transaction; run it inside the rolled-back one
        def __init__(self, conn: Connection) -> None:
            self.begin = lambda: nullcontext(conn)

    with engine.connect() as db:
        tx = db.begin()
        try:
            db.execute(text("INSERT INTO api_universes (name) VALUES ('SP100') ON CONFLICT DO NOTHING"))
            uid = db.execute(text("SELECT id FROM api_universes WHERE name = 'SP100'")).scalar_one()
            stale, kept = _symbol(db, "__SHY-PK__"), _symbol(db, "__SHY_USER__", alpaca_asset_id="asset-u")
            db.execute(text("INSERT INTO symbol_index_membership (symbol_id, index_code) VALUES (:s, 'SP100')"), {"s": stale})
            for sid in (stale, kept):
                db.execute(
                    text("INSERT INTO api_universe_members (universe_id, symbol_id) VALUES (:u, :s)"), {"u": uid, "s": sid}
                )
            sync_symbol_index_memberships(_OneTransaction(db), ["__SHY_NEW__"], {"__SHY_NEW__": {"SP100"}}, {})
            index = db.scalars(text(
                "SELECT ticker FROM symbols s JOIN symbol_index_membership m ON m.symbol_id = s.id WHERE index_code = 'SP100'"
            )).all()
            members = db.scalars(text(
                "SELECT ticker FROM symbols s JOIN api_universe_members m ON m.symbol_id = s.id WHERE universe_id = :u"
            ), {"u": uid}).all()
        finally:
            tx.rollback()
    assert index == ["__SHY_NEW__"]
    assert "__SHY-PK__" not in members and {"__SHY_USER__", "__SHY_NEW__"} <= set(members)
