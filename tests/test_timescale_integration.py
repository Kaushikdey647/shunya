"""Optional integration tests for Timescale read/write (Docker or DATABASE_URL)."""

from __future__ import annotations

import os
from contextlib import nullcontext
from datetime import UTC, date, datetime, timedelta

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, create_engine, text

from api.repositories import scenario_suites as suites
from api.schemas import BacktestCreate
from api.schemas.scenarios import SuiteCreate
from shunya.data.timescale import alpaca_ingest as ai
from shunya.data.timescale import alpaca_write as aw
from shunya.data.timescale import reference_sync as rs
from shunya.data.timescale.alpaca_provider import assemble_panel, read_raw
from shunya.data.timescale.liquidity import liquidity_rank, monthly_members
from shunya.data.timescale.companyfacts_sync import SecFactRow, upsert_sec_facts
from shunya.data.timescale.sec_facts_provider import _load_raw_facts, latest_market_caps
from shunya.db.engine import get_engine, sqlalchemy_url
from shunya.db.migrate import include_object, upgrade
from shunya.db.models import Base
from shunya.enums import Feed, LiquidityTier
from shunya.live.broker import FillView
from shunya.live.store import OrderRow, PostgresLiveStore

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

    aw.upsert_bar_rows(db, [bar("2099-02-02", 99.0), bar("2099-02-03", 100.0)])
    aw.upsert_bar_rows(db, [bar("2099-02-03", 101.0)])  # late correction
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


def test_sec_facts_upsert_takes_repeats_and_updates(db: Connection) -> None:
    db.execute(text("INSERT INTO sec_companies (cik) VALUES ('0009999994')"))
    day = date(2099, 3, 31)

    def fact(val: float, accn: str = "a") -> SecFactRow:
        return SecFactRow("0009999994", "us-gaap", "Revenues", "USD", None, day, val, 2099, "Q1", "10-Q", day, accn)

    assert upsert_sec_facts(db, []) == 0
    assert upsert_sec_facts(db, [fact(1.0), fact(2.0), fact(3.0, "b")]) == 2
    upsert_sec_facts(db, [fact(4.0)])
    stored = db.execute(text("SELECT accn, val FROM sec_facts WHERE cik = '0009999994' ORDER BY accn")).all()
    assert [tuple(r) for r in stored] == [("a", 4.0), ("b", 3.0)]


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


def test_liquidity_uses_the_classification_of_the_time(db: Connection) -> None:
    days = [date(2099, 1, 1) + timedelta(days=i) for i in range(60)]
    sid = db.execute(text("INSERT INTO symbols (ticker, name) VALUES ('ZZREUSE', 'Old Widgets Inc') RETURNING id")).scalar_one()
    for d in days:
        db.execute(
            text(
                "INSERT INTO alpaca_bars_daily (symbol_id, session_date, feed, open, high, low, close, volume) "
                "VALUES (:s, :d, 'sip', 10, 10, 10, 10, 1000000)"
            ),
            {"s": sid, "d": d},
        )
    rs.record_classifications(db, date(2099, 1, 1))
    db.execute(text("UPDATE symbols SET name = 'Widgets 2X ETF' WHERE id = :s"), {"s": sid})
    assert rs.record_classifications(db, date(2099, 2, 25)) == 1
    assert rs.record_classifications(db, date(2099, 2, 26)) == 0
    for month in ("2099-02-16", "2099-03-02"):
        _session(db, month)
    members = monthly_members(db, date(2099, 2, 1), date(2099, 4, 1), LiquidityTier.TOP100)
    assert members["ZZREUSE"].tolist() == [True, False]  # an operating company first, a fund from 25 February
    assert "ZZREUSE" in liquidity_rank(db, date(2099, 2, 24), 10)
    assert "ZZREUSE" not in liquidity_rank(db, date(2099, 3, 1), 10)


def test_daily_update_keeps_index_members_that_stopped_trading(db: Connection) -> None:
    for ticker, member in (("ZZGONE", False), ("ZZMEMBER", True)):
        sid = db.execute(
            text("INSERT INTO symbols (ticker, has_alpaca_data) VALUES (:t, true) RETURNING id"), {"t": ticker}
        ).scalar_one()
        db.execute(
            text("INSERT INTO bar_ingest_windows (symbol_id, feed, start_date, end_date) VALUES (:s, 'sip', '2024-01-02', '2024-01-31')"),
            {"s": sid},
        )
        if member:
            db.execute(text("INSERT INTO symbol_index_membership (symbol_id, index_code) VALUES (:s, 'SP100')"), {"s": sid})
    tracked = aw.symbols_to_ingest(db, "tracked")
    assert "ZZMEMBER" in tracked and "ZZGONE" not in tracked


def test_trade_log_joins_orders_and_finds_differences(db: Connection, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shunya.live.store.base.connect", lambda dsn: nullcontext(db))
    store = PostgresLiveStore("unused")
    book = db.execute(text("INSERT INTO live_books (name, status) VALUES ('zz-test', 'inactive') RETURNING id")).scalar_one()
    run = db.execute(
        text(
            "INSERT INTO live_runs (book_id, session_date, signal_date, status) "
            "VALUES (:b, '2099-01-05', '2099-01-02', 'reconciled') RETURNING id"
        ),
        {"b": book},
    ).scalar_one()
    for coid, filled in (("zz-ok", 5), ("zz-off", 3)):
        store.upsert_order(OrderRow(str(run), coid, "ZZ", "buy", 5, "filled", alpaca_id=f"a-{coid}", filled_qty=filled, signal_price=10.0))
    at = datetime(2099, 1, 5, 14, 30, tzinfo=UTC)
    fills = [FillView(f"zz{n}", order, "ZZ", "buy", qty, 10.1, at) for n, order, qty in
             ((1, "a-zz-ok", 2.0), (2, "a-zz-ok", 3.0), (3, "a-zz-off", 5.0), (4, "manual", 1.0))]
    assert len(store.insert_fills(fills)) == 4 and store.insert_fills(fills) == []
    assert store.last_fill_at() == at
    orders = {t["id"]: t["client_order_id"] for t in store.list_trades(limit=4)}
    assert orders == {"zz1": "zz-ok", "zz2": "zz-ok", "zz3": "zz-off", "zz4": None}
    ours = [m for m in store.fill_mismatches() if m["symbol"] == "ZZ"]
    assert ours == [{"client_order_id": "zz-off", "symbol": "ZZ", "recorded_qty": 3.0, "alpaca_qty": 5.0}]


def test_only_an_identical_unfinished_suite_is_found_again(db: Connection, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(suites, "connect", lambda: nullcontext(db))
    alpha = db.execute(
        text("INSERT INTO api_alphas (name, source_code) VALUES ('suite-test', 'x') RETURNING id")
    ).scalar_one()
    body, code = SuiteCreate(alpha_id=str(alpha), tier="top100"), {"source_code": "x", "finstrat_config": {}}
    job = BacktestCreate(alpha_id=str(alpha), fin_ts={"ticker_list": ["A", "B"], "start_date": "2020-01-01", "end_date": "2021-01-01"})

    def found(b: SuiteCreate = body, c: dict = code) -> str | None:
        with suites.unfinished_suite(b, c) as suite_id:
            return suite_id

    assert found() is None
    first = suites.insert_suite(body, [], [("covid_crash_2020", job)], code)
    assert found() == first
    assert found(body.model_copy(update={"warmup_days": 77})) is None
    assert found(c={**code, "source_code": "y"}) is None
    db.execute(text("UPDATE api_backtest_jobs SET status = 'succeeded' WHERE suite_id = :s"), {"s": first})
    assert found() is None


def test_repeated_figures_load_once_and_dollars_win(db: Connection) -> None:
    db.execute(text("INSERT INTO sec_companies (cik, name) VALUES ('0999999902', 'Two Currencies')"))
    _symbol(db, "ZZCUR", cik="0999999902")
    rows = [("USD", 10.0, "2021-02-01"), ("CNY", 70.0, "2021-02-01"), ("USD", 10.0, "2022-02-01")]
    for k, (unit, val, filed) in enumerate(rows):
        db.execute(
            text(
                "INSERT INTO sec_facts (cik, taxonomy, concept, unit, period_end, val, filed, accn) "
                "VALUES ('0999999902', 'us-gaap', 'Assets', :u, '2020-12-31', :v, :f, :a)"
            ),
            {"u": unit, "v": val, "f": filed, "a": f"zz-{k}"},
        )
    facts = _load_raw_facts(db, tickers=["ZZCUR"])["ZZCUR"]
    assert [(f.unit, f.val, f.filed) for f in facts] == [("CNY", 70.0, date(2021, 2, 1)), ("USD", 10.0, date(2021, 2, 1))]
