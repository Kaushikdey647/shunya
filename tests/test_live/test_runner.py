"""Live runner: session windows, submit/reconcile, idempotency, kill switch (fake broker + in-memory store)."""

from __future__ import annotations

import uuid
from dataclasses import replace
from datetime import date, datetime, timedelta, UTC
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest

from shunya.algorithm.finbt import FinBT
from shunya.algorithm.finstrat import FinStrat, FinStratParams
from shunya.enums import ExecutionMode
from shunya.live.broker import AlpacaBroker, KillSwitchEngaged
from shunya.live.control import engage_kill, read_control
from shunya.live.runner import (
    RunnerConfig,
    allocate_fills,
    client_order_id,
    symbol_orders,
    plan_book,
    plan_sessions,
    tick,
)
from shunya.live.scheduler import check_drift, ingest_due, run_forever, seconds_to_next_tick, warm_close_sleeves
from shunya.live.signals import (
    StaleDataError,
    UnsupportedForLive,
    build_strategy,
    sleeve_weights,
    validate_live_strategy,
)
from shunya.live.store import Book, Control, Sleeve, StrategyVersion
from tests.conftest import make_stub_fints
from tests.test_live.fakes import FakeBroker, MemStore, calendar, ny

UTC = UTC
ALPHA = "import jax.numpy as jnp\n\ndef alpha(ctx):\n    return ctx.close\n"
TICKERS = ["AAA", "BBB", "CCC", "DDD"]


def _panel(signal_day: date, n: int = 30):
    days = [d.day for d in calendar(signal_day - timedelta(days=60), signal_day)][-n:]
    fts = make_stub_fints(TICKERS, days)
    prices = {"AAA": 10.0, "BBB": 20.0, "CCC": 30.0, "DDD": 40.0}
    fts.df["Close"] = [prices[t] for t, _ in fts.df.index]
    return fts, prices


def _setup(*, risk: dict[str, Any] | None = None):
    store = MemStore()
    broker = FakeBroker(lambda: read_control(store))
    book = Book(id=str(uuid.uuid4()), name="main", status="active", capital_fraction=0.5,
                risk_config=risk or {"max_single_name_fraction": 0.5})
    store.books[book.id] = book
    v = StrategyVersion("v1", "close", ALPHA, {"neutralization": "none"}, TICKERS, 60)
    s = Sleeve(id="s1", book_id=book.id, version=v, weight=1.0, status="active", ramp_days=1, runs_completed=0)
    store.sleeves[s.id] = s
    loaded: dict[str, Any] = {}

    def loader(tickers, signal_day, lookback, mode):
        fts, prices = _panel(signal_day)
        broker.price.update(prices)
        loaded["tickers"], loaded["mode"] = list(tickers), mode
        if mode is ExecutionMode.CLOSE:
            fts.execution_mode = mode
        return fts

    return store, broker, book, loader, loaded


# --- session windows ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("now", "signal", "nxt", "in_window"),
    [
        (ny(date(2026, 11, 3), 20, 30), date(2026, 11, 3), date(2026, 11, 4), True),
        (ny(date(2026, 11, 4), 9, 25), date(2026, 11, 3), date(2026, 11, 4), False),  # past OPG cutoff
        (ny(date(2026, 11, 4), 11), date(2026, 11, 3), date(2026, 11, 4), False),  # session open
        (ny(date(2026, 11, 3), 20), date(2026, 11, 3), date(2026, 11, 4), False),  # before 20:15
        (ny(date(2026, 11, 25), 20, 30), date(2026, 11, 25), date(2026, 11, 27), True),  # skips Thanksgiving
        (ny(date(2026, 11, 27), 17, 20), date(2026, 11, 27), date(2026, 11, 30), True),  # half-day close 13:00
        (ny(date(2026, 11, 28), 12), date(2026, 11, 27), date(2026, 11, 30), True),  # weekend
    ],
)
def test_plan_sessions_and_window(now, signal, nxt, in_window) -> None:
    broker = FakeBroker(lambda: Control("armed"))
    plan = plan_sessions(broker, now.astimezone(UTC))
    assert (plan.signal.day, plan.fill.day) == (signal, nxt)
    start, end = plan.submit_window(RunnerConfig())
    assert (start <= now < end) is in_window


def test_window_follows_dst() -> None:
    # 00:20 UTC is 20:20 EDT (in window) before the DST switch, 19:20 EST (too early) after it.
    broker = FakeBroker(lambda: Control("armed"))
    for now, expected in ((datetime(2026, 10, 31, 0, 20, tzinfo=UTC), True), (datetime(2026, 11, 4, 0, 20, tzinfo=UTC), False)):
        start, end = plan_sessions(broker, now).submit_window(RunnerConfig())
        assert (start <= now < end) is expected


# --- submit / reconcile -----------------------------------------------------------------


def test_tick_submits_whole_share_opg_orders_once() -> None:
    store, broker, book, loader, _ = _setup()
    now = ny(date(2026, 11, 3), 20, 30).astimezone(UTC)
    out = tick(store, broker, now=now, load_fin_ts=loader)
    assert out["status"] == "ok", out
    # weights ∝ close (10/20/30/40 of 100) on 50k book → 5k/10k/15k/20k → 500 shares each
    qty = {broker.orders[c].symbol: broker.orders[c].qty for c in broker.submitted}
    assert qty == {"AAA": 500, "BBB": 500, "CCC": 500, "DDD": 500}
    assert all(c == client_order_id(book.id, date(2026, 11, 4), broker.orders[c].symbol) for c in broker.submitted)
    assert [r.status for r in store.runs.values()] == ["submitted"]

    tick(store, broker, now=now + timedelta(minutes=15), load_fin_ts=loader)
    assert len(broker.submitted) == 4  # idempotent


def test_reconcile_updates_ledger_then_next_run_trades_only_deltas() -> None:
    store, broker, book, loader, _ = _setup()
    tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    broker.fill_all()
    out = tick(store, broker, now=ny(date(2026, 11, 4), 9, 50).astimezone(UTC), load_fin_ts=loader)
    assert out["status"] == "ok", out
    assert [r.status for r in store.runs.values()] == ["reconciled"]
    assert store.ledger["s1"] == {"AAA": 500, "BBB": 500, "CCC": 500, "DDD": 500}

    tick(store, broker, now=ny(date(2026, 11, 4), 20, 30).astimezone(UTC), load_fin_ts=loader)
    assert len(broker.submitted) == 4  # unchanged targets → no new orders
    assert sorted(r.status for r in store.runs.values()) == ["reconciled", "submitted"]


def test_unreconciled_run_blocks_next_submission() -> None:
    store, broker, book, loader, _ = _setup()
    tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    # never reconciled (no tick during the 11-04 session) → the next evening run must wait
    out = tick(store, broker, now=ny(date(2026, 11, 5), 2).astimezone(UTC), load_fin_ts=loader)
    assert out["books"]["main"]["blocked_by_unreconciled"] == ["2026-11-04"]
    assert len(broker.submitted) == 4


def test_ledger_mismatch_auto_halts_and_cancels() -> None:
    store, broker, book, loader, _ = _setup()
    tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    broker.fill_all()
    broker.pos["AAA"] += 7  # someone traded outside the runner
    out = tick(store, broker, now=ny(date(2026, 11, 4), 9, 50).astimezone(UTC), load_fin_ts=loader)
    assert "auto-halt" in out["books"]["main"]["error"]
    assert store.control.halted and store.control.level == "cancel"


def test_stale_data_fails_run_and_halts() -> None:
    store, broker, book, _, _ = _setup()

    def stale_loader(tickers, signal_day, lookback, mode):
        fts, prices = _panel(signal_day - timedelta(days=1))
        broker.price.update(prices)
        return fts

    out = tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=stale_loader)
    assert "auto-halt" in out["books"]["main"]["error"]
    assert [r.status for r in store.runs.values()] == ["failed"]
    assert broker.submitted == [] and store.control.halted


def test_drawdown_guard_halts_before_trading() -> None:
    store, broker, book, loader, _ = _setup(risk={"max_single_name_fraction": 0.5, "max_drawdown": 0.1})
    store.books[book.id] = replace(book, hwm_equity=120_000.0, last_equity=100_000.0, risk_config=book.risk_config)
    out = tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    assert "drawdown" in out["books"]["main"]["error"]
    assert broker.submitted == []


# --- kill switch ------------------------------------------------------------------------


def test_halted_flag_blocks_tick() -> None:
    store, broker, book, loader, _ = _setup()
    store.control = Control(state="halted", level="halt", reason="manual")
    out = tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    assert out["status"] == "halted" and broker.submitted == []
    assert store.heartbeat == "halted"


def test_unreadable_control_fails_closed() -> None:
    store, broker, book, loader, _ = _setup()
    store.fail_control = True
    out = tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    assert out["status"] == "halted" and broker.submitted == []


def test_kill_mid_run_stops_remaining_orders() -> None:
    store, broker, book, loader, _ = _setup()

    def kill_after_first(b: FakeBroker) -> None:
        engage_kill(store, b, level="cancel", reason="operator", actor="test")

    broker.after_submit = kill_after_first
    out = tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    assert len(broker.submitted) == 1
    assert "kill switch" in out["books"]["main"]["error"]
    assert broker.orders[broker.submitted[0]].status == "canceled"
    assert [r.status for r in store.runs.values()] == ["failed"]


def test_flatten_closes_positions() -> None:
    store, broker, _, _, _ = _setup()
    broker.pos = {"AAA": 10}
    out = engage_kill(store, broker, level="flatten", reason="x", actor="test")
    assert out["positions_closed"] == 1 and broker.pos == {}
    assert store.control.level == "flatten" and store.audits[-1][1] == "kill"


# --- allocation / signals ---------------------------------------------------------------


def test_allocate_fills_internal_cross_and_partial() -> None:
    rows = [
        {"sleeve_id": "a", "symbol": "X", "target_shares": 10, "prev_shares": 0},
        {"sleeve_id": "b", "symbol": "X", "target_shares": 0, "prev_shares": 4},
    ]
    assert allocate_fills(rows, {"X": 6}) == {"a": {"X": 10}, "b": {"X": 0}}  # full fill: exact requests
    out = allocate_fills(rows, {"X": 3})  # partial: proportional
    assert out["a"]["X"] + out["b"]["X"] == pytest.approx(4 + 3)
    rows2 = [
        {"sleeve_id": "a", "symbol": "Y", "target_shares": 5, "prev_shares": 0},
        {"sleeve_id": "b", "symbol": "Y", "target_shares": 0, "prev_shares": 5},
    ]
    assert allocate_fills(rows2, {}) == {"a": {"Y": 5}, "b": {"Y": 0}}  # crossed internally, no order


def test_sleeve_weights_replay_matches_finbt_with_decay() -> None:
    days = [d.day for d in calendar(date(2026, 9, 1), date(2026, 10, 30))]
    fts = make_stub_fints(TICKERS, days)
    pos = {d: i for i, d in enumerate(days)}
    fts.df["Close"] = [100.0 + (pos[d.date()] % 7) * (1 + TICKERS.index(t)) for t, d in fts.df.index]

    def algo(ctx):
        return ctx.close

    fs_bt = FinStrat(fts, algo, FinStratParams(neutralization="market", decay_mode="ema", decay=0.6))
    hist = FinBT(fs_bt, cash=1_000_000.0).run().to_dict()["target_history"]
    last_dt, last_targets = hist[-1]
    gross = sum(abs(v) for v in last_targets.values())

    fs_live = FinStrat(fts, algo, FinStratParams(neutralization="market", decay_mode="ema", decay=0.6))
    w = sleeve_weights(fs_live, pd.Timestamp(last_dt).date(), universe=TICKERS)
    for t in TICKERS:
        assert w[t] == pytest.approx(last_targets[t] / gross, abs=1e-5)


def test_sleeve_weights_rejects_stale_panel() -> None:
    fts, _ = _panel(date(2026, 11, 2))
    fs = FinStrat(fts, lambda ctx: ctx.close, FinStratParams(neutralization="none"))
    with pytest.raises(StaleDataError):
        sleeve_weights(fs, date(2026, 11, 3), universe=TICKERS)


def test_plan_book_applies_stored_turnover_constraint() -> None:
    store, broker, book, loader, _ = _setup(risk={"max_single_name_fraction": 1.0})
    sleeve = next(iter(store.sleeves.values()))
    store.sleeves[sleeve.id] = replace(
        sleeve,
        version=replace(sleeve.version, constraints={"turnover_budget_fraction": 0.05, "constraints_mode": "rescale"}),
    )
    now = ny(date(2026, 11, 3), 20, 30).astimezone(UTC)
    plan = plan_sessions(broker, now)
    bp = plan_book(
        book,
        store.list_sleeves(book.id),
        store.get_sleeve_positions(book.id),
        broker,
        plan,
        cfg=RunnerConfig(),
        load_fin_ts=loader,
    )
    assert any("turnover_budget" in m for m in bp.messages)
    assert sum(abs(r["target_usd"]) for r in bp.sleeve_rows) <= 0.05 * bp.book_capital + 1.0


def test_validate_live_strategy_rejects_unsupported() -> None:
    assert validate_live_strategy(ALPHA, {"long_only": True})["neutralization"] == "market"
    with pytest.raises(UnsupportedForLive, match="sector"):
        validate_live_strategy(ALPHA, {"neutralization": "sector", "long_only": True})
    with pytest.raises(UnsupportedForLive, match="long_only"):  # shorting must be a decision, not a default
        validate_live_strategy(ALPHA, {"neutralization": "market"})
    assert validate_live_strategy(ALPHA, {"long_only": False})["long_only"] is False
    # fun.* is allowed live when sec_facts / DATABASE_URL are available at tick time
    assert validate_live_strategy(ALPHA.replace("ctx.close", "fun.roe"), {"long_only": True})


# --- AlpacaBroker guard -------------------------------------------------------------------


def test_alpaca_broker_refuses_when_halted_and_reuses_duplicate_ids() -> None:
    from alpaca.common.exceptions import APIError
    from alpaca.trading.enums import TimeInForce

    client = MagicMock()
    state = {"ctl": Control("halted", "halt", "x")}
    b = AlpacaBroker(client, lambda: state["ctl"])
    with pytest.raises(KillSwitchEngaged):
        b.submit_auction(ExecutionMode.OPEN, symbol="AAA", side="buy", qty=1, client_order_id="c1")
    client.submit_order.assert_not_called()

    state["ctl"] = Control("armed")
    client.submit_order.side_effect = APIError('{"code":40010001,"message":"client_order_id must be unique"}')
    existing = MagicMock(client_order_id="c1", id="A1", symbol="AAA", side="buy", qty="1", status="accepted",
                         filled_qty="0", filled_avg_price=None, time_in_force="opg")
    client.get_order_by_client_id.return_value = existing
    v = b.submit_auction(ExecutionMode.OPEN, symbol="AAA", side="buy", qty=1, client_order_id="c1")
    assert v.alpaca_id == "A1"
    req = client.submit_order.call_args.args[0]
    assert req.time_in_force == TimeInForce.OPG and req.qty == 1


# --- close mode -----------------------------------------------------------------------------


def _use_close_mode(store: MemStore) -> None:
    s = store.sleeves["s1"]
    cfg = {**s.version.finstrat_config, "execution_mode": "close"}
    store.sleeves["s1"] = replace(s, version=replace(s.version, finstrat_config=cfg))


@pytest.mark.parametrize(
    ("day", "hh", "mm", "due"),
    [
        (date(2026, 11, 4), 15, 45, False),  # 15:45:00: the 15:30 bar is served from 15:45:10
        (date(2026, 11, 4), 15, 46, True),
        (date(2026, 11, 4), 15, 49, False),  # keep a minute before Alpaca's 15:50 cutoff
        (date(2026, 11, 27), 12, 46, True),  # half day closes at 13:00
        (date(2026, 11, 27), 15, 46, False),
        (date(2026, 11, 26), 15, 46, False),  # Thanksgiving
    ],
)
def test_close_window_follows_the_session_close(day, hh, mm, due) -> None:
    now = ny(day, hh, mm).astimezone(UTC)
    start, end = plan_sessions(FakeBroker(lambda: Control("armed")), now, ExecutionMode.CLOSE).submit_window(RunnerConfig())
    assert (start <= now < end) is due


def test_close_mode_submits_cls_orders_and_reconciles_after_the_close() -> None:
    store, broker, book, loader, loaded = _setup()
    _use_close_mode(store)
    day = date(2026, 11, 4)
    evening = ny(date(2026, 11, 3), 20, 30).astimezone(UTC)
    assert tick(store, broker, now=evening, load_fin_ts=loader)["books"]["main"] == {}  # no open-mode sleeve

    out = tick(store, broker, now=ny(day, 15, 46).astimezone(UTC), load_fin_ts=loader)
    assert out["books"]["main"] == {"submitted": 4} and loaded["mode"] is ExecutionMode.CLOSE
    assert {o.time_in_force for o in broker.orders.values()} == {"cls"}
    assert all(c == client_order_id(book.id, day, broker.orders[c].symbol, ExecutionMode.CLOSE) for c in broker.submitted)
    (run,) = store.runs.values()
    assert (run.mode, run.session_date, run.signal_date) == (ExecutionMode.CLOSE, day, day)

    tick(store, broker, now=ny(day, 15, 47).astimezone(UTC), load_fin_ts=loader)
    assert len(broker.submitted) == 4  # idempotent
    broker.fill_all(slip=0.001)
    assert "reconciled" not in tick(store, broker, now=ny(day, 16, 5).astimezone(UTC), load_fin_ts=loader)["books"]["main"]
    assert tick(store, broker, now=ny(day, 16, 16).astimezone(UTC), load_fin_ts=loader)["books"]["main"]["reconciled"]
    (run,) = store.runs.values()
    assert run.detail["execution"]["fill_rate"] == 1.0
    assert run.detail["execution"]["slippage_bps"] == pytest.approx(10.0)


def test_late_preclose_bars_retry_instead_of_halting() -> None:
    store, broker, _, loader, _ = _setup()
    _use_close_mode(store)
    calls = []

    def flaky(*args):
        calls.append(args)
        if len(calls) <= 5:  # more often than a run may otherwise fail
            raise StaleDataError("no bar yet")
        return loader(*args)

    for _ in range(5):
        late = tick(store, broker, now=ny(date(2026, 11, 4), 15, 46).astimezone(UTC), load_fin_ts=flaky)
        assert "not ready" in late["books"]["main"]["error"] and not store.control.halted
    second = tick(store, broker, now=ny(date(2026, 11, 4), 15, 47).astimezone(UTC), load_fin_ts=flaky)
    assert second["books"]["main"]["submitted"] == 4


def test_sleeves_of_the_other_mode_keep_their_shares() -> None:
    store, broker, book, loader, _ = _setup(risk={"max_single_name_fraction": 1.0})
    s1 = store.sleeves["s1"]
    closer = replace(s1.version, id="v2", finstrat_config={**s1.version.finstrat_config, "execution_mode": "close"})
    store.sleeves["s1"] = replace(s1, weight=0.5)
    store.sleeves["s2"] = replace(s1, id="s2", version=closer, weight=0.5)
    store.ledger["s2"] = {"AAA": 100.0}
    broker.pos = {"AAA": 100.0}
    broker.price = {"AAA": 10.0}
    tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    broker.fill_all()
    tick(store, broker, now=ny(date(2026, 11, 4), 9, 50).astimezone(UTC), load_fin_ts=loader)
    assert store.ledger["s2"] == {"AAA": 100.0}
    assert store.ledger["s1"] == {"AAA": 250.0, "BBB": 250.0, "CCC": 250.0, "DDD": 250.0}
    assert store.sleeves["s1"].runs_completed == 1 and store.sleeves["s2"].runs_completed == 0


# --- partial fills, rejections, scheduler, alerts ----------------------------------------------


def _open_run_with_partial_auction():
    store, broker, _, loader, _ = _setup()
    tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    broker.fill_all(partial={"AAA": 200, "BBB": 0})
    return store, broker, loader


def _at(store, broker, loader, hh: int, mm: int):
    return tick(store, broker, now=ny(date(2026, 11, 4), hh, mm).astimezone(UTC), load_fin_ts=loader)


def test_basket_is_completed_after_a_partial_auction() -> None:
    store, broker, loader = _open_run_with_partial_auction()
    assert _at(store, broker, loader, 9, 50)["books"]["main"]["reconciled"] is False
    extra = [broker.orders[c] for c in broker.submitted[4:]]
    assert {(o.symbol, o.qty, o.time_in_force) for o in extra} == {("AAA", 300, "day"), ("BBB", 500, "day")}
    _at(store, broker, loader, 9, 55)
    assert len(broker.submitted) == 6  # still working: nothing is sent twice

    broker.fill_all()
    assert _at(store, broker, loader, 10, 0)["books"]["main"]["reconciled"] is True
    assert store.ledger["s1"] == {"AAA": 500, "BBB": 500, "CCC": 500, "DDD": 500}
    (run,) = store.runs.values()
    quality = run.detail["execution"]
    assert (quality["orders"], quality["unfilled"], quality["fill_rate"]) == (4, [], 1.0)
    assert quality["auction_fill_rate"] == pytest.approx(1200 / 2000)


def test_completion_stops_before_the_close_and_the_next_run_trades_the_rest() -> None:
    store, broker, loader = _open_run_with_partial_auction()
    _at(store, broker, loader, 9, 50)
    _at(store, broker, loader, 15, 20)  # cancels what is still working
    _at(store, broker, loader, 15, 25)
    assert store.ledger["s1"] == {"AAA": 200, "CCC": 500, "DDD": 500}
    tick(store, broker, now=ny(date(2026, 11, 4), 20, 30).astimezone(UTC), load_fin_ts=loader)
    new = {broker.orders[c].symbol: broker.orders[c].qty for c in broker.submitted[6:]}
    assert new == {"AAA": 300, "BBB": 500}


def test_a_late_reconcile_sends_no_completion_orders() -> None:
    store, broker, loader = _open_run_with_partial_auction()
    assert _at(store, broker, loader, 15, 30)["books"]["main"]["reconciled"] is True
    assert len(broker.submitted) == 4


def test_orders_cancelled_by_the_operator_are_not_completed() -> None:
    store, broker, _, loader, _ = _setup()
    tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    broker.cancel_all()
    _at(store, broker, loader, 9, 50)
    assert len(broker.submitted) == 4


def test_an_outage_while_reconciling_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    store, broker, loader = _open_run_with_partial_auction()
    with monkeypatch.context() as m:
        m.setattr(broker, "order_by_client_id", MagicMock(side_effect=ConnectionError("down")))
        assert "down" in _at(store, broker, loader, 9, 50)["books"]["main"]["error"]
    _at(store, broker, loader, 9, 55)
    assert len(broker.submitted) == 6


def test_rejections_are_recorded_with_their_reason_and_halt_past_the_limit() -> None:
    store, broker, _, loader, _ = _setup()
    real = broker.submit_auction

    def reject(mode, *, symbol, **kw):
        if symbol != "DDD":
            raise RuntimeError(f"asset {symbol} is not tradable")
        return real(mode, symbol=symbol, **kw)

    broker.submit_auction = reject
    out = tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    assert "3 order rejections" in out["books"]["main"]["error"] and store.control.halted
    assert {o.symbol: o.error for o in store.orders.values() if o.status == "rejected"} == {
        s: f"asset {s} is not tradable" for s in ("AAA", "BBB", "CCC")
    }


def test_scheduler_polls_inside_the_close_window_and_ingests_once_per_session() -> None:
    broker = FakeBroker(lambda: Control("armed"))
    cfg = RunnerConfig()
    day = date(2026, 11, 4)
    assert seconds_to_next_tick(broker, ny(day, 11).astimezone(UTC), cfg) == 300
    assert seconds_to_next_tick(broker, ny(day, 15, 44).astimezone(UTC), cfg) == 70  # wake at 15:45:10
    assert seconds_to_next_tick(broker, ny(day, 15, 46).astimezone(UTC), cfg) == 15
    assert ingest_due(broker, ny(day, 19).astimezone(UTC), None) is None
    assert ingest_due(broker, ny(day, 19, 31).astimezone(UTC), None) == day
    assert ingest_due(broker, ny(day, 19, 31).astimezone(UTC), day) is None


def test_scheduler_survives_a_failing_ingest() -> None:
    store, broker, _, loader, _ = _setup()
    waits: list[float] = []

    def ingest() -> None:
        if not waits:
            raise ConnectionError("network down")

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_forever(
            store, broker, load_fin_ts=loader, ingest=ingest, sleep=sleep,
            clock=lambda: ny(date(2026, 11, 3), 20, 30).astimezone(UTC),
        )
    assert waits == [60.0, 300.0] and len(broker.submitted) == 4


def test_a_restarted_scheduler_does_not_ingest_the_same_session_again() -> None:
    store, broker, _, loader, _ = _setup()
    ingests: list[int] = []

    def stop(_seconds: float) -> None:
        raise KeyboardInterrupt

    for _start in range(2):
        with pytest.raises(KeyboardInterrupt):
            run_forever(
                store, broker, load_fin_ts=loader, ingest=lambda: ingests.append(1), sleep=stop,
                clock=lambda: ny(date(2026, 11, 3), 20, 30).astimezone(UTC),
            )
    assert len(ingests) == 1 and store.ingested_session == date(2026, 11, 3)


def test_errors_are_posted_to_the_alert_url(monkeypatch) -> None:
    sent = []
    monkeypatch.setenv("SHUNYA_LIVE_ALERT_URL", "http://alerts.invalid/hook")
    monkeypatch.setattr("shunya.live.runner.urllib.request.urlopen", lambda req, timeout: sent.append(req) or MagicMock())
    store, broker, _, loader, _ = _setup(risk={"max_single_name_fraction": 0.5, "max_drawdown": 0.1})
    book = next(iter(store.books.values()))
    store.books[book.id] = replace(book, hwm_equity=120_000.0, last_equity=100_000.0)
    tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    assert b"drawdown" in sent[0].data


def test_close_history_is_loaded_ahead_of_the_window_only() -> None:
    store, broker, _, _, _ = _setup()
    loads: list = []
    day = date(2026, 11, 4)

    def warm(hour: int, minute: int) -> int:
        return warm_close_sleeves(store, broker, ny(day, hour, minute).astimezone(UTC), lambda *a: loads.append(a))

    assert warm(11, 0) == 0  # the sleeve trades at the open
    for key, sleeve in store.sleeves.items():
        version = replace(sleeve.version, finstrat_config={**sleeve.version.finstrat_config, "execution_mode": "close"})
        store.sleeves[key] = replace(sleeve, version=version)
    assert warm(11, 0) == len(store.sleeves) and loads[0][1] == day
    assert warm(15, 40) == warm(15, 46) == 0
    assert warm(18, 0) == len(store.sleeves) and loads[-1][1] == day.replace(day=5)


def test_drift_check_waits_for_pending_orders() -> None:
    store, broker, book, loader, _ = _setup()
    cfg = RunnerConfig()
    store.set_sleeve_positions("s1", {"AAA": 5.0})
    assert check_drift(store, broker, cfg) == {"AAA": {"ledger": 5.0, "broker": 0.0}}
    tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    assert check_drift(store, broker, cfg) == {}  # OPG orders are out: positions are about to change


# --- selling short ------------------------------------------------------------------------------


def _shorting(**config):
    """Long CCC and DDD, short AAA and BBB: the alpha is the price, demeaned. Gross 50,000 USD."""
    store, broker, book, loader, _ = _setup()
    s = store.sleeves["s1"]
    config = {"neutralization": "market", "long_only": False, **config}
    store.sleeves["s1"] = replace(s, version=replace(s.version, finstrat_config=config))
    return store, broker, book, loader


def _evening(store, broker, loader, day: int = 3):
    return tick(store, broker, now=ny(date(2026, 11, day), 20, 30).astimezone(UTC), load_fin_ts=loader)


def test_long_only_decides_whether_a_sleeve_sells_short() -> None:
    store, broker, _, loader = _shorting()
    _evening(store, broker, loader)
    broker.fill_all()
    _at(store, broker, loader, 9, 50)
    shares = store.ledger["s1"]
    assert shares["AAA"] < 0 and shares["BBB"] < 0 < shares["CCC"] and shares["DDD"] > 0
    value = {k: q * broker.price[k] for k, q in shares.items()}
    assert sum(value.values()) == pytest.approx(0.0, abs=100)
    assert sum(map(abs, value.values())) == pytest.approx(50_000, rel=0.01)
    assert shares == broker.pos  # no drift

    store, broker, _, loader = _shorting(long_only=True)
    _evening(store, broker, loader)
    assert {o.side for o in broker.orders.values()} == {"buy"}


def test_a_snapshot_without_the_setting_stays_buy_only() -> None:
    fts, _ = _panel(date(2026, 11, 3))
    assert build_strategy(fts, ALPHA, {"neutralization": "market"}).params.long_only is True
    assert StrategyVersion("v", "old", ALPHA, {}, TICKERS, 60).long_only is True


def test_names_that_cannot_be_borrowed_are_not_shorted() -> None:
    store, broker, _, loader = _shorting()
    broker.not_shortable = {"AAA", "DDD"}
    _evening(store, broker, loader)
    assert {(o.symbol, o.side) for o in broker.orders.values()} == {("BBB", "sell"), ("CCC", "buy"), ("DDD", "buy")}
    (run,) = store.runs.values()
    assert "not shortable: AAA" in run.detail["messages"]


@pytest.mark.parametrize(
    ("settled", "target", "orders"),
    [
        (10, -5, [("sell", 10, False), ("sell", 5, True)]),  # reversal to short
        (-10, 5, [("buy", 10, False), ("buy", 5, True)]),  # reversal to long
        (-10, 0, [("buy", 10, False)]),
        (-10, -4, [("buy", 6, False)]),
        (-4, -10, [("sell", 6, False)]),
        (0, -3, [("sell", 3, False)]),
        (10, 4, [("sell", 6, False)]),
        (10.5, -5, [("sell", 10, False)]),  # half a share is left, so the other side has to wait
    ],
)
def test_orders_never_go_through_zero(settled, target, orders) -> None:
    got = symbol_orders(
        "AAA", round(target - settled), target, settled=settled, working=(0.0, 0.0), coid="id", price=1.0
    )
    assert [(o.side, o.qty, o.after_close) for o in got] == orders


def _reversal():
    """AAA is held long and the signal wants it short."""
    store, broker, _, loader = _shorting()
    store.ledger["s1"], broker.pos = {"AAA": 100.0}, {"AAA": 100.0}
    _evening(store, broker, loader)
    return store, broker, loader


def test_a_reversal_closes_in_the_auction_and_opens_the_other_side_after_it() -> None:
    store, broker, loader = _reversal()
    assert [(o.qty, o.time_in_force) for o in broker.orders.values() if o.symbol == "AAA"] == [(100, "opg")]
    broker.fill_all(partial={"AAA": 60})
    _at(store, broker, loader, 9, 50)  # completes the close
    broker.fill_all()
    _at(store, broker, loader, 9, 55)  # then opens the short
    assert broker.orders[broker.submitted[-1]].time_in_force == "day"
    broker.fill_all()
    assert _at(store, broker, loader, 10, 0)["books"]["main"]["reconciled"] is True
    assert store.ledger["s1"]["AAA"] == broker.pos["AAA"] < 0
    (run,) = store.runs.values()
    assert (run.detail["execution"]["unfilled"], run.detail["execution"]["fill_rate"]) == ([], 1.0)


def test_a_reversal_that_is_too_late_is_left_to_the_next_run() -> None:
    store, broker, loader = _reversal()
    broker.fill_all()
    assert _at(store, broker, loader, 15, 30)["books"]["main"]["reconciled"] is True
    assert "AAA" not in store.ledger["s1"]
    assert [o.status for o in store.orders.values() if o.client_order_id.endswith("-r")] == ["canceled"]
    _evening(store, broker, loader, 4)
    assert broker.orders[broker.submitted[-1]].symbol == "AAA"
    assert broker.orders[broker.submitted[-1]].side == "sell"


def test_sleeve_shares_add_up_to_the_whole_shares_of_the_book() -> None:
    store, broker, book, loader, _ = _setup()
    first = store.sleeves["s1"]
    store.sleeves["s1"] = replace(first, weight=0.3)
    store.sleeves["s2"] = replace(first, id="s2", weight=0.4)
    store.sleeves["s3"] = replace(first, id="s3", weight=0.3, status="paused")
    store.ledger["s3"], broker.pos = {"AAA": 7.0}, {"AAA": 7.0}
    broker.equity = 1_234.0
    plan = plan_sessions(broker, ny(date(2026, 11, 3), 20, 30).astimezone(UTC))
    bp = plan_book(
        book, list(store.sleeves.values()), store.ledger, broker, plan, cfg=RunnerConfig(), load_fin_ts=loader
    )
    for sym, n in bp.target_shares.items():
        rows = [r for r in bp.sleeve_rows if r["symbol"] == sym]
        assert sum(r["target_shares"] for r in rows) == pytest.approx(n)
        assert all(r["target_shares"] == r["prev_shares"] for r in rows if r["sleeve_id"] == "s3")
    assert bp.target_shares["AAA"] >= 7
    fit = bp.summary()["position_fit"]
    assert fit["names_wanted"] == 4 and fit["highest_price"] == {"symbol": "DDD", "price": 40.0}
    assert fit["usd_held"] <= fit["usd_wanted"] * 1.001


def test_alpaca_short_data_is_read_with_its_sign_and_borrow_status() -> None:
    client = MagicMock()
    row = SimpleNamespace(symbol="AAA", side="short", qty="5", market_value="50", current_price="10", avg_entry_price="9")
    client.get_all_positions.return_value = [row]
    asset = {"shortable": True, "borrow_status": "easy_to_borrow"}
    client.get.return_value = [
        {"symbol": "AAA", **asset},
        {"symbol": "BBB", **asset, "borrow_status": "hard_to_borrow"},
        {"symbol": "CCC", **asset, "shortable": False},
        {"symbol": "ZZZ", **asset},
    ]
    broker = AlpacaBroker(client, lambda: Control(state="armed"))
    (p,) = broker.positions()
    assert (p.qty, p.market_value) == (-5.0, -50.0)
    assert broker.shortable({"AAA", "BBB", "CCC"}) == {"AAA"}
    client.get_account.return_value.shorting_enabled = False
    assert broker.shortable({"AAA"}) == set()


def test_the_rest_is_sent_again_until_the_basket_is_complete_or_the_rounds_are_used() -> None:
    store, broker, loader = _open_run_with_partial_auction()  # AAA 200 of 500, BBB none
    _at(store, broker, loader, 9, 36)
    broker.fill_all(partial={"AAA": 100, "BBB": 500})
    _at(store, broker, loader, 9, 41)
    last = broker.orders[broker.submitted[-1]]
    assert (last.symbol, last.qty, last.client_order_id[-2:]) == ("AAA", 200, "-3")
    broker.fill_all(partial={"AAA": 0})
    _at(store, broker, loader, 9, 46)
    broker.fill_all(partial={"AAA": 50})
    assert _at(store, broker, loader, 9, 51)["books"]["main"]["reconciled"] is True  # three rounds, then it stops
    assert [broker.orders[c].qty for c in broker.submitted if "AAA" in c] == [500, 300, 200, 200]
    assert store.ledger["s1"]["AAA"] == 350 and store.ledger["s1"]["BBB"] == 500
    (run,) = store.runs.values()
    assert run.detail["execution"]["unfilled"] == ["AAA"]
    assert run.detail["completed_after_auction"] == ["AAA", "BBB"]


def test_an_incomplete_basket_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []
    monkeypatch.setattr("shunya.live.runner.send_alert", sent.append)
    store, broker, loader = _open_run_with_partial_auction()
    _at(store, broker, loader, 15, 30)  # too late to complete
    assert len(sent) == 1 and "AAA" in sent[0] and "BBB" in sent[0]


def test_money_for_a_name_that_does_not_trade_goes_to_the_others() -> None:
    store, broker, _, loader, _ = _setup()
    broker.not_tradable = {"BBB"}
    tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    usd = {broker.orders[c].symbol: broker.orders[c].qty * broker.price[broker.orders[c].symbol] for c in broker.submitted}
    assert set(usd) == {"AAA", "CCC", "DDD"}
    assert sum(usd.values()) == pytest.approx(50_000, rel=0.002)  # the same total as with all four
    assert usd["DDD"] / usd["AAA"] == pytest.approx(4, rel=0.01)


def test_a_holding_that_does_not_trade_keeps_its_shares() -> None:
    store, broker, _, loader, _ = _setup()
    store.ledger["s1"] = {"BBB": 100}
    broker.pos["BBB"] = 100
    broker.not_tradable = {"BBB"}
    tick(store, broker, now=ny(date(2026, 11, 3), 20, 30).astimezone(UTC), load_fin_ts=loader)
    usd = {broker.orders[c].symbol: broker.orders[c].qty * broker.price[broker.orders[c].symbol] for c in broker.submitted}
    assert "BBB" not in usd and sum(usd.values()) == pytest.approx(48_000, rel=0.002)
