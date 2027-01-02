"""Tests for FinBT backtesting wrapper."""

from __future__ import annotations

from dataclasses import asdict

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from shunya.algorithm.backtest_config import ConstraintsConfig, CostModel
from shunya.algorithm.finbt import FinBT
from shunya.algorithm.finbt_results import FinBTResults
from shunya.algorithm.finstrat import FinStrat, FinStratParams
from shunya.algorithm.lot_sizing import WholeShareSizer
from shunya.algorithm.simulator import simulate

from tests.conftest import make_stub_fints


def _close_algo(ctx) -> jnp.ndarray:
    return ctx.close


def test_finbt_runs_and_returns_metrics():
    tickers = ["AAA", "BBB"]
    dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    fts = make_stub_fints(tickers, dates, base_price=100.0)
    fs = FinStrat(
        fts,
        _close_algo,
        FinStratParams(neutralization="market"),
    )
    bt = FinBT(fs, cash=50_000.0)
    with pytest.raises(RuntimeError):
        _ = bt.results
    res = bt.run()
    assert isinstance(res, FinBTResults)
    assert bt.results is res
    out = res.to_dict()
    assert asdict(res.metrics) == out["metrics"]
    assert "metrics" in out
    assert "equity_curve" in out
    assert "turnover_history" in out
    assert "avg_turnover_pct" in out["metrics"]
    assert "exposure_history" in out
    assert isinstance(out["exposure_history"], pd.DataFrame)
    assert "trade_events" in out
    assert isinstance(out["trade_events"], list)
    assert "return_quantiles" in out
    assert "tearsheet_summary" in out
    assert "yearly_returns" in out


def test_finbt_sector_neutralization_uses_sector_column():
    tickers = ["AAA", "BBB"]
    dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    fts = make_stub_fints(tickers, dates, base_price=100.0)
    for t in tickers:
        for d in dates:
            fts.df.loc[(t, d), "Sector"] = "Tech" if t == "AAA" else "Energy"

    fs = FinStrat(
        fts,
        _close_algo,
        FinStratParams(neutralization="sector"),
    )
    out = FinBT(fs, cash=50_000.0).run().to_dict()
    assert out["metrics"]["end_value"] > 0.0
    assert "max_group_gross_share_pct" in out["metrics"]


def test_finbt_results_trim_pre_execution_by_default() -> None:
    tickers = ["AAA", "BBB"]
    dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    fts = make_stub_fints(tickers, dates, base_price=100.0)

    fs = FinStrat(
        fts,
        _close_algo,
        FinStratParams(neutralization="none",
        signal_delay=2),
    )
    res = FinBT(fs, cash=50_000.0).run()
    out_trim = res.to_dict()
    out_full = res.to_dict(include_pre_execution=True)

    assert len(out_full["equity_curve"]) >= len(out_trim["equity_curve"])
    assert out_trim["metrics"]["execution_start"] is not None
    assert bool(out_trim["metrics"]["trimmed_pre_execution"]) is True


def _fts_with_alpaca_fields():
    tickers = ["AAA", "BBB", "CCC"]
    dates = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]
    fts = make_stub_fints(tickers, dates, base_price=100.0)
    for i, t in enumerate(tickers):
        for d in dates:
            fts.df.loc[(t, pd.Timestamp(d)), "VWAP"] = 99.0 + i
            fts.df.loc[(t, pd.Timestamp(d)), "TradeCount"] = 1000.0 * (i + 1)
    return fts


def test_alpha_using_vwap_and_trade_count_runs_in_backtest() -> None:
    fts = _fts_with_alpaca_fields()
    seen: list = []

    def alpha(ctx) -> jnp.ndarray:
        seen.append((ctx.vwap.data[-1], ctx.trade_count.data[-1]))
        return ctx.cs.rank(ctx.close - ctx.vwap) * ctx.trade_count

    fs = FinStrat(fts, alpha, FinStratParams(neutralization="market"))
    out = FinBT(fs, cash=50_000.0).run().to_dict()
    assert out["metrics"]["end_value"] > 0.0
    vwap, trades = seen[-1]
    assert [float(v) for v in vwap] == [99.0, 100.0, 101.0]
    assert [float(v) for v in trades] == [1000.0, 2000.0, 3000.0]
    assert out["trade_events"], "alpha produced no orders"


def test_panel_context_keeps_gap_fields_nan() -> None:
    fts = _fts_with_alpaca_fields()
    fts.df.loc[("BBB", pd.Timestamp("2020-01-06")), ["VWAP", "TradeCount"]] = float("nan")
    ctx = FinStrat(fts, _close_algo, FinStratParams(neutralization="none")).panel_context()
    assert ctx.close.shape == (4, 3)
    assert bool(jnp.isnan(ctx.trade_count.data[2, 1])) and bool(jnp.isnan(ctx.vwap.data[2, 1]))
    assert float(ctx.trade_count.data[3, 1]) == 2000.0


def test_context_without_trade_count_column_is_nan() -> None:
    fts = make_stub_fints(["AAA", "BBB"], ["2020-01-02", "2020-01-03"])
    ctx = FinStrat(fts, _close_algo, FinStratParams(neutralization="none")).panel_context()
    assert bool(jnp.all(jnp.isnan(ctx.trade_count.data)))
    assert bool(jnp.all(jnp.isnan(ctx.vwap.data)))  # the stub panel has no VWAP column either


def test_simulator_fills_next_open_with_capped_slippage_and_commission() -> None:

    o = np.array([[10.0, 10.0], [11.0, 20.0], [12.0, 20.0]])
    c = np.array([[10.0, 10.0], [11.0, 20.0], [12.0, 20.0]])
    h = np.array([[10.5, 10.5], [11.05, 21.0], [12.5, 21.0]])
    lo = np.array([[9.5, 9.5], [10.5, 19.0], [11.0, 19.9]])
    out = simulate(
        open_=o, high=h, low=lo, close=c, volume=np.full((3, 2), 1e6),
        weights=np.full((3, 2), 0.5), active=np.ones((3, 2), bool), rebalance=np.ones(3, bool),
        codes=np.zeros((3, 2), np.int32), num_groups=1,
        cash=1000.0, costs=CostModel(0.001, 0.01), constraints=ConstraintsConfig(),
    )
    # Bar 0 sizes 500 USD per name on the close; nothing fills until bar 1's open.
    np.testing.assert_allclose(out.fill_size[0], [0.0, 0.0])
    np.testing.assert_allclose(out.fill_size[1], [50.0, 50.0])
    # Buys pay open * 1.01, capped at the bar's high (11.05 < 11.11).
    np.testing.assert_allclose(out.fill_price[1], [11.05, 20.2], rtol=1e-6)
    cash1 = 1000.0 - (50 * 11.05 + 50 * 20.2) * 1.001
    np.testing.assert_allclose(out.equity[1], cash1 + 50 * 11.0 + 50 * 20.0, rtol=1e-6)
    # Bar 1 rebalances to half the (lower) equity each: both names sell at bar 2's open,
    # receiving open * 0.99 floored at the low (19.8 -> 19.9).
    assert (out.fill_size[2] < 0).all()
    np.testing.assert_allclose(out.fill_price[2], [11.88, 19.9], rtol=1e-6)
    np.testing.assert_allclose(out.targets[1], [out.equity[1] / 2] * 2, rtol=1e-6)


def _run_sim(close: np.ndarray, weights: np.ndarray, **kw):
    """Simulate with open = close, no spread and no costs unless given; NaN close = no bar."""
    o = kw.pop("open_", close)
    return simulate(
        open_=o, high=np.fmax(o, close), low=np.fmin(o, close), close=close, volume=np.where(np.isfinite(close), 1e6, np.nan),
        weights=weights, active=kw.pop("active", np.isfinite(close)), rebalance=np.ones(len(close), bool),
        codes=np.zeros(close.shape, np.int32), num_groups=1, cash=1000.0,
        costs=kw.pop("costs", CostModel(0.0, 0.0)), constraints=ConstraintsConfig(), **kw,
    )


def test_simulator_holds_through_a_halt_without_trading() -> None:
    nan = np.nan
    close = np.array([[10.0, 10.0], [10.0, 10.0], [nan, 10.0], [8.0, 10.0], [8.0, 10.0]])
    out = _run_sim(close, np.full((5, 2), 0.5))
    assert out.fill_size[2, 0] == 0 and out.fill_size[3, 0] == 0  # nothing fills, and no order was placed in the halt
    np.testing.assert_allclose(out.equity, [1000, 1000, 1000, 900, 900])  # marked at 10 until it reopens at 8
    np.testing.assert_allclose(out.targets[2], [500, 500])  # the held value, not 0
    assert not out.delisted.any()


def test_simulator_exits_a_delisted_name_once_at_its_last_close() -> None:
    nan = np.nan
    close = np.array([[10.0, 10.0], [10.0, 10.0], [6.0, 10.0], [nan, 10.0], [nan, 10.0]])
    out = _run_sim(close, np.array([[0.5, 0.5]] * 3 + [[0.0, 1.0]] * 2), costs=CostModel(0.01, 0.0))
    assert np.argwhere(out.delisted).tolist() == [[3, 0]]
    np.testing.assert_allclose((out.fill_size[3, 0], out.fill_price[3, 0]), (-49.5, 6.0))  # 1% commission trimmed 50 to 49.5
    other = abs(out.fill_size[3, 1]) * 10.0 * 0.01  # only the surviving name pays commission
    np.testing.assert_allclose(out.equity[3], out.equity[2] - other, rtol=1e-6)
    assert out.targets[3, 0] == 0


def test_simulator_ignores_a_name_until_it_lists() -> None:
    close = np.array([[np.nan, 10.0], [np.nan, 10.0], [20.0, 10.0], [22.0, 10.0]])
    out = _run_sim(close, np.array([[0.0, 1.0]] * 2 + [[0.5, 0.5]] * 2))
    assert (out.fill_size[:3, 0] == 0).all() and out.fill_size[3, 0] > 0
    assert np.isfinite(out.equity).all() and not out.delisted.any()


def test_simulator_matches_a_plain_loop_on_random_gaps() -> None:
    rng = np.random.default_rng(7)
    bars, n = 120, 8
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (bars, n)), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.005, (bars, n)))
    gone = rng.random((bars, n)) < 0.1
    gone[:40, 0] = True  # IPO
    gone[70:, 1] = True  # delisting
    close, open_ = np.where(gone, np.nan, close), np.where(gone, np.nan, open_)
    has = ~gone
    raw = np.where(has, rng.normal(0, 1, (bars, n)), 0.0)
    weights = raw / np.abs(raw).sum(axis=1, keepdims=True)
    slip, comm = 0.001, 0.0005
    out = _run_sim(close, weights, open_=open_, costs=CostModel(comm, slip))

    cash, shares, order, mark = 1000.0, np.zeros(n), np.zeros(n), np.zeros(n)
    for t in range(bars):
        for j in range(n):
            if has[t, j] and order[j]:
                o, c = open_[t, j], close[t, j]
                price = min(o * (1 + slip), max(o, c)) if order[j] > 0 else max(o * (1 - slip), min(o, c))
                cash -= order[j] * price + abs(order[j]) * price * comm
                shares[j] += order[j]
            if not has[t:, j].any() and shares[j]:
                cash += shares[j] * mark[j]
                shares[j] = 0.0
            if has[t, j]:
                mark[j] = close[t, j]
        equity = cash + (shares * mark).sum()
        assert out.equity[t] == pytest.approx(equity, rel=1e-4)
        order = np.array([weights[t, j] * equity / close[t, j] - shares[j] if has[t, j] else 0.0 for j in range(n)])


def _fts_with_ipo_and_delisting():
    dates = [d.date().isoformat() for d in pd.bdate_range("2020-01-01", periods=8)]
    fts = make_stub_fints(["AAA", "BBB", "IPO", "OLD"], dates)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    for d in dates[:3]:
        fts.df.loc[("IPO", pd.Timestamp(d)), cols] = np.nan
    fts.df = fts.df.drop([("OLD", pd.Timestamp(d)) for d in dates[5:]])  # no rows at all, unlike NaN rows
    return fts, dates


def test_finbt_partial_history_keeps_the_full_window_and_flags_the_exit() -> None:
    fts, dates = _fts_with_ipo_and_delisting()
    fs = FinStrat(fts, _close_algo, FinStratParams(neutralization="none"))
    res = FinBT(fs, cash=1000.0).run()
    assert [d.date().isoformat() for d, _ in res.raw_equity_curve] == dates
    exits = [(e.ticker, e.ts.date().isoformat(), e.price) for e in res.raw_trade_events if e.delisted]
    assert exits == [("OLD", dates[5], 100.0)]
    assert min(e.ts for e in res.raw_trade_events if e.ticker == "IPO").date().isoformat() == dates[4]


def test_finbt_rejects_a_ticker_without_any_bar() -> None:
    fts = make_stub_fints(["AAA", "BBB", "NONE"], ["2020-01-02", "2020-01-03"])
    fts.df.loc["NONE", "Close"] = np.nan
    fs = FinStrat(fts, _close_algo, FinStratParams(neutralization="none"))
    with pytest.raises(ValueError, match="no OHLCV bars for .*NONE"):
        FinBT(fs).run()


def _walk(days: int = 60) -> np.ndarray:
    rng = np.random.default_rng(4)
    steps = rng.normal(0, 0.01, (days, 1)) + rng.normal(0, 0.01, (days, 4))
    return np.array([20.0, 45.0, 90.0, 700.0]) * np.exp(np.cumsum(steps, axis=0))


def test_whole_share_backtest_holds_whole_shares_at_raw_prices() -> None:
    close = _walk()
    ratio = np.full_like(close, 1.0)
    ratio[:30, 0] = 2.0  # a 2:1 split on bar 30: one raw share was worth two adjusted ones
    sizer = WholeShareSizer(close, ratio)
    out = _run_sim(close, np.full(close.shape, 0.25), raw_ratio=ratio, sizer=sizer.fit)
    raw = np.cumsum(out.fill_size, axis=0) / ratio
    np.testing.assert_allclose(raw[1:], np.round(raw[1:]), atol=1e-3)
    assert (raw[1:, 3] == 0).all()  # 700 a share does not fit into 1,000
    assert (raw[1:, :3].sum(axis=1) > 0).all()
    used = np.abs(out.targets).sum(axis=1) / out.equity
    assert used.max() <= 1.0011 and used.mean() > 0.8


def test_replay_makes_the_same_trades_at_other_costs() -> None:
    close, weights = _walk(), np.full((60, 4), 0.25)
    sizer = WholeShareSizer(close, np.ones_like(close))
    base = _run_sim(close, weights, sizer=sizer.fit)
    again = _run_sim(close, weights, sizer=sizer.replay, costs=CostModel(0.01, 0.0))
    np.testing.assert_allclose(again.fill_size, base.fill_size, atol=1e-4)
    assert again.equity[-1] < base.equity[-1]


@pytest.mark.parametrize("cash", [1_000.0, 1_000_000.0])
def test_finbt_whole_shares_matter_for_small_books_only(cash: float) -> None:
    fts, _ = _fts_with_ipo_and_delisting()
    fs = FinStrat(fts, _close_algo, FinStratParams(neutralization="none"))
    bt = FinBT(fs, cash=cash, whole_shares=True)
    res = bt.run()
    sizes = np.array([e.size for e in res.raw_trade_events])
    np.testing.assert_allclose(sizes, np.round(sizes), atol=1e-3)
    ideal = FinBT(fs, cash=cash).run()
    gap = abs(res.raw_exposure_history[-1][1] - ideal.raw_exposure_history[-1][1])
    assert gap < (0.2 if cash < 10_000 else 0.001)
    assert len(bt.cost_sensitivity()) == 5
