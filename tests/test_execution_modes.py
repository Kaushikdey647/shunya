"""``open`` / ``close`` execution, costs, warm-up and long-only behaviour of FinStrat + FinBT."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shunya.algorithm.backtest_config import ConstraintsConfig, CostModel
from shunya.algorithm.finbt import FinBT
from shunya.algorithm.finstrat import FinStrat, FinStratParams
from shunya.algorithm.regulatory_fees import FeeSchedule, fee_schedule
from shunya.algorithm.simulator import CloseFills, simulate
from shunya.enums import ExecutionMode
from tests.conftest import make_stub_fints

DATES = pd.bdate_range("2024-01-02", periods=6)
FREE = CostModel(regulatory_fees=False)


def _sim(close: np.ndarray, weights: np.ndarray, *, costs: CostModel = CostModel(0.0, 0.0), **kw):
    ones = np.ones_like(close)
    return simulate(
        open_=kw.pop("open_", close), high=close * 2, low=close * 0.5, close=close,
        volume=kw.pop("volume", ones * 1e6), weights=weights, active=ones.astype(bool),
        rebalance=np.ones(len(close), dtype=bool), codes=np.zeros(close.shape, dtype=np.int32), num_groups=1,
        cash=1000.0, costs=costs, constraints=ConstraintsConfig(), **kw,
    )


def test_close_mode_sizes_on_the_preclose_price_and_fills_at_the_official_close_same_day() -> None:
    pre = np.array([[10.0, 20.0], [10.0, 20.0]])
    official = np.array([[11.0, 20.0], [12.0, 20.0]])
    out = _sim(
        pre, np.array([[1.0, 0.0], [1.0, 0.0]]),
        close_fills=CloseFills(official, official * 1.1, official * 0.9),
    )
    # Day 0: 1000 / 10 = 100 shares wanted at the pre-close price, bought at 11 the same day.
    np.testing.assert_allclose((out.fill_size[0, 0], out.fill_price[0, 0]), (100.0, 11.0))
    np.testing.assert_allclose(out.equity[0], 1000.0, rtol=1e-6)  # marked at the price just paid
    # Day 1: equity at the pre-close mark is -100 + 100 * 10 = 900 -> 90 shares; the rest sold at 12.
    np.testing.assert_allclose((out.fill_size[1, 0], out.fill_price[1, 0]), (-10.0, 12.0))
    np.testing.assert_allclose(out.equity[1], 1100.0, rtol=1e-6)


def test_close_mode_without_an_official_close_does_not_trade() -> None:
    pre = np.full((2, 2), 10.0)
    official = np.array([[np.nan, 10.0], [10.0, 10.0]])
    out = _sim(pre, np.full((2, 2), 0.5), close_fills=CloseFills(official, official, official))
    np.testing.assert_allclose(out.fill_size[0], [0.0, 50.0])
    np.testing.assert_allclose(out.fill_size[1], [50.0, 0.0])


def _panel(mode: ExecutionMode):
    fts = make_stub_fints(["AAA", "BBB", "CCC"], DATES)
    step = {"AAA": 1.0, "BBB": -0.5, "CCC": 0.2}
    day = {d: i for i, d in enumerate(DATES)}
    fts.df["Close"] = [100.0 + step[t] * day[d] for t, d in fts.df.index]
    if mode is ExecutionMode.CLOSE:
        fts.execution_mode = mode
        fts.df["FillClose"] = fts.df["Close"] + 0.25
        fts.df["FillHigh"], fts.df["FillLow"] = fts.df["High"] + 10, fts.df["Low"] - 10
    return fts


def test_finbt_close_mode_end_to_end_and_fill_prices_stay_out_of_the_context() -> None:
    fts = _panel(ExecutionMode.CLOSE)
    seen = {}

    def alpha(ctx):
        seen["features"] = sorted(ctx.features)
        return ctx.close

    params = FinStratParams(neutralization="none", execution_mode="close")
    out = FinBT(FinStrat(fts, alpha, params), costs=FREE).run().to_dict()
    assert seen["features"] == []
    first = [e for e in out["trade_events"] if e["ts"] == DATES[0]]
    assert len(first) == 3 and all(e["price"] == pytest.approx(100.25) for e in first)  # filled on day 0


def test_strategy_and_panel_modes_must_match() -> None:
    with pytest.raises(ValueError, match="execution_mode='close'"):
        FinStrat(_panel(ExecutionMode.OPEN), lambda ctx: ctx.close, FinStratParams(execution_mode="close"))


def test_long_only_drops_shorts_and_keeps_gross_one() -> None:
    fts = _panel(ExecutionMode.OPEN)
    both = FinStrat(fts, lambda ctx: ctx.close, FinStratParams()).weights().weights[-1]
    long = FinStrat(fts, lambda ctx: ctx.close, FinStratParams(long_only=True)).weights().weights[-1]
    assert (both < 0).any()
    np.testing.assert_allclose(long, np.clip(both, 0, None) / np.clip(both, 0, None).sum(), atol=1e-6)


def test_warm_up_bars_without_targets_are_not_counted() -> None:
    fts = _panel(ExecutionMode.OPEN)

    def alpha(ctx):  # undefined for the first three bars
        return ctx.close - ctx.ts.delay(ctx.close, 3)

    params = FinStratParams(neutralization="none", nan_policy="zero_fill")
    res = FinBT(FinStrat(fts, alpha, params), costs=FREE).run()
    assert res.execution_start == DATES[3]
    assert res.equity_curve.index[0] == DATES[3]
    assert len(res.to_dict(include_pre_execution=True)["equity_curve"]) == len(DATES)


def test_results_end_hides_later_bars_from_every_view() -> None:
    fts = _panel(ExecutionMode.OPEN)
    res = FinBT(FinStrat(fts, lambda ctx: ctx.close, FinStratParams()), costs=FREE).run()
    out = res.to_dict(end=DATES[4])
    assert out["equity_curve"].index.max() == DATES[3]
    assert max(e["ts"] for e in out["trade_events"]) == DATES[3]
    assert max(dt for dt, _ in out["target_history"]) == DATES[3]
    assert out["metrics"]["end_value"] == pytest.approx(out["equity_curve"]["Equity"].iloc[-1])


# --- costs ------------------------------------------------------------------------------------------


def test_fee_schedule_uses_the_rate_of_the_trade_date() -> None:
    f = fee_schedule(pd.DatetimeIndex(["2025-05-13", "2025-05-14", "2026-04-03", "2026-04-06"]))
    np.testing.assert_allclose(f.sec, [27.8e-6, 0.0, 0.0, 20.6e-6])
    np.testing.assert_allclose(f.taf, [0.000166, 0.000166, 0.000195, 0.000195])


def test_regulatory_fees_hit_sells_only_on_unadjusted_shares() -> None:
    close = np.full((3, 1), 10.0)
    fees = FeeSchedule(np.full(3, 0.001), np.full(3, 0.01), np.full(3, 0.5))
    out = _sim(close, np.array([[1.0], [0.0], [0.0]]), fees=fees, raw_ratio=np.full((3, 1), 4.0))
    np.testing.assert_allclose(out.equity[1], 1000.0)  # buying 100 shares is free
    # Sell 100 adjusted = 25 actual shares: 0.1% of 1000 + 25 * 0.01.
    np.testing.assert_allclose(out.equity[2], 1000.0 - 1.0 - 0.25, rtol=1e-6)


def test_impact_grows_with_the_square_root_of_participation() -> None:
    close = np.full((2, 1), 10.0)
    small = _sim(close, np.ones((2, 1)), costs=CostModel(impact_frac=0.02), volume=np.full((2, 1), 1e4))
    large = _sim(close, np.ones((2, 1)), costs=CostModel(impact_frac=0.02), volume=np.full((2, 1), 1e2))
    np.testing.assert_allclose(small.fill_price[1, 0], 10.0 * 1.002, rtol=1e-6)  # 1% of volume
    np.testing.assert_allclose(large.fill_price[1, 0], 10.0 * 1.02, rtol=1e-6)  # 100% of volume


def test_cost_sensitivity_is_monotonic_and_leaves_results_alone() -> None:
    fts = _panel(ExecutionMode.OPEN)

    def alpha(ctx):
        return ctx.close - ctx.ts.delay(ctx.close, 1)

    bt = FinBT(
        FinStrat(fts, alpha, FinStratParams(nan_policy="zero_fill")), costs=CostModel(commission=0.001, slippage_frac=0.001)
    )
    base = bt.run().metrics.total_return_pct
    rows = bt.cost_sensitivity()
    assert [r.multiplier for r in rows] == [0.0, 1.0, 1.5, 2.0, 5.0]
    assert all(a.total_return_pct > b.total_return_pct for a, b in zip(rows, rows[1:], strict=False))
    assert rows[1].total_return_pct == pytest.approx(base) and bt.results.metrics.total_return_pct == base


def test_short_positions_pay_the_borrow_fee_for_every_night() -> None:
    close = np.full((4, 1), 10.0)
    costs = CostModel(borrow_rate=0.36, regulatory_fees=False)  # 0.1% a night
    short = _sim(close, np.full((4, 1), -1.0), costs=costs, nights=np.array([0.0, 1.0, 1.0, 3.0]))
    # The short opens on day 1, so the first night is the one into day 2; the last bar follows a weekend.
    np.testing.assert_allclose(short.equity, [1000.0, 1000.0, 999.0, 996.0], rtol=1e-6)
    long = _sim(close, np.ones((4, 1)), costs=costs)
    np.testing.assert_allclose(long.equity, 1000.0)


def _weights(scores: list[float], **params) -> np.ndarray:
    strat = FinStrat(
        _panel(ExecutionMode.OPEN),
        lambda ctx: np.tile(np.array(scores, dtype=np.float32), (len(DATES), 1)),
        FinStratParams(neutralization="none", **params),
    )
    return strat.weights().weights[-1]


def test_signal_exposure_leaves_the_rest_in_cash_and_never_borrows() -> None:
    np.testing.assert_allclose(_weights([0.3, 0.2, 0.0], exposure="signal"), [0.3, 0.2, 0.0], atol=1e-6)
    np.testing.assert_allclose(_weights([1.0, 0.5, 0.5], exposure="signal"), [0.5, 0.25, 0.25], atol=1e-6)
    np.testing.assert_allclose(_weights([0.3, 0.2, 0.0]), [0.6, 0.4, 0.0], atol=1e-6)  # the default invests it all


def test_signal_exposure_cap_does_not_move_money_to_other_names() -> None:
    np.testing.assert_allclose(
        _weights([0.6, 0.2, 0.0], exposure="signal", max_single_weight=0.4), [0.4, 0.2, 0.0], atol=1e-6
    )
    np.testing.assert_allclose(_weights([-0.3, 0.2, 0.0], exposure="signal", long_only=True), [0.0, 0.2, 0.0], atol=1e-6)


def test_finbt_keeps_uninvested_money_as_cash() -> None:
    fts = _panel(ExecutionMode.OPEN)
    strat = FinStrat(
        fts, lambda ctx: np.full(ctx.close.shape, 0.1, dtype=np.float32),
        FinStratParams(neutralization="none", exposure="signal"),
    )
    res = FinBT(strat, costs=FREE).run()
    assert all(gross == pytest.approx(0.3, abs=1e-4) for _, gross, _, _ in res.raw_exposure_history)


def test_context_finds_the_column_of_a_ticker() -> None:
    ctx = FinStrat(_panel(ExecutionMode.OPEN), lambda ctx: ctx.close).panel_context(["CCC", "AAA"])
    assert ctx.tickers == ("AAA", "CCC") and ctx.column("CCC") == 1
    with pytest.raises(KeyError, match="BBB"):
        ctx.column("BBB")


def test_target_volatility_uses_the_joint_movement_of_all_names() -> None:
    dates = pd.bdate_range("2024-01-02", periods=40)
    fts = make_stub_fints(["AAA", "BBB", "CCC"], dates)
    moves = np.random.default_rng(0).normal(0, 0.02, (40, 2))
    paths = {"AAA": moves[:, 0], "BBB": moves[:, 0], "CCC": -moves[:, 0]}  # two twins and their hedge
    close = {t: 100 * np.cumprod(1 + r) for t, r in paths.items()}
    day = {d: i for i, d in enumerate(dates)}
    fts.df["Close"] = [close[t][day[d]] for t, d in fts.df.index]

    def last(scores: list[float]) -> np.ndarray:
        params = FinStratParams(neutralization="none", target_volatility=0.10, volatility_days=20)
        w = FinStrat(fts, lambda ctx: np.tile(np.array(scores, np.float32), (40, 1)), params).weights().weights
        assert not w[:20].any()  # no full window yet: nothing is held
        return w[-1]

    twins = last([0.5, 0.5, 0.0])
    expected = 0.10 / (paths["AAA"][-20:].std(ddof=1) * 252**0.5)
    np.testing.assert_allclose(twins.sum(), expected, rtol=1e-3)
    np.testing.assert_allclose(last([0.5, 0.0, 0.5]).sum(), 1.0, atol=1e-3)  # hedged: no reason to shrink


@pytest.mark.parametrize("bad", [{"target_volatility": 0.0}, {"volatility_days": 5}])
def test_volatility_settings_are_checked(bad) -> None:
    with pytest.raises(ValueError, match="volatility"):
        FinStratParams(**bad)


def test_names_outside_the_universe_of_the_day_have_no_score_and_are_sold() -> None:
    fts = _panel(ExecutionMode.OPEN)
    members = pd.DataFrame({"AAA": [True, False], "BBB": [True, True]}, index=[DATES[1], DATES[3]])  # CCC: never
    seen = {}

    def alpha(ctx):
        seen["ranks"] = np.asarray(ctx.cs.rank(ctx.close).data)
        return ctx.close

    strat = FinStrat(fts, alpha, FinStratParams(neutralization="none", long_only=True), members=members)
    weights = np.asarray(strat.weights().weights)
    assert (weights[0] == 0).all()  # before the first row nobody is a member
    assert (weights[1:3, :2] > 0).all() and (weights[:, 2] == 0).all()
    np.testing.assert_allclose(weights[3:], [[0.0, 1.0, 0.0]] * 3, atol=1e-6)
    np.testing.assert_allclose(seen["ranks"][2], [1.0, 0.0, 0.5])  # CCC is not ranked: the midpoint for no value
    events = FinBT(strat, costs=FREE).run().to_dict()["trade_events"]
    sold = [e for e in events if e["ticker"] == "AAA" and e["side"] == "sell"]
    assert [e["ts"] for e in sold] == [DATES[4]] and sold[0]["size"] > 499  # all of it, at the next open
