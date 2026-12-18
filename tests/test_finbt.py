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
        bt.results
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
    assert "ff_single_factor" in out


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
