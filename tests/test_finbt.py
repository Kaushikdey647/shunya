"""Tests for FinBT backtesting wrapper."""

from __future__ import annotations

import jax.numpy as jnp
import pandas as pd
import pytest

from shunya.algorithm.finbt import FinBT
from shunya.algorithm.finbt_results import FinBTResults
from shunya.algorithm.finstrat import FinStrat

from tests.conftest import make_stub_fints


def _close_algo(ctx) -> jnp.ndarray:
    return ctx.close.latest.astype(jnp.float32)


def test_finbt_runs_and_returns_metrics():
    tickers = ["AAA", "BBB"]
    dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    fts = make_stub_fints(tickers, dates, base_price=100.0)
    fs = FinStrat(
        fts,
        _close_algo,
        neutralization="market",
    )
    bt = FinBT(fs, fts, cash=50_000.0)
    with pytest.raises(RuntimeError):
        bt.results
    res = bt.run()
    assert isinstance(res, FinBTResults)
    assert bt.results is res
    out = res.to_dict()
    assert res.metrics == out["metrics"]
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
        neutralization="sector",
    )
    out = FinBT(fs, fts, cash=50_000.0).run().to_dict()
    assert out["metrics"]["end_value"] > 0.0
    assert "max_group_gross_share_pct" in out["metrics"]


def test_finbt_results_trim_pre_execution_by_default() -> None:
    tickers = ["AAA", "BBB"]
    dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    fts = make_stub_fints(tickers, dates, base_price=100.0)

    fs = FinStrat(
        fts,
        _close_algo,
        neutralization="none",
        signal_delay=2,
    )
    res = FinBT(fs, fts, cash=50_000.0).run()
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
        seen.append((ctx.vwap.latest, ctx.trade_count.latest))
        return ctx.cs.rank(ctx.close.latest - ctx.vwap.latest) * ctx.trade_count.latest

    fs = FinStrat(fts, alpha, neutralization="market")
    out = FinBT(fs, fts, cash=50_000.0).run().to_dict()
    assert out["metrics"]["end_value"] > 0.0
    vwap, trades = seen[-1]
    assert [float(v) for v in vwap] == [99.0, 100.0, 101.0]
    assert [float(v) for v in trades] == [1000.0, 2000.0, 3000.0]
    assert out["trade_events"], "alpha produced no orders"


def test_context_fields_match_between_tensor_bundle_and_pandas_fallback(monkeypatch) -> None:
    fts = _fts_with_alpaca_fields()
    fts.df.loc[("BBB", pd.Timestamp("2020-01-06")), ["VWAP", "TradeCount"]] = float("nan")
    fs = FinStrat(fts, _close_algo, neutralization="none")
    tickers = ["AAA", "BBB", "CCC"]
    via_bundle = fs.context_at("2020-01-07", tickers=tickers)
    monkeypatch.setattr(fts, "get_or_build_context_ohlcv_tensor_bundle", lambda: None)
    via_pandas = fs.context_at("2020-01-07", tickers=tickers)
    for field in ("open", "close", "volume", "vwap", "trade_count"):
        a = getattr(via_bundle, field).data
        b = getattr(via_pandas, field).data
        assert a.shape == b.shape and bool(jnp.array_equal(a, b, equal_nan=True)), field
    assert bool(jnp.isnan(via_bundle.trade_count.data[-2, 1]))


def test_context_without_trade_count_column_is_nan() -> None:
    fts = make_stub_fints(["AAA", "BBB"], ["2020-01-02", "2020-01-03"])
    fs = FinStrat(fts, _close_algo, neutralization="none")
    ctx = fs.context_at("2020-01-03", tickers=["AAA", "BBB"])
    assert bool(jnp.all(jnp.isnan(ctx.trade_count.data)))
    assert bool(jnp.all(jnp.isnan(ctx.vwap.data)))  # the stub panel has no VWAP column either
