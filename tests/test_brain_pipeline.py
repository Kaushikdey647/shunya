"""BRAIN-style pipeline math: neutralization, scale, decay, golden vectors."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from shunya.algorithm.cross_section import neutralize_market, rank, winsorize
from shunya.algorithm.finstrat import FinStrat, FinStratParams

from tests.conftest import make_stub_fints


def test_neutralize_market_ignores_nan_and_sum_zero():
    s = jnp.array([1.0, 2.0, float("nan"), 4.0], dtype=jnp.float32)
    c = neutralize_market(s)
    # finite mean = (1+2+4)/3
    assert float(jnp.sum(c)) == pytest.approx(0.0, abs=1e-5)
    assert float(c[2]) == 0.0


def test_gross_scaling_invariants_after_market_neutral():
    tickers = ["A", "B", "C", "D"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=50.0)
    cap = 20_000_000.0

    def algo(ctx) -> jnp.ndarray:
        # monotone scores 0 .. 1 like BRAIN rank output
        n = ctx.n_tickers
        return jnp.broadcast_to(jnp.linspace(0.0, 1.0, n, dtype=jnp.float32), ctx.close.shape)

    fs = FinStrat(
        fts,
        algo,
        FinStratParams(neutralization="market",
        truncation=0.0),
    )
    arr = fs.weights().weights[-1] * cap
    assert np.sum(arr) == pytest.approx(0.0, abs=1.0)
    assert np.sum(np.abs(arr)) == pytest.approx(cap, rel=1e-5)


def test_winsorize_all_nan_returns_zeros():
    x = jnp.array([float("nan"), float("nan")], dtype=jnp.float32)
    y = winsorize(x, 0.1)
    assert float(jnp.sum(jnp.abs(y))) == 0.0


def test_rank_maps_non_finite_to_midpoint():
    x = jnp.array([3.0, float("nan"), 1.0], dtype=jnp.float32)
    r = rank(x)
    assert (float(r[0]), float(r[1]), float(r[2])) == (1.0, 0.5, 0.0)


def test_linear_decay_matches_brain_weights():
    tickers = ["A", "B"]
    dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    fts = make_stub_fints(tickers, dates, base_price=100.0)

    def algo(ctx) -> jnp.ndarray:
        return jnp.ones(ctx.close.shape, dtype=jnp.float32)

    fs = FinStrat(
        fts,
        algo,
        FinStratParams(decay_mode="linear",
        decay_window=3,
        decay=0.0,
        neutralization="none"),
    )
    o1, o2, o3 = fs.weights().weights
    # constant raw 1 → linear smoothed stays 1 when neutralization none and L1 scale
    assert np.allclose(np.asarray(o1), np.asarray(o2))
    assert np.allclose(np.asarray(o2), np.asarray(o3))


def test_signal_delay_shifts_panel_date():
    tickers = ["A", "B"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=10.0)
    fts.df["Close"] = [10.0, 20.0, 30.0, 10.0]  # A: 10 -> 20, B: 30 -> 10
    fts.align_universe(("Close", "Volume"), on_bad_ticker="drop")

    def algo(ctx) -> jnp.ndarray:
        return ctx.close

    sig = FinStrat(fts, algo, FinStratParams(signal_delay=1, neutralization="none")).weights()
    assert list(sig.rebalance) == [False, True]
    # Bar 2020-01-03 trades on 2020-01-02's closes.
    np.testing.assert_allclose(sig.weights[1], [0.25, 0.75], rtol=1e-6)


def test_elapsed_trading_time_decay_weights_missing_business_bar_gap() -> None:
    # 2020-01-03 has no bar: elapsed-time decay counts it, bar-step decay does not.
    fts = make_stub_fints(["A", "B"], ["2020-01-02", "2020-01-06"], base_price=10.0)
    fts.df["Close"] = [1.0, 0.0, 1.0, 1.0]  # A: 1 -> 0, B: constant 1

    def algo(ctx) -> jnp.ndarray:
        return ctx.close

    kw = dict(decay_mode="ema", decay=0.5, neutralization="none")
    bar = FinStrat(fts, algo, FinStratParams(temporal_mode="bar_step", **kw)).weights().weights[1]
    elapsed = FinStrat(fts, algo, FinStratParams(temporal_mode="elapsed_trading_time", **kw)).weights().weights[1]
    # Smoothed A is 0.5 after one step, 0.25 after two; B stays 1.
    assert bar[0] == pytest.approx(0.5 / 1.5, rel=1e-5)
    assert elapsed[0] == pytest.approx(0.25 / 1.25, rel=1e-5)
