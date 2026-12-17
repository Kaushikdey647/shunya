"""Tests for :class:`FinStrat`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from shunya.algorithm.finstrat import FinStrat

from tests.conftest import make_stub_fints


def test_pass_market_neutral_sums_to_zero_and_hits_gross():
    tickers = ["AAA", "BBB", "CCC"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=50.0)
    for i, (t, d) in enumerate(fts.df.index):
        fts.df.loc[(t, d), "Close"] = 50.0 + float(i)

    def algo(ctx) -> jnp.ndarray:
        return ctx.close

    fs = FinStrat(
        fts,
        algo,
        neutralization="market",
        decay=0.0,
        truncation=0.0,
    )
    names = fs.tickers_at("2020-01-03")
    notionals = fs.pass_(None, 30_000.0, tickers=names, execution_date="2020-01-03")
    assert float(np.sum(np.asarray(notionals))) == pytest.approx(0.0, abs=5e-3)
    assert float(np.sum(np.abs(np.asarray(notionals)))) == pytest.approx(30_000.0, rel=1e-4)


def test_group_labels_at_reads_sector_and_industry_columns():
    tickers = ["AAA", "BBB", "CCC"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=50.0)
    d = "2020-01-03"
    mapping = {
        "AAA": ("Tech", "Semis"),
        "BBB": ("Tech", "Software"),
        "CCC": ("Energy", "OilGas"),
    }
    for t in tickers:
        fts.df.loc[(t, d), "Sector"] = mapping[t][0]
        fts.df.loc[(t, d), "Industry"] = mapping[t][1]

    fs = FinStrat(
        fts,
        lambda ctx: ctx.close,
        neutralization="market",
    )
    names = fs.tickers_at("2020-01-03")
    sec = fs.group_labels_at("2020-01-03", names, "Sector")
    ind = fs.group_labels_at("2020-01-03", names, "Industry")
    assert sec.shape[0] == len(names)
    assert ind.shape[0] == len(names)


def test_pass_sector_resolves_labels_without_group_ids():
    tickers = ["AAA", "BBB", "CCC"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=50.0)
    d = "2020-01-03"
    for i, t in enumerate(tickers):
        fts.df.loc[(t, d), "Close"] = 50.0 + float(i)
        fts.df.loc[(t, d), "Sector"] = "Tech" if t != "CCC" else "Energy"

    def algo(ctx) -> jnp.ndarray:
        return ctx.close

    fs = FinStrat(fts, algo, neutralization="sector", decay=0.0, truncation=0.0)
    names = fs.tickers_at(d)
    notionals = fs.pass_(None, 30_000.0, tickers=names, execution_date=d)
    assert float(np.sum(np.abs(np.asarray(notionals)))) == pytest.approx(30_000.0, rel=1e-4)


def test_pass_industry_demean_within_industry():
    tickers = ["AAA", "BBB", "CCC"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=50.0)
    d = "2020-01-03"
    fts.df.loc[("AAA", d), "Industry"] = "Semis"
    fts.df.loc[("BBB", d), "Industry"] = "Semis"
    fts.df.loc[("CCC", d), "Industry"] = "OilGas"

    def algo(ctx) -> jnp.ndarray:
        return jnp.broadcast_to(jnp.array([1.0, 3.0, 10.0], dtype=jnp.float32), ctx.close.shape)

    fs = FinStrat(fts, algo, neutralization="industry", decay=0.0, truncation=0.0)
    names = ["AAA", "BBB", "CCC"]
    raw = fs.scores_at(d, tickers=names)
    s = fs.process_raw_scores(raw, 1.0, tickers=names, execution_date=d)
    arr = np.asarray(s)
    assert arr.shape == (3,)
    assert float(arr[0] + arr[1]) == pytest.approx(0.0, abs=1e-4)


def test_process_raw_scores_group_requires_group_ids():
    tickers = ["AAA", "BBB"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=50.0)
    fs = FinStrat(
        fts,
        lambda ctx: ctx.close,
        neutralization="group",
    )
    names = fs.tickers_at("2020-01-03")
    raw = fs.scores_at("2020-01-03", tickers=names)
    with pytest.raises(ValueError, match="group_ids"):
        fs.process_raw_scores(raw, 1.0, tickers=names, execution_date="2020-01-03")


# --- Whole-panel pipeline parity with the per-bar path ---------------------------------------


def _random_panel():
    tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    dates = pd.bdate_range("2020-01-01", periods=12)
    fts = make_stub_fints(tickers, list(dates), base_price=100.0)
    rng = np.random.default_rng(11)
    fts.df["Close"] = 100.0 + rng.standard_normal(len(fts.df)).cumsum()
    fts.df["Sector"] = [("Tech" if t in ("AAA", "BBB") else "Energy") for t, _ in fts.df.index]
    fts.df["Industry"] = [("X" if t in ("AAA", "CCC", "EEE") else "Y") for t, _ in fts.df.index]
    fts.df.loc[("DDD", dates[5]), ["Open", "High", "Low", "Close", "Volume"]] = np.nan  # gap bar
    return fts


@pytest.mark.parametrize(
    "kw",
    [
        dict(neutralization="market"),
        dict(neutralization="none", decay=0.6),
        dict(neutralization="sector", decay_mode="linear", decay_window=3, truncation=0.2),
        dict(neutralization="industry", signal_delay=2, decay=0.3, max_single_weight=0.3),
        dict(neutralization="market", decay=0.5, temporal_mode="elapsed_trading_time"),
    ],
)
def test_weights_panel_matches_per_bar_pass(kw) -> None:
    fts = _random_panel()
    algo = lambda ctx: ctx.cs.zscore(ctx.close - ctx.ts.delay(ctx.close, 1))
    panel = FinStrat(fts, algo, nan_policy="zero_fill", **kw).weights()
    fs = FinStrat(fts, algo, nan_policy="zero_fill", **kw)
    fs.reset_pipeline_state()
    for t, dt in enumerate(panel.dates):
        try:
            names = fs.tickers_at(dt)
        except ValueError:
            names = []
        assert bool(panel.rebalance[t]) == bool(names)
        if not names:
            continue
        cols = [panel.tickers.index(n) for n in names]
        want = np.asarray(fs.pass_(None, 1.0, tickers=names, execution_date=dt), dtype=float)
        np.testing.assert_allclose(panel.weights[t, cols], want, rtol=1e-4, atol=1e-5)
        assert np.count_nonzero(np.delete(panel.weights[t], cols)) == 0
