"""Tests for :class:`FinStrat`."""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from shunya.algorithm.finstrat import FinStrat, FinStratParams
from shunya.enums import Neutralization

from tests.conftest import make_stub_fints


def _row(fs, date, **kw):
    sig = fs.weights(**kw)
    return sig, sig.weights[sig.dates.get_loc(pd.Timestamp(date))]


def test_weights_market_neutral_sums_to_zero_and_hits_gross():
    tickers = ["AAA", "BBB", "CCC"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=50.0)
    for i, (t, d) in enumerate(fts.df.index):
        fts.df.loc[(t, d), "Close"] = 50.0 + float(i)

    fs = FinStrat(fts, lambda ctx: ctx.close, FinStratParams(neutralization="market", decay=0.0, truncation=0.0))
    _, w = _row(fs, "2020-01-03")
    assert float(np.sum(w)) == pytest.approx(0.0, abs=1e-6)
    assert float(np.sum(np.abs(w))) == pytest.approx(1.0, rel=1e-5)


def test_group_codes_read_sector_and_industry_columns():
    tickers = ["AAA", "BBB", "CCC"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=50.0)
    d = pd.Timestamp("2020-01-03")
    mapping = {"AAA": ("Tech", "Semis"), "BBB": ("Tech", "Software"), "CCC": ("Energy", "OilGas")}
    for t in tickers:
        fts.df.loc[(t, d), "Sector"] = mapping[t][0]
        fts.df.loc[(t, d), "Industry"] = mapping[t][1]

    fs = FinStrat(fts, lambda ctx: ctx.close, FinStratParams(neutralization="market"))
    codes, known, labels = fs.group_codes("Sector")
    assert codes.shape == (2, 3)
    assert [labels[c] for c in codes[1]] == ["Tech", "Tech", "Energy"]
    assert known[1].all() and not known[0].any()
    _, _, ind = fs.group_codes("Industry")
    assert {"Semis", "Software", "OilGas"} <= set(ind)


def test_weights_sector_neutralization_reads_labels():
    tickers = ["AAA", "BBB", "CCC"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=50.0)
    for d in dates:
        for i, t in enumerate(tickers):
            fts.df.loc[(t, pd.Timestamp(d)), "Close"] = 50.0 + float(i)
            fts.df.loc[(t, pd.Timestamp(d)), "Sector"] = "Tech" if t != "CCC" else "Energy"

    fs = FinStrat(fts, lambda ctx: ctx.close, FinStratParams(neutralization="sector", decay=0.0, truncation=0.0))
    _, w = _row(fs, "2020-01-03")
    assert float(np.sum(np.abs(w))) == pytest.approx(1.0, rel=1e-5)
    assert float(w[0] + w[1]) == pytest.approx(0.0, abs=1e-6)
    assert float(w[2]) == pytest.approx(0.0, abs=1e-6)  # alone in its sector


def test_weights_industry_demean_within_industry():
    tickers = ["AAA", "BBB", "CCC"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=50.0)
    for d in dates:
        fts.df.loc[("AAA", pd.Timestamp(d)), "Industry"] = "Semis"
        fts.df.loc[("BBB", pd.Timestamp(d)), "Industry"] = "Semis"
        fts.df.loc[("CCC", pd.Timestamp(d)), "Industry"] = "OilGas"

    def algo(ctx) -> jnp.ndarray:
        return jnp.broadcast_to(jnp.array([1.0, 3.0, 10.0], dtype=jnp.float32), ctx.close.shape)

    fs = FinStrat(fts, algo, FinStratParams(neutralization="industry", decay=0.0, truncation=0.0))
    _, w = _row(fs, "2020-01-03")
    assert w.shape == (3,)
    assert float(w[0] + w[1]) == pytest.approx(0.0, abs=1e-6)


def test_weights_group_requires_group_column():
    fts = make_stub_fints(["AAA", "BBB"], ["2020-01-02", "2020-01-03"], base_price=50.0)
    fs = FinStrat(fts, lambda ctx: ctx.close, FinStratParams(neutralization="group"))
    with pytest.raises(ValueError, match="group_column"):
        fs.weights()


def test_weights_missing_group_label_raises():
    fts = make_stub_fints(["AAA", "BBB"], ["2020-01-02", "2020-01-03"], base_price=50.0)
    fts.df["Sector"] = "Tech"
    fts.df.loc[("BBB", pd.Timestamp("2020-01-03")), "Sector"] = None
    with pytest.raises(ValueError, match="Missing group label"):
        FinStrat(fts, lambda ctx: ctx.close, FinStratParams(neutralization="sector")).weights()


def test_weights_universe_subset_restricts_alpha_columns():
    fts = make_stub_fints(["AAA", "BBB", "CCC"], ["2020-01-02", "2020-01-03"], base_price=50.0)
    seen = []

    def algo(ctx):
        seen.append(ctx.n_tickers)
        return ctx.close

    sig = FinStrat(fts, algo, FinStratParams(neutralization="none")).weights(tickers=["CCC", "AAA"])
    assert sig.tickers == ("AAA", "CCC") and seen == [2]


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


def _reference_weights(fts, algo, *, neutralization="market", decay=0.0, decay_mode="ema",
                       decay_window=1, truncation=0.0, signal_delay=0, max_single_weight=None,
                       temporal_mode="bar_step"):
    """Per-bar numpy re-implementation of the BRAIN pipeline (the pre-panel FinStrat.pass_)."""
    fs = FinStrat(fts, algo, FinStratParams(neutralization="none"))
    ctx = fs.panel_context()
    raw = np.asarray(algo(ctx).data, dtype=float)
    ohlcv = np.stack([np.asarray(getattr(ctx, f).data) for f in ("open", "high", "low", "close", "volume")])
    finite = np.isfinite(ohlcv).all(axis=0)
    cal = fts.get_or_build_context_ohlcv_tensor_bundle().calendar
    tickers = list(fts.ticker_list)
    col = {"sector": "Sector", "industry": "Industry"}.get(neutralization)
    ema, hist, last = {}, {}, None
    out = np.zeros_like(raw)
    for t in range(len(cal)):
        src = t - signal_delay
        if src < 0 or not finite[src].any():
            continue
        names = [j for j in range(len(tickers)) if finite[src, j]]
        x = np.nan_to_num(raw[src, names])
        g = 1
        if temporal_mode == "elapsed_trading_time":
            if last is not None:
                g = max(1, abs(fts.trading_distance(last, cal[t], mode="canonical")[0]))
            last = cal[t]
        if decay_mode == "ema" and decay > 0:
            d = decay ** g
            x = np.array([(1 - d) * v + d * ema[j] if j in ema else v for j, v in zip(names, x, strict=False)])
            ema.update(zip(names, x, strict=False))
        elif decay_mode == "linear" and decay_window > 1:
            sm = []
            for j, v in zip(names, x, strict=False):
                h = hist.setdefault(j, [])
                h.extend([v] * g)
                del h[:-decay_window]
                w = np.arange(decay_window - len(h) + 1, decay_window + 1)
                sm.append(float(np.dot(w, h) / w.sum()))
            x = np.array(sm)
        if truncation > 0:
            x = np.clip(x, np.quantile(x, truncation), np.quantile(x, 1 - truncation))
        if neutralization == "market":
            x = x - x.mean()
        elif col:
            labels = np.array([fts.df.loc[(tickers[j], cal[src]), col] for j in names])
            for lab in set(labels):
                x[labels == lab] -= x[labels == lab].mean()
        x = x / np.abs(x).sum() if np.abs(x).sum() > 0 else x * 0
        if max_single_weight is not None:
            x = np.clip(x, -max_single_weight, max_single_weight)
            x = x / np.abs(x).sum() if np.abs(x).sum() > 0 else x
        out[t, names] = x
    return out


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
def test_weights_panel_matches_per_bar_reference(kw) -> None:
    fts = _random_panel()
    algo = lambda ctx: ctx.cs.zscore(ctx.close - ctx.ts.delay(ctx.close, 1))  # noqa: E731
    panel = FinStrat(fts, algo, FinStratParams(nan_policy="zero_fill", **kw)).weights()
    np.testing.assert_allclose(panel.weights, _reference_weights(fts, algo, **kw), rtol=1e-4, atol=1e-5)


def test_finstrat_params_are_frozen_hashable_and_parsed() -> None:
    p = FinStratParams(neutralization="sector", decay=0.5, truncation=0.1)
    assert p.neutralization is Neutralization.SECTOR
    assert hash(p) == hash(FinStratParams(neutralization=Neutralization.SECTOR, decay=0.5, truncation=0.1))
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.decay = 0.2  # type: ignore[misc]
    with pytest.raises(ValueError, match="truncation"):
        FinStratParams(truncation=0.5)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_name_without_a_score_gets_no_position_and_does_not_move_the_others(sign: float) -> None:
    dates = pd.bdate_range("2024-01-01", periods=4)
    params = FinStratParams(nan_policy="zero_fill", max_single_weight=0.9)

    def scores(ctx) -> jnp.ndarray:
        row = jnp.asarray([1.0, jnp.nan, 2.0, 3.0]) * sign
        return ctx.cs.rank(jnp.broadcast_to(row, ctx.close.shape)) * sign

    w = FinStrat(make_stub_fints(["A", "B", "C", "D"], dates), scores, params).weights().weights
    np.testing.assert_allclose(w[:, 1], 0.0)
    np.testing.assert_allclose(w[-1], [-0.5, 0.0, 0.0, 0.5], atol=1e-6)
