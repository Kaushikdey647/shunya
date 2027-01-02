"""Models: losses, leak checks, walk-forward steps, and learning a planted signal."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from shunya.algorithm.alpha_context import AlphaContext  # noqa: E402
from shunya.ml import networks  # noqa: E402
from shunya.ml import losses as L  # noqa: E402
from shunya.ml.losses import LOSSES, Loss  # noqa: E402
from shunya.ml.model import Model  # noqa: E402
from shunya.ml.dataset import build_dataset, forward_return, neutralize, risk_factors, walk_forward  # noqa: E402

FEATURES = {"signal": lambda ctx: ctx.feature("signal"), "noise": lambda ctx: ctx.feature("noise")}


def panel(days: int = 900, stocks: int = 40, *, edge: float = 0.0, seed: int = 0) -> AlphaContext:
    """Random prices; ``signal`` of day t shifts the return from the next open to the one after by ``edge``."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(days, stocks)).astype(np.float32)
    move = rng.normal(0, 0.01, size=(days, stocks))
    move[2:] += edge * signal[:-2]
    open_ = 100 * np.cumprod(1 + move, axis=0)
    price: dict[str, Any] = dict.fromkeys(("open", "high", "low", "close"), open_)
    return AlphaContext(
        **price,
        volume=np.ones_like(open_),
        features={"signal": signal, "noise": rng.normal(size=(days, stocks))},
        dates=pd.bdate_range("2016-01-01", periods=days),
    )


def quick(**kw: Any) -> Model:
    return Model(**{"features": FEATURES, "first_test": "2018-01-01", "valid_days": 60, "epochs": 15, "seeds": 1,
                    "horizon": 1, "learning_rate": 0.02, **kw})  # fmt: skip


@pytest.mark.parametrize("name", list(LOSSES))
def test_every_loss_learns_a_planted_signal_out_of_sample(name: str) -> None:
    model = quick(loss=name, cost=0.0)
    out = model(panel(edge=0.003))
    r = model.report
    assert r is not None and r["ic"] > 0.15 and r["ic_t"] > 5 and r["accuracy"] > 0.53
    by_name = {f["name"]: f["ic_drop"] for f in r["dataset"]["features"]}
    assert by_name["signal"] > 0.1 > abs(by_name["noise"])
    if LOSSES[name].portfolio:
        gross = np.nansum(np.abs(out[-1]))
        assert gross == pytest.approx(1.0, abs=1e-3) and np.nansum(out[-1]) == pytest.approx(0.0, abs=1e-3)


def test_nothing_is_found_in_noise() -> None:
    model = quick(loss="ic", network=networks.mlp((16,)))
    model(panel(edge=0.0))
    assert model.report is not None and abs(model.report["ic_t"]) < 3


@pytest.mark.parametrize(
    ("network", "lookback"), [(networks.mlp((8,)), 1), (networks.gru(8), 5), (networks.attention(8, 2), 1)]
)
def test_networks_learn(network: Any, lookback: int) -> None:
    model = quick(network=network, lookback=lookback)
    model(panel(edge=0.004))
    assert model.report is not None and model.report["ic"] > 0.1
    assert model.report["architecture"]["parameters"] > 0


def test_same_seed_same_result_and_no_prediction_before_the_first_test_year() -> None:
    ctx = panel(edge=0.002)
    a, b = quick(loss="pairwise")(ctx), quick(loss="pairwise")(ctx)
    np.testing.assert_array_equal(a, b)
    before = np.asarray(ctx.dates < "2018-01-01")
    assert np.isnan(a[before]).all() and np.isfinite(a[~before]).all()


def test_later_prices_do_not_change_earlier_predictions() -> None:
    """The strongest leak check: cut off the last year and every earlier prediction stays the same."""
    ctx = panel(edge=0.002)
    full = quick()(ctx)
    rows = int(ctx.dates.searchsorted(pd.Timestamp("2019-01-01")))
    cut = quick()(ctx.until(rows))
    np.testing.assert_allclose(full[:rows], cut, atol=1e-5)


def test_features_that_look_ahead_are_refused() -> None:
    def leak(ctx: AlphaContext) -> np.ndarray:
        return np.roll(np.asarray(ctx.close.data), -1, axis=0)

    with pytest.raises(ValueError, match="'tomorrow' uses future data"):
        quick(features={"tomorrow": leak})(panel())


def test_return_runs_from_the_next_open_and_a_delisted_stock_is_sold_at_its_last_close() -> None:
    open_ = np.array([[1.0], [2.0], [3.0], [np.nan], [np.nan]], dtype=np.float32)
    close = np.array([[1.0], [2.0], [1.0], [np.nan], [np.nan]], dtype=np.float32)
    got = forward_return(open_, close, 2)[:, 0]
    assert got[0] == pytest.approx(1.0 / 2.0 - 1)  # bought at 2, gone before the exit, last close 1
    assert np.isnan(got[2:]).all()  # cannot be bought, or not over yet
    assert forward_return(open_, close, 1)[0, 0] == pytest.approx(0.5)


def test_labels_never_reach_into_the_next_range() -> None:
    dates = pd.bdate_range("2016-01-01", periods=1500)
    horizon = 21
    for f in walk_forward(dates, "2019-01-01", gap=horizon + 1, valid_days=100):
        assert f.train[1] - 1 + horizon + 1 < f.valid[0] and f.valid[1] - 1 + horizon + 1 < f.test[0]
    with pytest.raises(ValueError, match="move first_test later"):
        walk_forward(dates, "2016-06-01", gap=22, valid_days=100)


def test_stocks_outside_the_universe_are_neither_trained_on_nor_scored() -> None:
    ctx = panel()
    members = np.ones(ctx.close.shape, dtype=bool)
    members[:, 0] = False
    inside = AlphaContext(
        **{k: getattr(ctx, k).data for k in ("open", "high", "low", "close", "volume")},
        features={k: v.data for k, v in ctx.features.items()}, dates=ctx.dates, members=members,
    )  # fmt: skip
    data = build_dataset(FEATURES, inside, horizon=1, scaling="rank")
    assert not data.known[:, 0].any() and (data.x[:, 0] == 0).all()
    assert np.isnan(quick()(inside)[:, 0]).all()


def test_costs_and_allocation() -> None:
    mask = torch.tensor([[True, True, False]] * 2)
    w = L.allocate(torch.tensor([[1.0, 3.0, 99.0]] * 2), mask, long_only=False)
    assert w[0].tolist() == pytest.approx([-0.5, 0.5, 0.0])
    buy = L.allocate(torch.tensor([[1.0, 3.0, 99.0]] * 2), mask, long_only=True)
    assert buy[0].sum().item() == pytest.approx(1.0) and buy[0, 2] == 0
    net = L.net_returns(w, torch.tensor([[0.0, 0.1, 0.0]] * 2), cost=0.01)
    assert net.tolist() == pytest.approx([0.05 - 0.01, 0.05])  # only the first day trades


def test_unknown_loss() -> None:
    with pytest.raises(ValueError, match="unknown loss"):
        quick(loss="nope")


def test_custom_loss() -> None:
    model = quick(loss=Loss("mine", lambda p, y, m: ((p - y * 100) ** 2)[m].mean()))
    model(panel(edge=0.004))
    assert model.report is not None and model.report["settings"]["loss"] == "mine" and model.report["ic"] > 0.1


def test_neutral_model_ignores_a_bet_on_volatility_but_keeps_real_skill() -> None:
    """Calm stocks do better here. Only the plain model may profit from that; both must find ``signal``."""
    rng = np.random.default_rng(3)
    days, stocks = 900, 60
    volatility = np.linspace(0.005, 0.03, stocks)
    signal = rng.normal(size=(days, stocks)).astype(np.float32)

    def context(edge: float) -> AlphaContext:
        move = rng.normal(size=(days, stocks)) * volatility + 0.15 * (volatility.mean() - volatility)
        move[2:] += edge * volatility * signal[:-2]
        price: dict[str, Any] = dict.fromkeys(("open", "high", "low", "close"), 100 * np.cumprod(1 + move, axis=0))
        calm = np.broadcast_to(-volatility, (days, stocks))
        return AlphaContext(**price, volume=np.ones((days, stocks)), features={"signal": signal, "noise": calm},
                            dates=pd.bdate_range("2016-01-01", periods=days))  # fmt: skip

    only_calm = context(0.0)
    plain, neutral = quick(), quick(neutral=True)
    plain(only_calm), neutral(only_calm)
    assert plain.report is not None and neutral.report is not None
    assert plain.report["ic"] > 0.05 and abs(neutral.report["ic_t"]) < 3
    skilled = quick(neutral=True)
    skilled(context(0.3))
    assert skilled.report is not None and skilled.report["ic"] > 0.15


def test_neutral_scores_are_unrelated_to_beta_and_volatility() -> None:
    ctx = panel(400, 50)
    close = np.asarray(ctx.close.data)
    risk = risk_factors(close, np.isfinite(close))
    left = neutralize(-risk[..., 2] + 0.1 * np.random.default_rng(0).normal(size=close.shape), risk)
    assert np.isnan(left[:100]).all()  # too little history to know the risk
    np.testing.assert_allclose(np.einsum("ts,tsk->tk", left[200:], risk[200:]), 0.0, atol=1e-3)
    with pytest.raises(ValueError, match="score losses only"):
        quick(loss="sharpe", neutral=True)


def test_neutral_predictions_do_not_change_with_later_prices() -> None:
    ctx = panel(edge=0.002)
    rows = int(ctx.dates.searchsorted(pd.Timestamp("2019-01-01")))
    np.testing.assert_allclose(quick(neutral=True)(ctx)[:rows], quick(neutral=True)(ctx.until(rows)), atol=1e-5)
