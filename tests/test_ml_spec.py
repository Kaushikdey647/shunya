"""The model description edited by the Models page: every option must build, train and be refused when it cannot."""

from __future__ import annotations

from typing import Any, get_args

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from shunya.algorithm.alpha_context import AlphaContext
from shunya.algorithm.finstrat import FinStratParams
from shunya.ml.dataset import build_dataset
from shunya.ml.features import FEATURES
from shunya.ml.spec import LOSS_INFO, AttentionNet, Experiment, GruNet, LinearNet, LossName, MlpNet, ModelSpec

NETS = [LinearNet(), MlpNet(hidden=[8]), GruNet(hidden=8, lookback=3), AttentionNet(width=8, heads=2)]


@pytest.fixture(scope="module")
def market() -> AlphaContext:
    rng = np.random.default_rng(0)
    days, stocks = 900, 30
    close = 50 * np.cumprod(1 + rng.normal(0, 0.02, (days, stocks)), axis=0)
    quarterly = np.repeat(rng.uniform(1e6, 2e6, (days // 63 + 1, stocks)), 63, axis=0)[:days]
    fields = ("Net_Income", "Total_Assets", "Operating_Cash_Flow", "Revenue", "Shares_Outstanding")
    return AlphaContext(
        open=close * (1 + rng.normal(0, 0.003, close.shape)), high=close * 1.01, low=close * 0.99, close=close,
        volume=rng.uniform(1e5, 1e6, close.shape), trade_count=rng.uniform(1e3, 1e4, close.shape), raw_close=close,
        features={f: quarterly * (i + 1) for i, f in enumerate(fields)},
        dates=pd.bdate_range("2016-01-01", periods=days),
    )  # fmt: skip


def test_every_feature_is_causal_and_has_values(market: AlphaContext) -> None:
    data = build_dataset({k: f.compute for k, f in FEATURES.items()}, market, horizon=5, scaling="rank", neutral=True)
    empty = [k for k, share in data.coverage.items() if share < 0.5]
    assert empty == [] and np.isfinite(data.x).all()
    assert np.abs(data.x).max() <= 1.0


@pytest.mark.parametrize("network", NETS, ids=lambda n: n.kind)
@pytest.mark.parametrize("loss", ["ic", "sharpe"])
def test_every_network_trains_from_its_description(market: AlphaContext, network: Any, loss: LossName) -> None:
    pytest.importorskip("torch")
    spec = ModelSpec.model_validate(
        {
            "dataset": {"features": ["return_5", "beta"], "first_test": "2018-01-01", "valid_days": 60, "horizon": 5},
            "network": network.model_dump(), "loss": loss, "training": {"epochs": 2, "seeds": 1},
        }
    )  # fmt: skip
    assert ModelSpec.model_validate_json(spec.model_dump_json()) == spec
    FinStratParams(**spec.strategy_config())
    model = spec.build()
    assert np.isfinite(model(market)).any() and model.report is not None
    assert model.report["settings"]["neutral"] is (loss == "ic")


def test_loss_list_matches_the_implemented_losses() -> None:
    pytest.importorskip("torch")
    from shunya.ml.losses import LOSSES

    assert set(LOSS_INFO) == set(LOSSES) == set(get_args(LossName))
    assert all(LOSS_INFO[k].portfolio == LOSSES[k].portfolio for k in LOSSES)


def test_an_experiment_is_the_grid_of_networks_and_losses() -> None:
    e = Experiment(name=" first ", networks=NETS, losses=["ic", "mse", "sharpe"])
    assert e.name == "first" and len(e.models()) == 12
    assert {(m.network.label, m.loss) for m in e.models()} == {(n.label, x) for n in NETS for x in e.losses}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dataset": {"features": ["nope"]}}, "unknown features: nope"),
        ({"dataset": {"index": "SP100"}}, "exactly one"),
        ({"networks": [{"kind": "attention", "width": 10, "heads": 4}]}, "multiple of heads"),
        ({"networks": [{"kind": "linear"}, {"kind": "linear"}]}, "only once"),
        ({"networks": [{"kind": "mlp", "hidden": [i]} for i in range(1, 14)]}, "at most 24"),
        ({"losses": ["magic"]}, "Input should be"),
        ({"name": " "}, "give the experiment a name"),
    ],
)
def test_bad_settings_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Experiment.model_validate({"name": "x", **change})
