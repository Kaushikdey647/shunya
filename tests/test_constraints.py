"""Constraint integration tests on FinBT and shared target helpers."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from shunya.algorithm.backtest_config import ConstraintsConfig, CostModel
from shunya.algorithm.finbt import FinBT
from shunya.algorithm.finstrat import FinStrat, FinStratParams
from shunya.algorithm.targets import (
    apply_constraints_config,
    apply_group_gross_cap,
    apply_group_net_cap,
    cap_deltas_by_adv,
    constraints_from_mapping,
    constraints_to_mapping,
    enforce_turnover_budget,
    target_usd_universe,
)
from shunya.enums import BreachMode
from shunya.schemas.fints_models import FinBtConfig
from tests.conftest import make_stub_fints


def test_constraint_helpers_emit_warnings_style_flags():
    tickers = ["AAA", "BBB"]
    dates = ["2020-01-02", "2020-01-03"]
    fts = make_stub_fints(tickers, dates, base_price=100.0)
    d = pd.Timestamp("2020-01-03")
    for t in tickers:
        fts.df.loc[(t, d), "Sector"] = "Tech"
    fts.df.loc[("AAA", d), "Close"] = 200.0
    fts.df.loc[("BBB", d), "Close"] = 50.0

    fs = FinStrat(
        fts,
        lambda ctx: ctx.close,
        FinStratParams(neutralization="none"),
    )
    sig = fs.weights()
    names = list(sig.tickers)
    vec = sig.weights[sig.dates.get_loc(d)] * 20_000.0
    targets = target_usd_universe(names, vec, fts.ticker_list)
    group_map = {t: "Tech" for t in fts.ticker_list}
    targets, breached_net = apply_group_net_cap(
        targets,
        group_map,
        max_group_net_fraction=0.1,
        on_breach="rescale",
    )
    current = {t: 0.0 for t in fts.ticker_list}
    targets, obs_turnover, turn_limit = enforce_turnover_budget(
        targets,
        current,
        max_turnover_fraction=0.1,
        on_breach="rescale",
    )
    deltas = {t: float(targets.get(t, 0.0)) - float(current.get(t, 0.0)) for t in fts.ticker_list}
    adv_usd = {"AAA": 200.0 * 1e6, "BBB": 50.0 * 1e6}
    deltas, breached_adv = cap_deltas_by_adv(
        deltas,
        adv_usd,
        max_adv_fraction=0.01,
        on_breach="rescale",
    )
    assert breached_net or obs_turnover > turn_limit + 1e-9 or breached_adv


def test_finbt_accepts_full_constraint_parameters():
    tickers = ["AAA", "BBB"]
    dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    fts = make_stub_fints(tickers, dates, base_price=100.0)
    for t in tickers:
        for d in dates:
            fts.df.loc[(t, d), "Sector"] = "Tech" if t == "AAA" else "Energy"
    fs = FinStrat(
        fts,
        lambda ctx: ctx.close,
        FinStratParams(neutralization="sector"),
    )
    bt = FinBT(
        fs,
        constraints=ConstraintsConfig(
            group_gross_cap_fraction=0.5,
            group_net_cap_fraction=0.3,
            turnover_budget_fraction=0.8,
            adv_participation_fraction=0.5,
            constraints_mode="rescale",
        ),
    ).run()
    out = bt.to_dict()
    assert out["metrics"]["end_value"] > 0.0


# --- Vectorized simulator kernels mirror the dict helpers --------------------------------------


def _vec_case(seed: int):
    rng = np.random.default_rng(seed)
    n = 9
    t = rng.standard_normal(n) * 1000.0
    prev = rng.standard_normal(n) * 1000.0
    codes = rng.integers(0, 3, n)
    active = rng.random(n) > 0.2
    t = np.where(active, t, 0.0)
    names = [f"S{i}" for i in range(n)]
    return jnp, t, prev, codes, active, names


@pytest.mark.parametrize("seed", range(5))
def test_vector_group_caps_match_dict_helpers(seed: int) -> None:
    from shunya.algorithm import simulator

    jnp, t, _prev, codes, active, names = _vec_case(seed)
    act_names = [s for s, a in zip(names, active, strict=False) if a]
    tmap = {s: float(v) for s, v, a in zip(names, t, active, strict=False) if a}
    gmap = {s: f"G{c}" for s, c in zip(names, codes, strict=False)}
    want, _ = apply_group_gross_cap(tmap, gmap, max_group_gross_fraction=0.4)
    got, _ = simulator.group_gross_cap(jnp.asarray(t, jnp.float32), jnp.asarray(codes), jnp.float32(0.4), 3)
    np.testing.assert_allclose([float(got[names.index(s)]) for s in act_names], [want[s] for s in act_names], rtol=1e-5)
    want, _ = apply_group_net_cap(tmap, gmap, max_group_net_fraction=0.2)
    got, _ = simulator.group_net_cap(jnp.asarray(t, jnp.float32), jnp.asarray(codes), jnp.float32(0.2), 3)
    np.testing.assert_allclose([float(got[names.index(s)]) for s in act_names], [want[s] for s in act_names], rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("seed", range(5))
def test_vector_turnover_and_adv_match_dict_helpers(seed: int) -> None:
    from shunya.algorithm import simulator

    jnp, t, prev, _codes, active, names = _vec_case(seed)
    act_names = [s for s, a in zip(names, active, strict=False) if a]
    tmap = {s: float(v) for s, v, a in zip(names, t, active, strict=False) if a}
    cur = dict(zip(names, prev.tolist(), strict=False))
    want, _, _ = enforce_turnover_budget(tmap, cur, max_turnover_fraction=0.5)
    got, _ = simulator.turnover_budget(jnp.asarray(t, jnp.float32), jnp.asarray(prev, jnp.float32), jnp.asarray(active), jnp.float32(0.5))
    np.testing.assert_allclose([float(got[names.index(s)]) for s in act_names], [want[s] for s in act_names], rtol=1e-5, atol=1e-3)
    adv = np.abs(np.random.default_rng(seed + 9).standard_normal(len(names))) * 2000.0
    deltas = {s: tmap[s] - cur[s] for s in act_names}
    capped, _ = cap_deltas_by_adv(deltas, dict(zip(names, adv.tolist(), strict=False)), max_adv_fraction=0.3)
    got, _ = simulator.adv_cap(jnp.asarray(t, jnp.float32), jnp.asarray(prev, jnp.float32), jnp.asarray(active), jnp.asarray(adv, jnp.float32), jnp.float32(0.3))
    np.testing.assert_allclose([float(got[names.index(s)]) for s in act_names], [cur[s] + capped[s] for s in act_names], rtol=1e-5, atol=1e-3)


def test_constraints_config_validates_and_parses_modes():
    with pytest.raises(ValueError, match="turnover_budget_fraction"):
        ConstraintsConfig(turnover_budget_fraction=2.5)
    with pytest.raises(ValueError, match="slippage_frac"):
        CostModel(slippage_frac=-0.01)
    cfg = FinBtConfig.model_validate(
        {
            "costs": {"commission": 0.001, "slippage_frac": 0.0002},
            "constraints": {"group_net_cap_fraction": 0.3, "constraints_mode": "raise"},
        }
    )
    assert cfg.costs == CostModel(0.001, 0.0002)
    c = cfg.constraints
    assert c.breach_modes == (BreachMode.RESCALE, BreachMode.RAISE, BreachMode.RAISE, BreachMode.RAISE)
    assert c.group_caps_on


def test_constraints_mapping_roundtrip_and_apply():
    raw = {"turnover_budget_fraction": 0.1, "constraints_mode": "rescale"}
    c = constraints_from_mapping(raw)
    assert constraints_from_mapping(constraints_to_mapping(c)).turnover_budget_fraction == 0.1
    out, msgs = apply_constraints_config(
        {"AAA": 1000.0, "BBB": 0.0},
        constraints=c,
        groups={},
        current_usd={"AAA": 0.0, "BBB": 0.0},
        adv_usd={},
    )
    # limit = gross_target * 0.1 → rescaled notional ≈ 100
    assert sum(abs(v) for v in out.values()) == pytest.approx(100.0)
    assert msgs
