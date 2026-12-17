"""Tests for JAX cross-section helpers."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from shunya.algorithm import cross_section


def test_zscore_finite_vector():
    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    z = cross_section.zscore(x)
    assert z.shape == x.shape
    assert float(jnp.nanmean(z)) == pytest.approx(0.0, abs=1e-5)
    assert float(jnp.nanstd(z)) == pytest.approx(1.0, abs=1e-4)


def test_rank_monotone_and_endpoints():
    x = jnp.array([10.0, 20.0, 30.0], dtype=jnp.float32)
    r = cross_section.rank(x)
    assert float(r[0]) == pytest.approx(0.0)
    assert float(r[2]) == pytest.approx(1.0)
    assert float(r[1]) == pytest.approx(0.5)


def test_neutralize_market_sums_to_zero():
    s = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    n = cross_section.neutralize_market(s)
    assert float(jnp.sum(n)) == pytest.approx(0.0, abs=1e-5)


def test_neutralize_groups_demean_within_group():
    s = jnp.array([1.0, 2.0, 10.0, 20.0], dtype=jnp.float32)
    g = np.array(["a", "a", "b", "b"])
    out = cross_section.neutralize_groups(s, g)
    assert float(out[0] + out[1]) == pytest.approx(0.0, abs=1e-5)
    assert float(out[2] + out[3]) == pytest.approx(0.0, abs=1e-5)


def test_winsorize_tail_zero_identity():
    x = jnp.array([1.0, 2.0, 100.0], dtype=jnp.float32)
    y = cross_section.winsorize(x, 0.0)
    assert jnp.array_equal(x, y)


def test_winsorize_invalid_tail_raises():
    with pytest.raises(ValueError):
        cross_section.winsorize(jnp.array([1.0, 2.0]), 0.6)


def test_scale_targets_requested_gross():
    x = jnp.array([1.0, -2.0, 3.0], dtype=jnp.float32)
    y = cross_section.scale(x, target=2.0)
    assert float(jnp.sum(jnp.abs(y))) == pytest.approx(2.0, abs=1e-6)


def test_scale_non_finite_inputs_zeroed():
    x = jnp.array([jnp.nan, jnp.inf, -jnp.inf], dtype=jnp.float32)
    y = cross_section.scale(x)
    assert jnp.array_equal(y, jnp.zeros_like(x))


def test_sign_maps_to_minus_one_zero_plus_one():
    x = jnp.array([-2.0, 0.0, 3.0, jnp.nan], dtype=jnp.float32)
    y = cross_section.sign(x)
    assert np.allclose(np.asarray(y), np.array([-1.0, 0.0, 1.0, 0.0], dtype=float))


# --- NaN contract: gaps / warm-up never become a signal ---------------------------------------


def test_rank_ignores_non_finite_and_maps_them_to_midpoint():
    x = jnp.array([30.0, jnp.nan, 10.0, jnp.inf, 20.0], dtype=jnp.float32)
    r = np.asarray(cross_section.rank(x))
    assert np.allclose(r, [1.0, 0.5, 0.0, 0.5, 0.5])


def test_rank_all_nan_warmup_is_flat():
    r = np.asarray(cross_section.rank(jnp.full((4,), jnp.nan, dtype=jnp.float32)))
    assert np.allclose(r, 0.5)
    # Flat ranks carry no exposure once market-neutralized.
    assert np.allclose(np.asarray(cross_section.neutralize_market(jnp.asarray(r))), 0.0)


def test_rank_single_finite_value_is_midpoint():
    r = np.asarray(cross_section.rank(jnp.array([jnp.nan, 3.0], dtype=jnp.float32)))
    assert np.allclose(r, 0.5)


def test_zscore_and_neutralize_zero_out_non_finite():
    x = jnp.array([1.0, jnp.nan, 3.0], dtype=jnp.float32)
    z = np.asarray(cross_section.zscore(x))
    assert z[1] == 0.0 and z[0] == pytest.approx(-1.0, abs=1e-4) and z[2] == pytest.approx(1.0, abs=1e-4)
    n = np.asarray(cross_section.neutralize_market(x))
    assert np.allclose(n, [-1.0, 0.0, 1.0])


# --- Panels: each row is its own cross-section (no pooling across time) ---------------------


def _panel_rows() -> np.ndarray:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((6, 9)).astype(np.float32) * np.arange(1, 7, dtype=np.float32)[:, None]
    x[rng.random(x.shape) < 0.15] = np.nan
    x[4] = np.nan  # an all-NaN warm-up row
    return x


@pytest.mark.parametrize(
    "op",
    [
        cross_section.rank,
        cross_section.zscore,
        cross_section.scale,
        cross_section.sign,
        cross_section.neutralize_market,
        lambda x: cross_section.winsorize(x, 0.2),
    ],
)
def test_panel_rows_match_one_dimensional_calls(op) -> None:
    x = _panel_rows()
    panel = np.asarray(op(jnp.asarray(x)))
    for t in range(x.shape[0]):
        np.testing.assert_allclose(panel[t], np.asarray(op(jnp.asarray(x[t]))), rtol=1e-5, atol=1e-6)


def test_neutralize_groups_panel_rows_match_one_dimensional_calls() -> None:
    x = _panel_rows()
    rng = np.random.default_rng(3)
    g = rng.choice(np.array(["a", "b", "c"]), size=x.shape)
    panel = np.asarray(cross_section.neutralize_groups(jnp.asarray(x), g))
    for t in range(x.shape[0]):
        row = np.asarray(cross_section.neutralize_groups(jnp.asarray(x[t]), g[t]))
        np.testing.assert_allclose(panel[t], row, rtol=1e-5, atol=1e-6)
    static = np.asarray(cross_section.neutralize_groups(jnp.asarray(x), g[0]))
    np.testing.assert_allclose(static[2], np.asarray(cross_section.neutralize_groups(jnp.asarray(x[2]), g[0])), atol=1e-6)
