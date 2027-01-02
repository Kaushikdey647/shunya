"""Whole-share fitting: limits, substitution, trading cost and closeness to the true optimum."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from shunya.algorithm.lot_sizing import fit_whole_shares, shrunk_covariance


def _returns(seed: int = 0, days: int = 250, names: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.01, (days, 1)) + rng.normal(0, 0.012, (days, names))


def _error(n: np.ndarray, target: np.ndarray, prices: np.ndarray, cov: np.ndarray) -> float:
    d = (n - target) * prices / np.abs(target * prices).sum()
    return float(np.sqrt(252 * d @ cov @ d))


@pytest.mark.parametrize("seed", range(8))
def test_close_to_the_best_of_all_combinations(seed: int) -> None:
    rng = np.random.default_rng(seed)
    cov, prices = shrunk_covariance(_returns(seed)), rng.uniform(40, 400, 5)
    target = rng.uniform(50, 300, 5) / prices * rng.choice([-1.0, 1.0], 5)
    fit = fit_whole_shares(target, prices, cov, trade_penalty=0.0)
    capital = np.abs(target * prices).sum()
    options = (np.array(c) * np.sign(target) for c in product(range(8), repeat=5))
    best = min(_error(n, target, prices, cov) for n in options if np.abs(n * prices).sum() <= capital)
    assert np.abs(fit.shares * prices).sum() <= capital * 1.001
    assert (fit.shares * target >= 0).all()
    assert fit.tracking_error == pytest.approx(_error(fit.shares, target, prices, cov))
    assert fit.tracking_error <= best * 1.05 + 1e-9


def test_an_unaffordable_stock_is_replaced_by_the_one_that_moves_like_it() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 0.02, (2, 250))
    noise = rng.normal(0, 0.002, (250, 4))
    cov = shrunk_covariance(np.column_stack([a, a, b, b]) + noise)
    prices = np.array([5000.0, 10.0, 10.0, 10.0])
    target = np.array([1000.0, 1000.0, 1000.0, 1000.0]) / prices
    shares = fit_whole_shares(target, prices, cov, trade_penalty=0.0).shares
    assert shares[0] == 0
    assert shares[1] * 10 > 1700  # the twin takes over the money
    assert (shares[2] + shares[3]) * 10 == pytest.approx(2000, abs=100)


def test_small_improvements_are_not_worth_a_trade() -> None:
    cov, prices = shrunk_covariance(_returns()), np.full(5, 100.0)
    held = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    target = np.array([10.4, 9.7, 10.2, 9.8, 9.9])
    assert (fit_whole_shares(target, prices, cov, held=held).shares == held).all()
    moved = fit_whole_shares(np.array([20.0, 20.0, 5.0, 5.0, 0.0]), prices, cov, held=held).shares
    assert moved[4] == 0 and moved[0] > 15 > 8 > moved[2]


def test_shares_of_other_sleeves_stay() -> None:
    cov, prices = shrunk_covariance(_returns()), np.full(5, 100.0)
    target = np.array([3.0, 0.5, 0.5, 0.5, 0.5])
    shares = fit_whole_shares(target, prices, cov, floor=np.array([3.0, 0, 0, 0, 0])).shares
    assert shares[0] >= 3
    assert (fit_whole_shares(np.zeros(5), prices, cov).shares == 0).all()


def test_no_name_gets_more_than_the_limit() -> None:
    cov, prices = shrunk_covariance(_returns()), np.array([10.0, 10.0, 900.0, 900.0, 900.0])
    target = np.full(5, 200.0) / prices
    assert (fit_whole_shares(target, prices, cov, trade_penalty=0.0).shares[:2] * 10 > 250).any()
    assert (fit_whole_shares(target, prices, cov, max_value=250.0, trade_penalty=0.0).shares[:2] * 10 <= 250).all()


def test_covariance_survives_short_histories_and_more_names_than_days() -> None:
    x = _returns(days=60, names=90)
    x[:50, 3] = np.nan
    x[:, 4] = np.nan
    cov = shrunk_covariance(x)
    assert np.isfinite(cov).all()
    np.testing.assert_allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0
    assert cov[4, 4] == pytest.approx(np.median(np.diag(cov)), rel=0.5)
