from __future__ import annotations

import numpy as np
import pytest

from shunya.algorithm import time_series as ts


def test_tsdelay_and_tsdelta():
    x = np.array([1.0, 2.0, 4.0, 7.0], dtype=float)
    d1 = np.asarray(ts.tsdelay(x, 1), dtype=float)
    assert np.isnan(d1[0])
    assert np.allclose(d1[1:], np.array([1.0, 2.0, 4.0]))

    delta = np.asarray(ts.tsdelta(x, 1), dtype=float)
    assert np.isnan(delta[0])
    assert np.allclose(delta[1:], np.array([1.0, 2.0, 3.0]))


def test_tssum_tsmean_tsstd():
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)
    s = np.asarray(ts.tssum(x, 2), dtype=float)
    m = np.asarray(ts.tsmean(x, 2), dtype=float)
    sd = np.asarray(ts.tsstd(x, 2), dtype=float)
    assert np.isnan(s[0]) and np.isnan(m[0]) and np.isnan(sd[0])
    assert np.allclose(s[1:], np.array([3.0, 5.0, 7.0]))
    assert np.allclose(m[1:], np.array([1.5, 2.5, 3.5]))
    assert np.allclose(sd[1:], np.array([0.5, 0.5, 0.5]))


def test_tsrank_and_tszscore():
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)
    r = np.asarray(ts.tsrank(x, 3), dtype=float)
    z = np.asarray(ts.tszscore(x, 3), dtype=float)
    assert np.isnan(r[0]) and np.isnan(r[1])
    assert np.allclose(r[2:], np.array([1.0, 1.0]))
    assert np.isnan(z[0]) and np.isnan(z[1])
    assert z[2] == pytest.approx((3.0 - 2.0) / np.std([1.0, 2.0, 3.0]))


def test_tsregression_all_retvals():
    y = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)
    x = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
    b = np.asarray(ts.tsregression(y, x, window=3, retval="b"), dtype=float)
    a = np.asarray(ts.tsregression(y, x, window=3, retval="a"), dtype=float)
    est = np.asarray(ts.tsregression(y, x, window=3, retval="estimate"), dtype=float)
    err = np.asarray(ts.tsregression(y, x, window=3, retval="error"), dtype=float)
    assert np.isnan(b[0]) and np.isnan(b[1])
    assert b[2] == pytest.approx(1.0)
    assert a[2] == pytest.approx(1.0)
    assert est[3] == pytest.approx(4.0)
    assert err[3] == pytest.approx(0.0)


def test_tsregression_with_lag():
    y = np.array([2.0, 4.0, 6.0, 8.0], dtype=float)
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)
    b = np.asarray(ts.tsregression(y, x, window=2, lag=1, retval="b"), dtype=float)
    assert np.isnan(b[0]) and np.isnan(b[1])
    assert b[2] == pytest.approx(2.0)


def test_humpdecay():
    x = np.array([100.0, 100.1, 101.0], dtype=float)
    out = np.asarray(ts.humpdecay(x, hump=0.5), dtype=float)
    assert out[0] == pytest.approx(100.0)
    assert out[1] == pytest.approx(100.0)
    assert out[2] == pytest.approx(101.0)


def test_invalid_window_lag_raise():
    with pytest.raises(ValueError):
        ts.tssum(np.array([1.0, 2.0]), 0)
    with pytest.raises(ValueError):
        ts.tsdelay(np.array([1.0, 2.0]), -1)


def test_window_ops_are_nan_while_a_gap_is_in_the_window():
    # One gap session NaNs every window that contains it, then the op recovers.
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0], dtype=float)
    gap_or_warmup = [True, False, True, True, False, False]
    m = np.asarray(ts.tsmean(x, 2), dtype=float)
    assert list(np.isnan(m)) == gap_or_warmup
    assert np.allclose(m[[1, 4, 5]], [1.5, 4.5, 5.5])
    sd = np.asarray(ts.tsstd(x, 2), dtype=float)
    assert list(np.isnan(sd)) == gap_or_warmup
    z = np.asarray(ts.tszscore(x, 2), dtype=float)
    assert list(np.isnan(z)) == gap_or_warmup


def test_tsdelay_counts_gap_sessions_as_bars():
    x = np.array([1.0, np.nan, 3.0], dtype=float)
    d = np.asarray(ts.tsdelay(x, 1), dtype=float)
    assert np.isnan(d[0]) and np.isnan(d[2])  # the value one session back is the gap


# --- Reference oracle: the pre-JAX numpy loops, kept to pin the jitted kernels' semantics. ---


def _ref_windows(arr: np.ndarray, window: int):
    n, m = arr.shape
    for j in range(m):
        for t in range(window - 1, n):
            yield t, j, arr[t - window + 1 : t + 1, j]


def _ref_sum(arr, w):
    out = np.full_like(arr, np.nan)
    for t, j, v in _ref_windows(arr, w):
        if np.isfinite(v).all():
            out[t, j] = v.sum()
    return out


def _ref_std(arr, w, eps=1e-12):
    out = np.full_like(arr, np.nan)
    for t, j, v in _ref_windows(arr, w):
        if np.isfinite(v).all():
            sd = float(np.std(v))
            out[t, j] = sd if sd > eps else 0.0
    return out


def _ref_zscore(arr, w, eps=1e-12):
    mean = _ref_sum(arr, w) / w
    std = _ref_std(arr, w, eps)
    out = np.full_like(arr, np.nan)
    valid = np.isfinite(arr) & np.isfinite(mean) & np.isfinite(std)
    nz = std > eps
    out[valid & nz] = (arr - mean)[valid & nz] / std[valid & nz]
    out[valid & ~nz] = 0.0
    return out


def _ref_rank(arr, w):
    out = np.full_like(arr, np.nan)
    for t, j, v in _ref_windows(arr, w):
        last = v[-1]
        f = v[np.isfinite(v)]
        if not np.isfinite(last) or f.size < 0.8 * w:
            continue
        if f.size <= 1:
            out[t, j] = 0.0
        else:
            out[t, j] = (np.sum(f < last) + 0.5 * (np.sum(f == last) - 1.0)) / (f.size - 1)
    return out


def _ref_regression(y, x, w, lag, retval, eps=1e-12):
    xl = np.full_like(x, np.nan)
    xl[lag:] = x[: len(x) - lag] if lag else x
    out = np.full_like(y, np.nan)
    for t, j, wy in _ref_windows(y, w):
        wx = xl[t - w + 1 : t + 1, j]
        mk = np.isfinite(wy) & np.isfinite(wx)
        if mk.sum() < max(2, 0.8 * w):
            continue
        xv, yv = wx[mk], wy[mk]
        varx = np.mean((xv - xv.mean()) ** 2)
        if varx <= eps:
            continue
        b = np.mean((xv - xv.mean()) * (yv - yv.mean())) / varx
        a = yv.mean() - b * xv.mean()
        est = a + b * xl[t, j]
        out[t, j] = {"a": a, "b": b, "estimate": est, "error": y[t, j] - est}[retval]
    return out


def _ref_hump(arr, hump):
    out = arr.copy()
    for t in range(1, len(arr)):
        both = np.isfinite(arr[t]) & np.isfinite(arr[t - 1])
        keep = both & (np.abs(arr[t] - arr[t - 1]) <= hump)
        out[t] = np.where(keep, arr[t - 1], arr[t])
    return out


def _panel(seed: int = 0, shape=(80, 6), loc: float = 100.0, scale: float = 3.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = loc + scale * rng.standard_normal(shape)
    x[rng.random(shape) < 0.05] = np.nan
    x[10:14, 2] = 42.0  # constant window: std must be exactly 0
    x[:, 5] = np.round(x[:, 5])  # ties for tsrank
    return x.astype(np.float32).astype(float)


def _close(got, want, rtol=1e-4, atol=1e-4):
    got = np.asarray(got, dtype=float)
    assert np.array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_allclose(got[~np.isnan(got)], want[~np.isnan(want)], rtol=rtol, atol=atol)


@pytest.mark.parametrize("w", [1, 3, 10])
def test_jax_window_ops_match_reference(w: int) -> None:
    x = _panel()
    _close(ts.tssum(x, w), _ref_sum(x, w), rtol=1e-5)
    _close(ts.tsmean(x, w), _ref_sum(x, w) / w, rtol=1e-5)
    _close(ts.tsstd(x, w), _ref_std(x, w), atol=2e-3)
    _close(ts.tszscore(x, w), _ref_zscore(x, w), atol=2e-3)
    _close(ts.tsrank(x, w), _ref_rank(x, w))
    assert float(np.asarray(ts.tsstd(x, 4))[13, 2]) == 0.0


@pytest.mark.parametrize("retval", ["a", "b", "estimate", "error"])
@pytest.mark.parametrize("lag", [0, 2])
def test_jax_regression_matches_reference(retval: str, lag: int) -> None:
    rng = np.random.default_rng(1)
    x = _panel(seed=2, loc=0.0, scale=0.02)
    y = 0.5 + 1.5 * np.nan_to_num(x) + 0.01 * rng.standard_normal(x.shape)
    y[rng.random(x.shape) < 0.05] = np.nan
    y = y.astype(np.float32).astype(float)
    _close(ts.tsregression(y, x, 12, lag=lag, retval=retval), _ref_regression(y, x, 12, lag, retval), rtol=2e-3, atol=2e-3)


def test_a_new_listing_has_no_long_window_statistics_yet() -> None:
    rng = np.random.default_rng(3)
    market = rng.normal(0, 0.01, (120, 1))
    y = market + rng.normal(0, 0.01, (120, 2))
    y[:60, 0] = np.nan  # listed on bar 60
    beta = np.asarray(ts.tsregression(y, np.broadcast_to(market, y.shape), 50))
    rank = np.asarray(ts.tsrank(y, 50))
    for out in (beta, rank):
        assert np.isnan(out[:99, 0]).all() and np.isfinite(out[99:, 0]).all()
        assert np.isfinite(out[49:, 1]).all()


def test_jax_humpdecay_and_delay_match_reference() -> None:
    x = _panel()
    _close(ts.humpdecay(x, 2.0), _ref_hump(x, 2.0), rtol=0, atol=0)
    d = np.full_like(x, np.nan)
    d[3:] = x[:-3]
    _close(ts.tsdelay(x, 3), d, rtol=0, atol=0)
    assert np.isnan(np.asarray(ts.tsdelay(x, 500))).all()
