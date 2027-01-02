"""
Time-series operator helpers for alpha research.

Functions accept 1D ``(time,)`` or 2D ``(time, n_series)`` arrays and return
``float32`` JAX arrays. Rolling operators emit ``nan`` until enough lookback
history is available. Every operator is causal (row ``t`` reads rows ``<= t`` only)
and jitted with the window / lag as a static argument.

Windowed kernels loop over the ``window`` lags with :func:`jax.lax.fori_loop`, so memory
stays ``O(time * n_series)``. Moments are taken around a per-window reference value,
which keeps float32 exact for constant windows.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

_EPS = 1e-12
# Share of the window that must hold data in the operators that skip gaps.
_MIN_COVERAGE = 0.8
_TsRegRetval = Literal["error", "a", "b", "estimate"]


def _as_2d(x: jnp.ndarray | np.ndarray) -> tuple[jnp.ndarray, bool]:
    arr = jnp.asarray(x, dtype=jnp.float32)
    if arr.ndim == 1:
        return arr[:, None], True
    if arr.ndim == 2:
        return arr, False
    raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")


def _restore(arr: jnp.ndarray, squeeze: bool) -> jnp.ndarray:
    return arr[:, 0] if squeeze else arr


def _validate_window(window: int) -> None:
    if int(window) != window or window <= 0:
        raise ValueError(f"window must be a positive integer, got {window!r}")


def _validate_lag(lag: int) -> None:
    if int(lag) != lag or lag < 0:
        raise ValueError(f"lag must be a non-negative integer, got {lag!r}")


def _shift(x: jnp.ndarray, k: jnp.ndarray | int) -> jnp.ndarray:
    """``x`` delayed by ``k`` rows; the first ``k`` rows are ``nan``. ``k`` may be traced."""
    rows = jnp.arange(x.shape[0])[:, None]
    return jnp.where(rows >= k, jnp.roll(x, k, axis=0), jnp.nan)


def _enough(window: int) -> int:
    """Fewest observations in a window for the operators that skip gaps."""
    return math.ceil(window * _MIN_COVERAGE)


def _warm(x: jnp.ndarray, window: int) -> jnp.ndarray:
    """True on rows that have a full ``window`` of lookback."""
    return (jnp.arange(x.shape[0]) >= window - 1)[:, None]


@partial(jax.jit, static_argnums=1)
def _tsdelay(x: jnp.ndarray, lag: int) -> jnp.ndarray:
    return _shift(x, lag)


@partial(jax.jit, static_argnums=1)
def _window_moments(x: jnp.ndarray, window: int) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Finite count, mean and population variance of each full window, around ``x[t]``."""
    ref = x

    def body(k, acc):
        cnt, s1, s2 = acc
        v = _shift(x, k)
        ok = jnp.isfinite(v)
        d = jnp.where(ok, v - ref, 0.0)
        return cnt + ok, s1 + d, s2 + d * d

    zeros = jnp.zeros_like(x)
    cnt, s1, s2 = jax.lax.fori_loop(0, window, body, (zeros, zeros, zeros))
    full = cnt == window
    mean_d = s1 / window
    var = jnp.maximum(s2 / window - mean_d * mean_d, 0.0)
    nan = jnp.full_like(x, jnp.nan)
    return cnt, jnp.where(full, ref + mean_d, nan), jnp.where(full, var, nan)


@partial(jax.jit, static_argnums=1)
def _tssum(x: jnp.ndarray, window: int) -> jnp.ndarray:
    def body(k, acc):
        cnt, s = acc
        v = _shift(x, k)
        ok = jnp.isfinite(v)
        return cnt + ok, s + jnp.where(ok, v, 0.0)

    zeros = jnp.zeros_like(x)
    cnt, s = jax.lax.fori_loop(0, window, body, (zeros, zeros))
    return jnp.where(cnt == window, s, jnp.nan)


@partial(jax.jit, static_argnums=1)
def _tsstd(x: jnp.ndarray, window: int, eps: float) -> jnp.ndarray:
    _, _, var = _window_moments(x, window)
    std = jnp.sqrt(var)
    return jnp.where(std > eps, std, jnp.where(jnp.isfinite(std), 0.0, jnp.nan))


@partial(jax.jit, static_argnums=1)
def _tszscore(x: jnp.ndarray, window: int, eps: float) -> jnp.ndarray:
    _, mean, var = _window_moments(x, window)
    std = jnp.sqrt(var)
    valid = jnp.isfinite(x) & jnp.isfinite(mean) & jnp.isfinite(std)
    nonzero = std > eps
    z = (x - mean) / jnp.where(nonzero, std, 1.0)
    return jnp.where(valid & nonzero, z, jnp.where(valid, 0.0, jnp.nan))


@partial(jax.jit, static_argnums=1)
def _tsrank(x: jnp.ndarray, window: int) -> jnp.ndarray:
    last = x

    def body(k, acc):
        cnt, less, equal = acc
        v = _shift(x, k)
        ok = jnp.isfinite(v)
        return cnt + ok, less + (ok & (v < last)), equal + (ok & (v == last))

    zeros = jnp.zeros_like(x)
    cnt, less, equal = jax.lax.fori_loop(0, window, body, (zeros, zeros, zeros))
    rank = (less + 0.5 * (equal - 1.0)) / jnp.maximum(cnt - 1.0, 1.0)
    rank = jnp.where(cnt <= 1, 0.0, rank)
    return jnp.where(_warm(x, window) & (cnt >= _enough(window)) & jnp.isfinite(last), rank, jnp.nan)


@partial(jax.jit, static_argnums=(2, 3, 4))
def _tsregression(  # noqa: PLR0913 — jax kernel mirrors public tsregression
    y: jnp.ndarray, x: jnp.ndarray, window: int, lag: int, retval: str, eps: float
) -> jnp.ndarray:
    xl = _shift(x, lag)

    def ref_body(k, ref):
        # Newest jointly finite pair in the window anchors the moments.
        vy, vx = _shift(y, k), _shift(xl, k)
        ok = jnp.isfinite(vy) & jnp.isfinite(vx)
        take = ok & jnp.isnan(ref[0])
        return jnp.where(take, vx, ref[0]), jnp.where(take, vy, ref[1])

    nan = jnp.full_like(y, jnp.nan)
    rx, ry = jax.lax.fori_loop(0, window, ref_body, (nan, nan))

    def mean_body(k, acc):
        cnt, sx, sy = acc
        vy, vx = _shift(y, k), _shift(xl, k)
        ok = jnp.isfinite(vy) & jnp.isfinite(vx)
        return cnt + ok, sx + jnp.where(ok, vx - rx, 0.0), sy + jnp.where(ok, vy - ry, 0.0)

    zeros = jnp.zeros_like(y)
    cnt, sx, sy = jax.lax.fori_loop(0, window, mean_body, (zeros, zeros, zeros))
    safe_cnt = jnp.maximum(cnt, 1.0)
    mx, my = sx / safe_cnt, sy / safe_cnt

    def var_body(k, acc):
        vxx, vxy = acc
        vy, vx = _shift(y, k), _shift(xl, k)
        ok = jnp.isfinite(vy) & jnp.isfinite(vx)
        dx = jnp.where(ok, vx - rx - mx, 0.0)
        dy = jnp.where(ok, vy - ry - my, 0.0)
        return vxx + dx * dx, vxy + dx * dy

    sxx, sxy = jax.lax.fori_loop(0, window, var_body, (zeros, zeros))
    varx = sxx / safe_cnt
    ok = _warm(y, window) & (cnt >= max(2, _enough(window))) & (varx > eps)
    b = sxy / jnp.where(ok, sxx, 1.0)
    a = (my + ry) - b * (mx + rx)
    est = a + b * xl
    err = y - est
    out = {"a": a, "b": b, "estimate": est, "error": err}[retval]
    return jnp.where(ok, out, jnp.nan)


@jax.jit
def _humpdecay(x: jnp.ndarray, hump: float) -> jnp.ndarray:
    prev = _shift(x, 1)
    both = jnp.isfinite(x) & jnp.isfinite(prev)
    return jnp.where(both & (jnp.abs(x - prev) <= hump), prev, x)


def tsdelay(x: jnp.ndarray | np.ndarray, lag: int) -> jnp.ndarray:
    """Shift series forward by ``lag`` bars (leading rows are ``nan``)."""
    _validate_lag(lag)
    arr, squeeze = _as_2d(x)
    return _restore(_tsdelay(arr, int(lag)), squeeze)


def tsdelta(x: jnp.ndarray | np.ndarray, lag: int) -> jnp.ndarray:
    """``x - tsdelay(x, lag)``."""
    _validate_lag(lag)
    arr, squeeze = _as_2d(x)
    return _restore(arr - _tsdelay(arr, int(lag)), squeeze)


def tssum(x: jnp.ndarray | np.ndarray, window: int) -> jnp.ndarray:
    """Rolling sum over ``window`` bars (requires full finite window)."""
    _validate_window(window)
    arr, squeeze = _as_2d(x)
    return _restore(_tssum(arr, int(window)), squeeze)


def tsmean(x: jnp.ndarray | np.ndarray, window: int) -> jnp.ndarray:
    """Rolling mean ``tssum / window``."""
    return tssum(x, window) / float(window)


def tsstd(
    x: jnp.ndarray | np.ndarray, window: int, *, eps: float = _EPS
) -> jnp.ndarray:
    """Rolling population std; emits 0 when std ≤ ``eps``."""
    _validate_window(window)
    arr, squeeze = _as_2d(x)
    return _restore(_tsstd(arr, int(window), float(eps)), squeeze)


def tszscore(
    x: jnp.ndarray | np.ndarray, window: int, *, eps: float = _EPS
) -> jnp.ndarray:
    """Rolling z-score of the current bar against its window mean and std."""
    _validate_window(window)
    arr, squeeze = _as_2d(x)
    return _restore(_tszscore(arr, int(window), float(eps)), squeeze)


def tsrank(x: jnp.ndarray | np.ndarray, window: int) -> jnp.ndarray:
    """Rolling percentile rank of the current bar within the window; ``nan`` with data on under 80% of its bars."""
    _validate_window(window)
    arr, squeeze = _as_2d(x)
    return _restore(_tsrank(arr, int(window)), squeeze)


def tsregression(  # noqa: PLR0913 — window/lag/retval/eps match WorldQuant-style API
    y: jnp.ndarray | np.ndarray,
    x: jnp.ndarray | np.ndarray,
    window: int,
    lag: int = 0,
    retval: _TsRegRetval = "b",
    *,
    eps: float = _EPS,
) -> jnp.ndarray:
    """Rolling OLS of ``y`` on lagged ``x``; ``retval`` selects coefficient or residual.

    Skips bars where either side is missing; ``nan`` when fewer than 80% of the window's bars (or 2) are left.
    """
    _validate_window(window)
    _validate_lag(lag)
    if retval not in {"error", "a", "b", "estimate"}:
        raise ValueError("retval must be one of: 'error', 'a', 'b', 'estimate'")
    y2, squeeze = _as_2d(y)
    x2, squeeze_x = _as_2d(x)
    if squeeze != squeeze_x or y2.shape != x2.shape:
        raise ValueError(f"y and x must have matching shapes, got {y2.shape} and {x2.shape}")
    return _restore(_tsregression(y2, x2, int(window), int(lag), retval, float(eps)), squeeze)


def humpdecay(x: jnp.ndarray | np.ndarray, hump: float) -> jnp.ndarray:
    """Limit bar-to-bar moves to ±``hump`` (raises if ``hump`` is negative)."""
    if hump < 0:
        raise ValueError(f"hump must be non-negative, got {hump}")
    arr, squeeze = _as_2d(x)
    return _restore(_humpdecay(arr, float(hump)), squeeze)
