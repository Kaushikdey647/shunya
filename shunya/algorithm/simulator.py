"""
Jitted daily backtest simulator used by :class:`~shunya.algorithm.finbt.FinBT`.

One :func:`jax.lax.scan` over bars. At bar ``t``:

1. Orders placed at ``t - 1`` fill at ``open_t``: buys at ``open * (1 + slippage)`` capped at
   ``high``, sells at ``open * (1 - slippage)`` floored at ``low``; commission is
   ``|shares| * price * commission``. Shares are fractional and there is no cash check.
2. Equity is marked at ``close_t``.
3. On rebalance bars, dollar targets ``weights_t * equity_t`` pass the portfolio
   constraints (group gross cap, group net cap, then turnover budget and ADV cap once a
   previous target exists), and the order is ``target / close_t - shares``. Names outside
   the bar's universe target 0. Orders from the last bar never fill.

A name has a bar where its OHLCV is finite. Without one, its order expires unfilled, no new
order is placed, and the position is held at its last close. After a name's last bar in the
window (delisting) the position is closed at that last close, at no cost, on the next bar.

The constraint kernels mirror the dict helpers in :mod:`shunya.algorithm.targets`
(kept as readable reference implementations), vectorized over tickers.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.ops import segment_sum

from .backtest_config import ConstraintsConfig, CostModel


def group_gross_cap(
    t: jnp.ndarray, codes: jnp.ndarray, frac: jnp.ndarray, num_groups: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Scale each group whose gross exceeds ``frac`` of total gross down to the cap."""
    total = jnp.sum(jnp.abs(t))
    cap = total * frac
    gross = segment_sum(jnp.abs(t), codes, num_segments=num_groups)
    breach = (gross > cap) & (total > 0)
    k = jnp.where(breach & (gross > 0), cap / jnp.where(gross > 0, gross, 1.0), 1.0)
    return t * k[codes], jnp.any(breach)


def group_net_cap(
    t: jnp.ndarray, codes: jnp.ndarray, frac: jnp.ndarray, num_groups: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Shrink each group whose ``|net|`` exceeds ``frac`` of total gross (see ``apply_group_net_cap``)."""
    total = jnp.sum(jnp.abs(t))
    cap = total * frac
    net = segment_sum(t, codes, num_segments=num_groups)
    gross = segment_sum(jnp.abs(t), codes, num_segments=num_groups)
    breach = (jnp.abs(net) > cap) & (total > 0)
    rest = jnp.maximum(total - gross, 0.0)
    denom = jnp.abs(net) - frac * gross
    safe_net = jnp.where(net != 0, jnp.abs(net), 1.0)
    k = jnp.where(denom <= 0, cap / safe_net, frac * rest / jnp.where(denom > 0, denom, 1.0))
    k = jnp.where(breach & (net != 0), jnp.clip(k, 0.0, 1.0), 1.0)
    return t * k[codes], jnp.any(breach)


def turnover_budget(
    t: jnp.ndarray, prev: jnp.ndarray, active: jnp.ndarray, frac: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Move active names only part of the way when ``sum|t - prev|`` exceeds ``frac * gross``."""
    gross = jnp.sum(jnp.abs(t))
    limit = gross * frac
    turnover = jnp.sum(jnp.where(active, jnp.abs(t - prev), 0.0))
    breach = (turnover > limit) & (gross > 0)
    k = jnp.where(breach, limit / jnp.where(turnover > 0, turnover, 1.0), 1.0)
    return jnp.where(active, prev + (t - prev) * k, t), breach


def adv_cap(
    t: jnp.ndarray, prev: jnp.ndarray, active: jnp.ndarray, adv_usd: jnp.ndarray, frac: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Clip each active name's dollar delta to ``frac * adv_usd`` (names with no ADV are uncapped)."""
    cap = jnp.where(jnp.isfinite(adv_usd), adv_usd, 0.0) * frac
    d = t - prev
    hit = active & (cap > 0) & (jnp.abs(d) > cap)
    return jnp.where(hit, prev + jnp.sign(d) * cap, t), jnp.any(hit)


class _Bar(NamedTuple):
    """Per-bar scan inputs; each field is ``(T, n)`` except ``rebalance`` ``(T,)``."""

    open: jnp.ndarray
    high: jnp.ndarray
    low: jnp.ndarray
    close: jnp.ndarray
    volume: jnp.ndarray
    weights: jnp.ndarray
    active: jnp.ndarray
    rebalance: jnp.ndarray
    codes: jnp.ndarray
    has_bar: jnp.ndarray
    delisted: jnp.ndarray


class _Params(NamedTuple):
    """Traced scalars: ``fracs`` holds the four constraint fractions (0 when disabled)."""

    commission: jnp.ndarray
    slippage: jnp.ndarray
    fracs: jnp.ndarray


_Arr = jax.Array | np.ndarray


class SimOutput(NamedTuple):
    """Per-bar scan records: ``(T,)`` for ``equity`` / ``rebalance``, ``(T, n)`` for ``targets``
    (dollar, after constraints) / ``fill_size`` / ``fill_price``, ``(T, 4)`` for ``breaches``
    (group gross cap, group net cap, turnover, ADV). ``delisted`` ``(T, n)`` marks fills that closed
    a position because the name has no later bar. Targets of names without a bar are the held value."""

    equity: _Arr
    targets: _Arr
    rebalance: _Arr
    fill_size: _Arr
    fill_price: _Arr
    breaches: _Arr
    delisted: _Arr


class _Carry(NamedTuple):
    cash: jnp.ndarray
    shares: jnp.ndarray
    pending: jnp.ndarray
    prev: jnp.ndarray
    has_prev: jnp.ndarray
    mark: jnp.ndarray


@partial(jax.jit, static_argnames=("num_groups", "on"))
def _scan(
    bars: _Bar, params: _Params, cash: jnp.ndarray, *, num_groups: int, on: tuple[bool, bool, bool, bool]
) -> SimOutput:
    """``on`` enables (group gross, group net, turnover, ADV); it and ``num_groups`` are compile-time keys."""
    n = bars.close.shape[1]
    f_gross, f_net, f_turn, f_adv = params.fracs[0], params.fracs[1], params.fracs[2], params.fracs[3]
    slip, comm = params.slippage, params.commission

    def step(s: _Carry, b: _Bar):
        pending = jnp.where(b.has_bar, s.pending, 0.0)
        buy = pending > 0
        price = jnp.where(buy, jnp.minimum(b.open * (1.0 + slip), b.high), jnp.maximum(b.open * (1.0 - slip), b.low))
        price = jnp.where(pending != 0, price, 0.0)
        cash_ = s.cash - jnp.sum(pending * price) - jnp.sum(jnp.abs(pending) * price) * comm
        exit_ = b.delisted & (s.shares != 0)
        cash_ = cash_ + jnp.sum(jnp.where(exit_, s.shares * s.mark, 0.0))
        shares = jnp.where(exit_, 0.0, s.shares + pending)
        mark = jnp.where(b.has_bar, b.close, s.mark)

        equity = cash_ + jnp.sum(shares * mark)
        reb = b.rebalance & (equity > 0)
        t = jnp.where(b.active, b.weights * equity, 0.0)
        breaches = jnp.zeros(4, dtype=bool)
        if on[0]:
            t, hit = group_gross_cap(t, b.codes, f_gross, num_groups)
            breaches = breaches.at[0].set(hit)
        if on[1]:
            t, hit = group_net_cap(t, b.codes, f_net, num_groups)
            breaches = breaches.at[1].set(hit)
        if on[2]:
            t2, hit = turnover_budget(t, s.prev, b.active, f_turn)
            t = jnp.where(s.has_prev, t2, t)
            breaches = breaches.at[2].set(hit & s.has_prev)
        if on[3]:
            t2, hit = adv_cap(t, s.prev, b.active, b.close * b.volume, f_adv)
            t = jnp.where(s.has_prev, t2, t)
            breaches = breaches.at[3].set(hit & s.has_prev)
        t = jnp.where(b.has_bar, jnp.where(b.active, t, 0.0), shares * mark)

        fill = jnp.where(exit_, -s.shares, pending)
        out = SimOutput(equity, t, reb, fill, jnp.where(exit_, s.mark, price), breaches & reb, exit_)
        order = jnp.where(reb & b.has_bar, t / jnp.where(b.has_bar, b.close, 1.0) - shares, 0.0)
        return _Carry(cash_, shares, order, jnp.where(reb, t, s.prev), s.has_prev | reb, mark), out

    zeros = jnp.zeros(n, jnp.float32)
    _, out = jax.lax.scan(step, _Carry(cash, zeros, zeros, zeros, jnp.asarray(False), zeros), bars)
    return out


def simulate(  # noqa: PLR0913 — OHLCV + weights/active/codes arrays at sim boundary
    *,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    weights: np.ndarray,
    active: np.ndarray,
    rebalance: np.ndarray,
    codes: np.ndarray,
    num_groups: int,
    cash: float,
    costs: CostModel,
    constraints: ConstraintsConfig,
) -> SimOutput:
    """Run the bar scan over ``(T, n)`` inputs; the :class:`SimOutput` fields are numpy arrays.

    Non-finite OHLCV means "no bar" for that name and day.
    """
    has_bar = np.logical_and.reduce([np.isfinite(a) for a in (open_, high, low, close, volume)])
    # First bar with none left: ``ends[t]`` is False while the name still has a bar at ``t`` or later.
    ends = ~np.logical_or.accumulate(has_bar[::-1], axis=0)[::-1]
    delisted = ends & np.vstack([np.zeros((1, has_bar.shape[1]), dtype=bool), ~ends[:-1]])
    fr = (
        constraints.sector_gross_cap_fraction,
        constraints.group_net_cap_fraction,
        constraints.turnover_budget_fraction,
        constraints.adv_participation_fraction,
    )
    f32 = lambda a: jnp.asarray(a, dtype=jnp.float32)  # noqa: E731
    price = lambda a: f32(np.where(has_bar, a, 0.0))  # noqa: E731
    bars = _Bar(
        price(open_), price(high), price(low), price(close), price(volume), f32(weights),
        jnp.asarray(active, dtype=bool), jnp.asarray(rebalance, dtype=bool),
        jnp.asarray(codes, dtype=jnp.int32), jnp.asarray(has_bar), jnp.asarray(delisted),
    )
    params = _Params(f32(costs.commission), f32(costs.slippage_frac), f32([f or 0.0 for f in fr]))
    out = _scan(
        bars, params, f32(cash),
        num_groups=max(int(num_groups), 1),
        on=(fr[0] is not None, fr[1] is not None, fr[2] is not None, fr[3] is not None),
    )
    return SimOutput(*map(np.asarray, out))
