"""
Jitted daily backtest simulator used by :class:`~shunya.algorithm.finbt.FinBT`.

One :func:`jax.lax.scan` over bars. In ``open`` mode, at bar ``t``:

1. Orders placed at ``t - 1`` fill at ``open_t``: buys at ``open * (1 + slippage)`` capped at
   ``high``, sells at ``open * (1 - slippage)`` floored at ``low``; commission is
   ``|shares| * price * commission``, and sells pay the regulatory fees of that date. Slippage
   includes the square-root impact term. Shares are fractional unless a ``sizer`` is given, and there is no
   cash check.
2. Equity is marked at ``close_t``. Shares held short since the previous bar pay the borrow fee first.
3. On rebalance bars, dollar targets ``weights_t * equity_t`` pass the portfolio
   constraints (group gross cap, group net cap, then turnover budget and ADV cap once a
   previous target exists), and the order is ``target / close_t - shares``. Names outside
   the bar's universe target 0. Orders from the last bar never fill.

In ``close`` mode (:class:`CloseFills` given) the bars stop at the pre-close cutoff. At bar ``t`` the
targets are sized on equity marked at those prices, the order fills the same day at the official close
(same slippage and cost rules, capped by the full day's range), and equity is then marked at the
official close. A name without an official close does not trade that day.

A name has a bar where its OHLCV is finite. Without one, its order expires unfilled, no new
order is placed, and the position is held at its last close. After a name's last bar in the
window (delisting) the position is closed at that last close, at no cost, on the next bar.

The constraint kernels mirror the dict helpers in :mod:`shunya.algorithm.targets`
(kept as readable reference implementations), vectorized over tickers.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.ops import segment_sum

from .backtest_config import ConstraintsConfig, CostModel
from .regulatory_fees import FeeSchedule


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


# ``(bar, dollar targets, shares held) -> dollar targets`` that can be held, e.g. in whole shares.
Sizer = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


class CloseFills(NamedTuple):
    """Official closing price and full-day range per ``(T, n)``, for ``close``-mode simulation."""

    price: np.ndarray
    high: np.ndarray
    low: np.ndarray


class _Bar(NamedTuple):
    """Per-bar scan inputs, ``(T, n)``; ``rebalance``, the fee rates and ``borrow`` are ``(T,)``.

    ``fill*`` are the auction price and day range orders trade at; ``raw_ratio`` is raw / adjusted price."""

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
    fill: jnp.ndarray
    fill_high: jnp.ndarray
    fill_low: jnp.ndarray
    can_fill: jnp.ndarray
    raw_ratio: jnp.ndarray
    borrow: jnp.ndarray
    row: jnp.ndarray
    sec: jnp.ndarray
    taf: jnp.ndarray
    taf_cap: jnp.ndarray


class _Params(NamedTuple):
    """Traced scalars: ``fracs`` holds the four constraint fractions (0 when disabled)."""

    commission: jnp.ndarray
    slippage: jnp.ndarray
    impact: jnp.ndarray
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


@partial(jax.jit, static_argnames=("num_groups", "on", "at_close", "sizer"))
def _scan(  # noqa: C901, PLR0913 — compile-time switches
    bars: _Bar,
    params: _Params,
    cash: jnp.ndarray,
    *,
    num_groups: int,
    on: tuple[bool, bool, bool, bool],
    at_close: bool,
    sizer: Sizer | None,
) -> SimOutput:
    """``on`` enables (group gross, group net, turnover, ADV); the keyword arguments are compile-time keys."""
    n = bars.close.shape[1]
    f_gross, f_net, f_turn, f_adv = params.fracs[0], params.fracs[1], params.fracs[2], params.fracs[3]

    def execute(order: jnp.ndarray, b: _Bar) -> tuple[jnp.ndarray, jnp.ndarray]:
        """``(price per share, cash change)`` of filling ``order`` at the bar's auction."""
        adv = b.close * b.volume
        size = jnp.abs(order) * b.fill
        slip = params.slippage + params.impact * jnp.sqrt(size / jnp.where(adv > 0, adv, jnp.inf))
        buy = order > 0
        price = jnp.where(
            buy, jnp.minimum(b.fill * (1.0 + slip), b.fill_high), jnp.maximum(b.fill * (1.0 - slip), b.fill_low)
        )
        price = jnp.where(order != 0, price, 0.0)
        sold = jnp.where(order < 0, -order, 0.0)
        fees = jnp.sum(sold * price) * b.sec + jnp.sum(jnp.minimum(sold / b.raw_ratio * b.taf, b.taf_cap))
        value = jnp.sum(order * price)
        return price, -value - jnp.sum(jnp.abs(order) * price) * params.commission - fees

    def constrain(t: jnp.ndarray, s: _Carry, b: _Bar) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Portfolio constraints on dollar targets, and which of them were breached."""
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
        return t, breaches

    def holdable(t: jnp.ndarray, shares: jnp.ndarray, reb: jnp.ndarray, b: _Bar) -> jnp.ndarray:
        if sizer is None:
            return t
        fit = partial(jax.pure_callback, sizer, jax.ShapeDtypeStruct((n,), jnp.float32))
        return jax.lax.cond(reb, fit, lambda _, x, __: x, b.row, t, shares)

    def step(s: _Carry, b: _Bar):
        exit_ = b.delisted & (s.shares != 0)
        borrow_fee = jnp.sum(jnp.maximum(-s.shares, 0.0) * s.mark) * b.borrow
        cash_ = s.cash + jnp.sum(jnp.where(exit_, s.shares * s.mark, 0.0)) - borrow_fee
        shares = jnp.where(exit_, 0.0, s.shares)
        order = jnp.where(b.can_fill, s.pending, 0.0)
        price, paid = execute(order, b)
        if not at_close:
            cash_, shares = cash_ + paid, shares + order

        mark = jnp.where(b.has_bar, b.close, s.mark)
        equity = cash_ + jnp.sum(shares * mark)
        reb = b.rebalance & (equity > 0)
        t, breaches = constrain(jnp.where(b.active, b.weights * equity, 0.0), s, b)
        t = jnp.where(b.has_bar, holdable(jnp.where(b.active & b.has_bar, t, 0.0), shares, reb, b), shares * mark)
        wanted = jnp.where(reb & b.has_bar, t / jnp.where(b.has_bar, b.close, 1.0) - shares, 0.0)

        if at_close:
            order = jnp.where(b.can_fill, wanted, 0.0)
            price, paid = execute(order, b)
            cash_, shares, wanted = cash_ + paid, shares + order, jnp.zeros(n, jnp.float32)
            mark = jnp.where(b.can_fill, b.fill, mark)
            equity = cash_ + jnp.sum(shares * mark)

        fill = jnp.where(exit_, -s.shares, order)
        out = SimOutput(equity, t, reb, fill, jnp.where(exit_, s.mark, price), breaches & reb, exit_)
        return _Carry(cash_, shares, wanted, jnp.where(reb, t, s.prev), s.has_prev | reb, mark), out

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
    close_fills: CloseFills | None = None,
    fees: FeeSchedule | None = None,
    raw_ratio: np.ndarray | None = None,
    nights: np.ndarray | None = None,
    sizer: Sizer | None = None,
) -> SimOutput:
    """Run the bar scan over ``(T, n)`` inputs; the :class:`SimOutput` fields are numpy arrays.

    Non-finite OHLCV means "no bar" for that name and day. ``close_fills`` switches to ``close`` mode.
    ``fees`` are per-bar regulatory rates (none when omitted); ``raw_ratio`` (raw / adjusted price,
    default 1) converts adjusted shares to the shares actually sold for the per-share fee.
    ``nights`` are the calendar days since the previous bar (default 1), for the borrow fee.
    ``sizer`` turns the constrained dollar targets of a rebalance bar into ones that can be held.
    """
    has_bar = np.logical_and.reduce([np.isfinite(a) for a in (open_, high, low, close, volume)])
    # First bar with none left: ``ends[t]`` is False while the name still has a bar at ``t`` or later.
    ends = ~np.logical_or.accumulate(has_bar[::-1], axis=0)[::-1]
    delisted = ends & np.vstack([np.zeros((1, has_bar.shape[1]), dtype=bool), ~ends[:-1]])
    fr = (
        constraints.group_gross_cap_fraction,
        constraints.group_net_cap_fraction,
        constraints.turnover_budget_fraction,
        constraints.adv_participation_fraction,
    )
    f32 = lambda a: jnp.asarray(a, dtype=jnp.float32)  # noqa: E731
    price = lambda a: f32(np.where(has_bar, a, 0.0))  # noqa: E731
    if close_fills is None:
        can_fill, fill = has_bar, CloseFills(open_, high, low)
    else:
        fill = close_fills
        can_fill = has_bar & np.logical_and.reduce([np.isfinite(a) for a in fill])
    auction = lambda a: f32(np.where(can_fill, a, 0.0))  # noqa: E731
    ratio = np.ones_like(close) if raw_ratio is None else np.where(np.isfinite(raw_ratio), raw_ratio, 1.0)
    rates = fees or FeeSchedule(*(np.zeros(len(close)) for _ in FeeSchedule._fields))
    held = np.ones(len(close)) if nights is None else nights
    bars = _Bar(
        price(open_), price(high), price(low), price(close), price(volume), f32(weights),
        jnp.asarray(active, dtype=bool), jnp.asarray(rebalance, dtype=bool),
        jnp.asarray(codes, dtype=jnp.int32), jnp.asarray(has_bar), jnp.asarray(delisted),
        auction(fill.price), auction(fill.high), auction(fill.low), jnp.asarray(can_fill), f32(ratio),
        f32(costs.borrow_rate / 360.0 * held), jnp.arange(len(close)), *map(f32, rates),
    )
    params = _Params(f32(costs.commission), f32(costs.slippage_frac), f32(costs.impact_frac), f32([f or 0.0 for f in fr]))
    out = _scan(
        bars, params, f32(cash),
        num_groups=max(int(num_groups), 1),
        on=(fr[0] is not None, fr[1] is not None, fr[2] is not None, fr[3] is not None),
        at_close=close_fills is not None,
        sizer=sizer,
    )
    return SimOutput(*map(np.asarray, out))
