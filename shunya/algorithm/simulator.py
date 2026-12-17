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

The constraint kernels mirror the dict helpers in :mod:`shunya.algorithm.targets`
(which the live risk engine uses), vectorized over tickers.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.ops import segment_sum


@dataclass(frozen=True)
class Constraints:
    """Post-signal portfolio constraints; ``None`` disables a constraint."""

    group_gross_cap: Optional[float] = None
    group_gross_cap_raise: bool = False
    group_net_cap: Optional[float] = None
    turnover_budget: Optional[float] = None
    adv_participation: Optional[float] = None
    raise_on_breach: bool = False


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


@partial(jax.jit, static_argnames=("num_groups", "gross_on", "net_on", "turn_on", "adv_on"))
def _scan(
    open_: jnp.ndarray,
    high: jnp.ndarray,
    low: jnp.ndarray,
    close: jnp.ndarray,
    volume: jnp.ndarray,
    weights: jnp.ndarray,
    active: jnp.ndarray,
    rebalance: jnp.ndarray,
    codes: jnp.ndarray,
    cash: jnp.ndarray,
    commission: jnp.ndarray,
    slippage: jnp.ndarray,
    fracs: jnp.ndarray,
    *,
    num_groups: int,
    gross_on: bool,
    net_on: bool,
    turn_on: bool,
    adv_on: bool,
) -> Dict[str, jnp.ndarray]:
    n = close.shape[1]
    f_gross, f_net, f_turn, f_adv = fracs[0], fracs[1], fracs[2], fracs[3]

    def step(state, row):
        cash_, shares, pending, prev, has_prev = state
        o, h, lo, c, v, w, act, reb, code = row

        buy = pending > 0
        price = jnp.where(buy, jnp.minimum(o * (1.0 + slippage), h), jnp.maximum(o * (1.0 - slippage), lo))
        price = jnp.where(pending != 0, price, 0.0)
        cash_ = cash_ - jnp.sum(pending * price) - jnp.sum(jnp.abs(pending) * price) * commission
        shares = shares + pending

        equity = cash_ + jnp.sum(shares * c)
        reb = reb & (equity > 0)
        t = jnp.where(act, w * equity, 0.0)
        breaches = jnp.zeros(4, dtype=bool)
        if gross_on:
            t, b = group_gross_cap(t, code, f_gross, num_groups)
            breaches = breaches.at[0].set(b)
        if net_on:
            t, b = group_net_cap(t, code, f_net, num_groups)
            breaches = breaches.at[1].set(b)
        if turn_on:
            t2, b = turnover_budget(t, prev, act, f_turn)
            t = jnp.where(has_prev, t2, t)
            breaches = breaches.at[2].set(b & has_prev)
        if adv_on:
            t2, b = adv_cap(t, prev, act, c * v, f_adv)
            t = jnp.where(has_prev, t2, t)
            breaches = breaches.at[3].set(b & has_prev)
        t = jnp.where(act, t, 0.0)

        order = jnp.where(reb, t / c - shares, 0.0)
        new_prev = jnp.where(reb, t, prev)
        out = {
            "equity": equity,
            "targets": t,
            "rebalance": reb,
            "fill_size": pending,
            "fill_price": price,
            "breaches": breaches & reb,
        }
        return (cash_, shares, order, new_prev, has_prev | reb), out

    zeros = jnp.zeros(n, jnp.float32)
    init = (cash, zeros, zeros, zeros, jnp.asarray(False))
    _, out = jax.lax.scan(step, init, (open_, high, low, close, volume, weights, active, rebalance, codes))
    return out


def simulate(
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
    commission: float,
    slippage: float,
    constraints: Constraints,
) -> Dict[str, np.ndarray]:
    """
    Run the bar scan over ``(T, n)`` inputs and return per-bar numpy arrays: ``equity``
    ``(T,)``, ``targets`` ``(T, n)`` (dollar, after constraints), ``rebalance`` ``(T,)``,
    ``fill_size`` / ``fill_price`` ``(T, n)`` and ``breaches`` ``(T, 4)`` (gross cap, net
    cap, turnover, ADV).
    """
    c = constraints
    f32 = lambda a: jnp.asarray(a, dtype=jnp.float32)  # noqa: E731
    fracs = f32([c.group_gross_cap or 0.0, c.group_net_cap or 0.0, c.turnover_budget or 0.0, c.adv_participation or 0.0])
    out = _scan(
        f32(open_), f32(high), f32(low), f32(close), f32(volume), f32(weights),
        jnp.asarray(active, dtype=bool), jnp.asarray(rebalance, dtype=bool),
        jnp.asarray(codes, dtype=jnp.int32),
        f32(cash), f32(commission), f32(slippage), fracs,
        num_groups=max(int(num_groups), 1),
        gross_on=c.group_gross_cap is not None,
        net_on=c.group_net_cap is not None,
        turn_on=c.turnover_budget is not None,
        adv_on=c.adv_participation is not None,
    )
    return {k: np.asarray(v) for k, v in out.items()}
