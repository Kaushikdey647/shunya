"""Avoid stocks with a recent one-day jump: a low best day of the past month."""

import jax.numpy as jnp

CONFIG = {
    "execution_mode": "open",
    "long_only": True,
    "decay": 0.9,
    "truncation": 0.05,
    "max_single_weight": 0.05,
    "nan_policy": "zero_fill",
}

BACKTEST = {"index": "SP100", "benchmark": "SPY"}


def alpha(ctx):
    ts, cs = ctx.ts, ctx.cs
    rets = ctx.close / ts.delay(ctx.close, 1) - 1.0
    best_day = jnp.max(jnp.stack([ts.delay(rets, k).data for k in range(21)]), axis=0)
    full_month = jnp.isfinite(ts.sum(rets, 21).data)
    return -cs.rank(jnp.where(full_month, best_day, jnp.nan))
