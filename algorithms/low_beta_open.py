"""Stocks that move least with the market (one-year beta)."""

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
    market = jnp.broadcast_to(jnp.nanmean(rets.data, axis=1, keepdims=True), rets.shape)
    return -cs.rank(ts.regression(rets, market, 252, retval="b"))
