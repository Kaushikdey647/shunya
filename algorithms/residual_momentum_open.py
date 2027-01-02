"""12-1 month momentum of the part of each return that the market does not explain."""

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
    own = ts.regression(rets, market, 252, retval="error")
    steady = ts.delay(ts.mean(own, 231), 21) / (ts.delay(ts.std(own, 231), 21) + 1e-4)
    return cs.rank(steady)
