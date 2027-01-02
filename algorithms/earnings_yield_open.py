"""Value: last four quarters of profit against market value."""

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


def last_four_quarters(ts, x):
    """Sum of the values known now and about one, two and three quarters ago."""
    return x + ts.delay(x, 63) + ts.delay(x, 126) + ts.delay(x, 189)


def alpha(ctx):
    shares = ctx.fun.Shares_Outstanding
    # SEC data stops updating the count of companies with several share classes; a year without change is stale.
    current = jnp.where(ctx.ts.std(shares / 1e9, 252).data > 0, shares.data, jnp.nan)
    market_value = ctx.raw_close * current
    return ctx.cs.rank(last_four_quarters(ctx.ts, ctx.fun.Net_Income) / market_value)
