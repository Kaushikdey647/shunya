"""Companies that return cash: a falling share count plus dividends over one year."""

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
    # Raw over adjusted price falls with every split and dividend, so it puts old share counts in today's units
    # and adds the dividends paid since.
    adjust = ctx.raw_close / ctx.close
    shares = ctx.fun.Shares_Outstanding
    change = shares / (ts.delay(shares, 252) * ts.delay(adjust, 252) / adjust) - 1.0
    # SEC data stops updating the count of companies with several share classes; a year without change is stale.
    fresh = ts.std(shares / 1e9, 252).data > 0
    # A split shows in the price before it shows in a filing; such jumps are not buybacks or issuance.
    return -cs.rank(jnp.where(fresh & (jnp.abs(change.data) < 0.3), change.data, jnp.nan))
