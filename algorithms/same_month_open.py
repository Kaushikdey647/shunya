"""Stocks that did well in the coming calendar month in each of the past three years."""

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
    month = ctx.close / ts.delay(ctx.close, 21) - 1.0
    return cs.rank(ts.delay(month, 231) + ts.delay(month, 483) + ts.delay(month, 735))
