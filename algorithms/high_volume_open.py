"""Unusually high trading volume this week against the past quarter."""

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
    return cs.rank(ts.mean(ctx.volume, 5) / ts.mean(ctx.volume, 63))
