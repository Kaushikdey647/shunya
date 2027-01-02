"""Quarterly profit against the same quarter a year earlier, scaled by assets."""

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
    profit = ctx.fun.Net_Income
    return cs.rank((profit - ts.delay(profit, 252)) / ctx.fun.Total_Assets)
