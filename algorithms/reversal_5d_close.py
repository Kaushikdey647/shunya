"""5-day reversal traded at the close."""

CONFIG = {
    "execution_mode": "close",
    "long_only": True,
    "decay": 0.5,
    "truncation": 0.05,
    "max_single_weight": 0.05,
    "nan_policy": "zero_fill",
}

BACKTEST = {"index": "SP100", "benchmark": "SPY"}


def alpha(ctx):
    ts, cs = ctx.ts, ctx.cs
    rets = ctx.close / ts.delay(ctx.close, 1) - 1.0
    week = ctx.close / ts.delay(ctx.close, 5) - 1.0
    return -cs.rank(week / (ts.std(rets, 21) + 1e-4))
