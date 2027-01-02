"""Stocks that gain overnight rather than during the day, over the past quarter."""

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
    overnight = ctx.open / ts.delay(ctx.close, 1) - 1.0
    intraday = ctx.close / ctx.open - 1.0
    return cs.rank(ts.mean(overnight, 63) - ts.mean(intraday, 63))
