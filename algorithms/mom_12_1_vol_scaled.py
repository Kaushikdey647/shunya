"""12-1 month momentum over 63-day volatility, dollar neutral."""

CONFIG = {
    "execution_mode": "open",
    "long_only": False,
    "decay": 0.5,
    "truncation": 0.05,
    "max_single_weight": 0.1,
    "nan_policy": "zero_fill",
}

BACKTEST = {"index": "SP100", "benchmark": "SPY"}


def alpha(ctx):
    ts, cs = ctx.ts, ctx.cs
    rets = ctx.close / ts.delay(ctx.close, 1) - 1.0
    momentum = ts.delay(ctx.close, 21) / ts.delay(ctx.close, 252) - 1.0
    return cs.rank(momentum / (ts.std(rets, 63) + 1e-4))
