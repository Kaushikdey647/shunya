"""80% US stocks (SPY) and 20% gold, all of it smaller when the portfolio is volatile. The rest stays in cash."""

import jax.numpy as jnp

CONFIG = {
    "execution_mode": "open",
    "long_only": True,
    "neutralization": "none",
    "exposure": "signal",
    "target_volatility": 0.12,  # a year, for stocks and gold together
    "volatility_days": 21,
    "nan_policy": "zero_fill",
}

BACKTEST = {"tickers": ["SPY", "GLD"], "benchmark": "SPY"}

SHARES = {"SPY": 0.80, "GLD": 0.20}


def alpha(ctx):
    weights = jnp.zeros(ctx.close.shape)
    for ticker, share in SHARES.items():
        weights = weights.at[:, ctx.column(ticker)].set(share)
    return weights
