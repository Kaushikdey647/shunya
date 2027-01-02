"""One line that says what the algorithm does. The web app shows it.

Copy this file to a new name in this folder. The file name becomes the algorithm's name. Files that start with
"_", like this one, are ignored. Settings left out keep the defaults shown here.
"""

# How scores become a portfolio.
CONFIG = {
    "execution_mode": "open",  # "open": trade the next opening auction; "close": the same day's closing auction
    "long_only": True,  # True only buys; False also sells short. Always set it: left out it means False
    "neutralization": "market",  # or "none", "sector", "industry"
    "decay": 0.0,  # 0 to 1: how much of yesterday's position to keep; higher means less trading
    "signal_delay": 0,  # extra days to wait before using a score
    "truncation": 0.0,  # cut extreme scores: 0.05 limits the top and bottom 5%
    "max_single_weight": None,  # 0.05 holds at most 5% in one stock
    "nan_policy": "strict",  # "zero_fill": treat missing scores (new listings, warm-up) as no position
}

# What the Run button does. Set exactly one of "index", "universe" (a saved universe's name) and "tickers".
BACKTEST = {
    "index": "SP100",
    "benchmark": "SPY",  # leave out to compare with the members, weighted by market value
    "include_test_period": False,  # True also shows 2025 onward; keep it hidden while you tune
    "skip_missing": True,  # drop members without price data
    "finbt": {"cash": 100_000.0},  # also "whole_shares", "costs" and "constraints"
}


def alpha(ctx):
    """Return one score per day and stock; higher means buy more."""
    ts, cs = ctx.ts, ctx.cs
    month = ctx.close / ts.delay(ctx.close, 21) - 1.0
    return cs.rank(month)
