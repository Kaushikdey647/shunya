"""The features a model can be trained on. Each uses past data only and is comparable between stocks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
import pandas as pd

from shunya.algorithm.alpha_context import AlphaContext, AlphaSeries

Compute = Callable[[AlphaContext], AlphaSeries]


@dataclass(frozen=True)
class Feature:
    """One input of a model; ``filings`` marks those that need company filings."""

    label: str
    group: str
    compute: Compute

    @property
    def filings(self) -> bool:
        """Whether the panel must be loaded with SEC filings."""
        return self.group == "Filings"


def _return(days: int, skip: int = 0) -> Compute:
    """Return over ``days`` sessions that ended ``skip`` sessions ago."""
    return lambda ctx: ctx.ts.delay(ctx.close, skip) / ctx.ts.delay(ctx.close, days + skip) - 1.0


def _daily(ctx: AlphaContext) -> AlphaSeries:
    return ctx.close / ctx.ts.delay(ctx.close, 1) - 1.0


def _against_market(ctx: AlphaContext, retval: str) -> AlphaSeries:
    """Regression of each stock on the average stock over the last year: ``b`` is beta, ``error`` the rest."""
    daily = _daily(ctx)
    inside = daily.data if ctx.members is None else jnp.where(ctx.members, daily.data, jnp.nan)
    market = jnp.broadcast_to(jnp.nanmean(inside, axis=1, keepdims=True), daily.shape)
    return ctx.ts.regression(daily, market, 252, retval=retval)


def _volatility(days: int) -> Compute:
    return lambda ctx: ctx.ts.std(_daily(ctx), days)


def _highest(x: AlphaSeries, days: int) -> AlphaSeries:
    frame = pd.DataFrame(np.asarray(x.data))
    return AlphaSeries(jnp.asarray(frame.rolling(days, min_periods=days * 4 // 5).max().to_numpy(dtype=np.float32)))


def _residual_momentum(ctx: AlphaContext) -> AlphaSeries:
    own = _against_market(ctx, "error")
    return ctx.ts.delay(ctx.ts.mean(own, 231) / (ctx.ts.std(own, 231) + 1e-4), 21)


def _overnight(ctx: AlphaContext) -> AlphaSeries:
    return ctx.ts.mean(ctx.open / ctx.ts.delay(ctx.close, 1) - ctx.close / ctx.open, 63)


def _year(ctx: AlphaContext, field: str) -> AlphaSeries:
    """Sum of a quarterly value over the last four quarters."""
    x = ctx.feature(field)
    return x + ctx.ts.delay(x, 63) + ctx.ts.delay(x, 126) + ctx.ts.delay(x, 189)


def _growth(field: str) -> Compute:
    return lambda ctx: ctx.feature(field) / ctx.ts.delay(ctx.feature(field), 252) - 1.0


def _company_value(ctx: AlphaContext) -> AlphaSeries:
    return ctx.feature("Shares_Outstanding") * ctx.raw_close


def _earnings_growth(ctx: AlphaContext) -> AlphaSeries:
    profit = ctx.feature("Net_Income")
    return (profit - ctx.ts.delay(profit, 252)) / ctx.feature("Total_Assets")


FEATURES: dict[str, Feature] = {
    "return_1": Feature("Return, 1 day", "Returns", _return(1)),
    "return_5": Feature("Return, 1 week", "Returns", _return(5)),
    "return_21": Feature("Return, 1 month", "Returns", _return(21)),
    "return_63": Feature("Return, 3 months", "Returns", _return(63)),
    "return_126": Feature("Return, 6 months", "Returns", _return(126)),
    "momentum": Feature("Return, 12 months without the last", "Returns", _return(231, 21)),
    "residual_momentum": Feature("Momentum beyond the market", "Returns", _residual_momentum),
    "same_month": Feature("Return in this month last year", "Returns", _return(21, 231)),
    "near_high": Feature("Price against its 1-year high", "Returns", lambda ctx: ctx.close / _highest(ctx.close, 252)),
    "overnight": Feature("Overnight minus daytime return, 3 months", "Returns", _overnight),
    "volatility_21": Feature("Volatility, 1 month", "Risk", _volatility(21)),
    "volatility_126": Feature("Volatility, 6 months", "Risk", _volatility(126)),
    "beta": Feature("Beta to the average stock", "Risk", lambda ctx: _against_market(ctx, "b")),
    "own_volatility": Feature(
        "Volatility beyond the market, 3 months", "Risk", lambda ctx: ctx.ts.std(_against_market(ctx, "error"), 63)
    ),
    "best_day": Feature("Best day of the last month", "Risk", lambda ctx: _highest(_daily(ctx), 21)),
    "volume_trend": Feature(
        "Volume, 1 week against 3 months", "Volume", lambda ctx: ctx.ts.mean(ctx.volume, 5) / ctx.ts.mean(ctx.volume, 63)
    ),
    "trades_trend": Feature(
        "Number of trades, 1 week against 3 months",
        "Volume",
        lambda ctx: ctx.ts.mean(ctx.trade_count, 5) / ctx.ts.mean(ctx.trade_count, 63),
    ),
    "profitability": Feature(
        "Profit to assets", "Filings", lambda ctx: _year(ctx, "Net_Income") / ctx.feature("Total_Assets")
    ),
    "cash_flow": Feature(
        "Operating cash flow to assets",
        "Filings",
        lambda ctx: _year(ctx, "Operating_Cash_Flow") / ctx.feature("Total_Assets"),
    ),
    "earnings_growth": Feature("Change in profit to assets", "Filings", _earnings_growth),
    "sales_growth": Feature("Sales growth, 1 year", "Filings", _growth("Revenue")),
    "asset_growth": Feature("Asset growth, 1 year", "Filings", _growth("Total_Assets")),
    "earnings_yield": Feature(
        "Profit to company value", "Filings", lambda ctx: _year(ctx, "Net_Income") / _company_value(ctx)
    ),
    "size": Feature("Company value", "Filings", _company_value),
}
