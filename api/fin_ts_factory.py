"""Construct :class:`~shunya.data.fints.finTs` from API ``FinTsRequest`` payloads."""
from __future__ import annotations

from shunya.data.fints import finTs
from shunya.data.market_data.fints_bridge import resolve_market_data_provider
from shunya.data.providers import MarketDataProvider

from shunya.schemas import FinTsRequest

from api.timescale_classifications import load_classifications_for_tickers


def build_fin_ts(req: FinTsRequest) -> finTs:
    """Build the panel; provider resolution raises ``FinTsConfigurationError`` on missing DSN / keys."""
    md: MarketDataProvider = resolve_market_data_provider(req)
    classifications = load_classifications_for_tickers(list(req.ticker_list)) if req.ticker_list else None

    kwargs: dict = {
        "start_date": req.start_date,
        "end_date": req.end_date,
        "ticker_list": req.ticker_list,
        "market_data": md,
        "classifications": classifications,
        "attach_fundamentals": req.attach_fundamentals,
        "attach_fundamentals_annual": req.attach_fundamentals_annual,
        "strict_provider_universe": req.strict_provider_universe,
        "strict_ohlcv": req.strict_ohlcv,
        "strict_empty": req.strict_empty,
        "feature_mode": req.feature_mode,
        "trading_axis_mode": req.trading_axis_mode,
        "strict_trading_grid": req.strict_trading_grid,
    }
    if req.require_history_bars is not None:
        kwargs["require_history_bars"] = req.require_history_bars
    if req.attach_fundamentals:
        from shunya.data.timescale.sec_facts_provider import SecCompanyfactsFundamentalProvider

        kwargs["fundamental_data"] = SecCompanyfactsFundamentalProvider()
    return finTs(**kwargs)
