"""Construct :class:`~shunya.data.fints.finTs` from API ``FinTsRequest`` payloads."""
from __future__ import annotations

import os

from shunya.data.fints import finTs
from shunya.data.market_data.fints_bridge import resolve_market_data_provider
from shunya.data.providers import MarketDataProvider

from shunya.schemas import FinTsRequest, bar_spec_model_to_bar_spec

from shunya.errors import ErrorCode, FinTsConfigurationError
from api.timescale_classifications import load_classifications_for_tickers


def build_fin_ts(req: FinTsRequest) -> finTs:
    """Raise ``FinTsConfigurationError`` when Timescale or fundamentals DSN requirements are unmet."""
    bar_spec = bar_spec_model_to_bar_spec(req.bar_spec)
    md: MarketDataProvider = resolve_market_data_provider(req)
    classifications = load_classifications_for_tickers(list(req.ticker_list)) if req.ticker_list else None

    if req.attach_fundamentals_daily and not (
        os.environ.get("DATABASE_URL") or os.environ.get("SHUNYA_DATABASE_URL")
    ):
        raise FinTsConfigurationError(
            "attach_fundamentals_daily requires DATABASE_URL or SHUNYA_DATABASE_URL.",
            code=ErrorCode.FIN_TS_FUNDAMENTALS_DSN_REQUIRED,
            status_code=503,
        )

    kwargs: dict = {
        "start_date": req.start_date,
        "end_date": req.end_date,
        "ticker_list": req.ticker_list,
        "market_data": md,
        "classifications": classifications,
        "attach_fundamentals": req.attach_fundamentals,
        "attach_fundamentals_annual": req.attach_fundamentals_annual,
        "attach_fundamentals_daily": req.attach_fundamentals_daily,
        "bar_spec": bar_spec,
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
        from shunya.data.timescale.alpaca_provider import TimescaleAlpacaProvider

        if isinstance(md, TimescaleAlpacaProvider):
            from shunya.data.timescale.fundamental_provider import TimescaleFundamentalDataProvider

            kwargs["fundamental_data"] = TimescaleFundamentalDataProvider()
    return finTs(**kwargs)
