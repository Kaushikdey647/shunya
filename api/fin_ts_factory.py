"""Construct :class:`~shunya.data.fints.finTs` from API ``FinTsRequest`` payloads."""
from __future__ import annotations

from shunya.data.fints import finTs
from shunya.data.market_data.fints_bridge import resolve_market_data_provider
from shunya.data.providers import MarketDataProvider
from shunya.data.timescale.sec_facts_provider import SecCompanyfactsFundamentalProvider

from shunya.schemas import FinTsRequest

from api.timescale_classifications import load_classifications_for_tickers


def build_fin_ts(req: FinTsRequest) -> finTs:
    """Build the panel; provider resolution raises ``FinTsConfigurationError`` on missing DSN / keys."""
    md: MarketDataProvider = resolve_market_data_provider(req.market_data_provider, req.ticker_list)
    classifications = load_classifications_for_tickers(list(req.ticker_list)) if req.ticker_list else None

    fundamental_data = SecCompanyfactsFundamentalProvider() if req.attach_fundamentals else None
    return finTs(req, md, classifications=classifications, fundamental_data=fundamental_data)
