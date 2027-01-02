"""Map a FinTS market-data mode to :func:`resolve_market_route` + provider construction."""

from __future__ import annotations

from collections.abc import Sequence

from shunya.data.market_data.context import MarketDataRouteContext
from shunya.data.market_data.errors import (
    MARKET_ROUTE_NO_CREDENTIALS,
    MarketRouteError,
)
from shunya.data.market_data.resolve import resolve_market_route
from shunya.data.market_data.settings import market_data_settings
from shunya.data.providers import AlpacaHistoricalMarketDataProvider, MarketDataProvider
from shunya.enums import ExecutionMode
from shunya.errors import ErrorCode, FinTsConfigurationError


def _fints_route_context(tickers: Sequence[str]) -> MarketDataRouteContext:
    """Build a :class:`MarketDataRouteContext` for ``tickers``."""
    syms = tuple(str(t).strip() for t in tickers if str(t).strip())
    return MarketDataRouteContext(symbols=syms)


def _route_mode_for_fints(provider: str) -> str:
    """Map FinTS ``alpaca`` provider to the env-configured Alpaca bar upstream id."""
    p = str(provider).strip().lower()
    if p == "alpaca":
        return market_data_settings().live_upstream_id
    return p


def resolve_market_data_provider(
    mode: str, tickers: Sequence[str], execution_mode: ExecutionMode = ExecutionMode.OPEN
) -> MarketDataProvider:
    """
    Same eligibility as HTTP OHLCV routing (:func:`resolve_market_route`), then pick the
    primary :class:`~shunya.data.providers.MarketDataProvider` (v1: no manifest TTL / writeback).
    """
    mode_in = str(mode).strip().lower()
    ctx = _fints_route_context(tickers)
    route_mode = _route_mode_for_fints(mode_in)

    try:
        resolve_market_route(ctx, route_mode)
    except MarketRouteError as exc:
        if exc.code == MARKET_ROUTE_NO_CREDENTIALS:
            raise FinTsConfigurationError(
                "market_data_provider=alpaca requires configured Alpaca API keys.",
                code=ErrorCode.FIN_TS_ALPACA_KEYS_REQUIRED,
                status_code=503,
            ) from exc
        raise FinTsConfigurationError(
            exc.message,
            code=str(exc.code),
            status_code=503,
        ) from exc

    if mode_in == "alpaca":
        return AlpacaHistoricalMarketDataProvider()

    # auto / timescale / best_effort: stored Alpaca bars (DB only, no network).
    try:
        from shunya.data.timescale.alpaca_provider import TimescaleAlpacaProvider
    except ImportError as exc:
        raise FinTsConfigurationError(
            "Timescale provider requires: pip install 'shunya-py[timescale]'",
            code=ErrorCode.FIN_TS_TIMESCALE_DEPENDENCY,
            status_code=503,
        ) from exc
    try:
        return TimescaleAlpacaProvider(execution_mode=execution_mode)
    except RuntimeError as exc:
        raise FinTsConfigurationError(
            "Timescale provider requires DATABASE_URL or SHUNYA_DATABASE_URL.",
            code=ErrorCode.FIN_TS_TIMESCALE_DSN_REQUIRED,
            status_code=503,
        ) from exc
