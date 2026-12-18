"""Pure route resolution: eligibility + MarketRouteDecision (no IO)."""

from __future__ import annotations

from shunya.data.market_data.constants import STORED_OHLCV_DEFAULT_UPSTREAM_ID
from shunya.data.market_data.context import MarketDataRouteContext
from shunya.data.market_data.decision import MarketRouteDecision
from shunya.data.market_data.errors import (
    MARKET_ROUTE_NO_CREDENTIALS,
    MARKET_ROUTE_UNKNOWN_UPSTREAM,
    MARKET_ROUTE_UNSUPPORTED_MODE,
    MarketRouteError,
)
from shunya.data.market_data.registry import capability_for
from shunya.data.market_data.settings import market_data_settings
from shunya.data.market_data.types import RouteMode, is_upstream_source_id
from shunya.integration.alpaca_settings import try_load_alpaca_settings_from_env


def alpaca_market_keys_available() -> bool:
    """Return whether Alpaca API keys load successfully from the environment."""
    return try_load_alpaca_settings_from_env() is not None


def _require_alpaca_keys(*, rule_id: str) -> None:
    """Raise :class:`MarketRouteError` when Alpaca keys are missing."""
    if not alpaca_market_keys_available():
        raise MarketRouteError(
            MARKET_ROUTE_NO_CREDENTIALS,
            "Market data routing requires credentials that are not configured.",
            rule_id=rule_id,
        )


def resolve_market_route(ctx: MarketDataRouteContext, mode: RouteMode) -> MarketRouteDecision:
    """
    Decide upstream order and Timescale cache policy.

    ``mode``:
    - ``\"auto\"`` | ``\"best_effort\"`` — registry + env
    - any :func:`is_upstream_source_id` value — deterministic upstream (may still use Timescale when policy allows)
    """
    keys = alpaca_market_keys_available()
    alpaca_upstream = market_data_settings().live_upstream_id
    stored = STORED_OHLCV_DEFAULT_UPSTREAM_ID

    if mode == "auto":
        # Prefer stored Alpaca bars, then live Alpaca when keys exist.
        live_fallback = (alpaca_upstream,) if keys else ()
        return MarketRouteDecision(
            primary_upstream=stored,
            fallbacks=live_fallback,  # type: ignore[arg-type]
            cache_policy="prefer_timescale",
            timescale_upstream_attempts=(stored, alpaca_upstream) if keys else (stored,),
            rule_id="auto_daily_alpaca",
            reason="daily auto prefers cached Alpaca upstream then live Alpaca",
        )

    if mode == "best_effort":
        return MarketRouteDecision(
            primary_upstream=stored,
            fallbacks=(alpaca_upstream,) if keys else (),
            cache_policy="prefer_timescale",
            timescale_upstream_attempts=(stored,),
            rule_id="best_effort_daily",
            reason="daily best effort prefers stored Alpaca bars",
        )

    if mode == "timescale":
        return MarketRouteDecision(
            primary_upstream=stored,
            fallbacks=(),
            cache_policy="prefer_timescale",
            timescale_upstream_attempts=(stored,),
            rule_id="explicit_timescale",
            reason="FinTs timescale provider reads stored Alpaca OHLCV",
        )

    if not isinstance(mode, str):
        raise MarketRouteError(
            MARKET_ROUTE_UNSUPPORTED_MODE,
            "Unsupported market route mode.",
            rule_id="unsupported_mode_type",
        )

    if not is_upstream_source_id(mode):
        raise MarketRouteError(
            MARKET_ROUTE_UNKNOWN_UPSTREAM,
            "Unsupported market data source.",
            rule_id="unknown_upstream",
        )

    cap = capability_for(mode)
    if cap is None:
        raise MarketRouteError(
            MARKET_ROUTE_UNKNOWN_UPSTREAM,
            "Unsupported market data source.",
            rule_id="unknown_upstream_capability",
        )

    if cap.requires_alpaca_keys:
        _require_alpaca_keys(rule_id="explicit_alpaca_requires_keys")

    return MarketRouteDecision(
        primary_upstream=mode,  # type: ignore[arg-type]
        fallbacks=(),
        cache_policy="prefer_timescale",
        timescale_upstream_attempts=(mode,),
        rule_id="explicit_upstream",
        reason=f"explicit upstream {mode}",
    )
