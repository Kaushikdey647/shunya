"""Pure route resolution: eligibility + MarketRouteDecision (no IO)."""

from __future__ import annotations

import os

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
from shunya.data.market_data.types import RouteMode, is_upstream_source_id
from shunya.data.timeframes import bar_spec_is_intraday
from shunya.integration.alpaca_settings import try_load_alpaca_settings_from_env


def env_demo_relaxed() -> bool:
    """True when ``SHUNYA_MARKET_DATA_DEMO_RELAXED`` is set to a truthy value."""
    raw = os.environ.get("SHUNYA_MARKET_DATA_DEMO_RELAXED", "")
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def env_alpaca_bar_upstream_id() -> str:
    """Resolve ``SHUNYA_ALPACA_BAR_FEED`` to ``alpaca_iex`` (default), ``alpaca_sip``, or delayed SIP."""
    raw = (os.environ.get("SHUNYA_ALPACA_BAR_FEED") or "iex").strip().lower()
    if raw == "sip":
        return "alpaca_sip"
    if raw in ("delayed_sip", "delayed-sip"):
        return "alpaca_delayed_sip"
    return "alpaca_iex"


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
    intraday = bar_spec_is_intraday(ctx.bar_spec)
    keys = alpaca_market_keys_available()
    alpaca_upstream = env_alpaca_bar_upstream_id()
    stored = STORED_OHLCV_DEFAULT_UPSTREAM_ID

    if mode == "auto":
        if intraday:
            if keys:
                return MarketRouteDecision(
                    primary_upstream=alpaca_upstream,  # type: ignore[arg-type]
                    fallbacks=(),
                    cache_policy="prefer_timescale",
                    timescale_upstream_attempts=(alpaca_upstream,),
                    rule_id="auto_intraday_alpaca",
                    reason="intraday auto routes to Alpaca when keys are present",
                )
            _require_alpaca_keys(rule_id="auto_intraday_no_keys")
        # Daily: prefer stored Alpaca bars, then live Alpaca when keys exist.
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
        if intraday:
            if not keys:
                _require_alpaca_keys(rule_id="best_effort_intraday_empty")
            return MarketRouteDecision(
                primary_upstream=alpaca_upstream,  # type: ignore[arg-type]
                fallbacks=(),
                cache_policy="prefer_timescale",
                timescale_upstream_attempts=(alpaca_upstream,),
                rule_id="best_effort_intraday_chain",
                reason="best_effort intraday uses Alpaca only",
            )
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
