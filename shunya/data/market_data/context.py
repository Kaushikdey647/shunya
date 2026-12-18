"""Immutable routing context (eligibility derives from mode + env, not user flags)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MarketDataRouteContext:
    """Inputs to :func:`~shunya.data.market_data.resolve.resolve_market_route`."""

    symbols: tuple[str, ...]
    dataset: str = "ohlcv"
