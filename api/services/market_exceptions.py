"""Errors raised by market data services when a live/upstream request cannot be satisfied."""


class MarketProviderError(Exception):
    """Upstream market data failed or returned unusable data."""
