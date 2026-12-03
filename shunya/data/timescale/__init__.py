"""Local TimescaleDB / Postgres persistence for OHLCV and fundamentals (optional dependency)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .alpaca_provider import TimescaleAlpacaProvider
    from .market_provider import TimescaleMarketDataProvider
    from .fundamental_provider import TimescaleDailyFundamentalDataProvider, TimescaleFundamentalDataProvider
    from .sec_facts_provider import SecCompanyfactsFundamentalProvider

__all__ = [
    "TimescaleAlpacaProvider",
    "TimescaleMarketDataProvider",
    "TimescaleFundamentalDataProvider",
    "TimescaleDailyFundamentalDataProvider",
    "SecCompanyfactsFundamentalProvider",
    "bar_spec_to_interval_key",
]


def __getattr__(name: str) -> Any:
    if name == "TimescaleAlpacaProvider":
        from .alpaca_provider import TimescaleAlpacaProvider

        return TimescaleAlpacaProvider
    if name == "TimescaleMarketDataProvider":
        from .market_provider import TimescaleMarketDataProvider

        return TimescaleMarketDataProvider
    if name == "TimescaleFundamentalDataProvider":
        from .fundamental_provider import TimescaleFundamentalDataProvider

        return TimescaleFundamentalDataProvider
    if name == "TimescaleDailyFundamentalDataProvider":
        from .fundamental_provider import TimescaleDailyFundamentalDataProvider

        return TimescaleDailyFundamentalDataProvider
    if name == "SecCompanyfactsFundamentalProvider":
        from .sec_facts_provider import SecCompanyfactsFundamentalProvider

        return SecCompanyfactsFundamentalProvider
    if name == "bar_spec_to_interval_key":
        from .intervals import bar_spec_to_interval_key

        return bar_spec_to_interval_key
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
