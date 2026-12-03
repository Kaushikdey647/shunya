"""Local TimescaleDB / Postgres persistence for Alpaca bars and SEC fundamentals (optional dependency)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .alpaca_provider import TimescaleAlpacaProvider
    from .sec_facts_provider import SecCompanyfactsFundamentalProvider

__all__ = [
    "TimescaleAlpacaProvider",
    "SecCompanyfactsFundamentalProvider",
]


def __getattr__(name: str) -> Any:
    if name == "TimescaleAlpacaProvider":
        from .alpaca_provider import TimescaleAlpacaProvider

        return TimescaleAlpacaProvider
    if name == "SecCompanyfactsFundamentalProvider":
        from .sec_facts_provider import SecCompanyfactsFundamentalProvider

        return SecCompanyfactsFundamentalProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
