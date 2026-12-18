"""Closed vocabularies shared by the library, schemas and HTTP API.

All are :class:`~enum.StrEnum`, so members compare equal to (and JSON-serialize as) their
string values; construct from untrusted input with ``Enum(value)``.
"""

from __future__ import annotations

from enum import StrEnum


class DecayMode(StrEnum):
    """How a signal is smoothed through time."""

    EMA = "ema"
    LINEAR = "linear"


class NanPolicy(StrEnum):
    """How non-finite raw scores are handled."""

    STRICT = "strict"
    ZERO_FILL = "zero_fill"


class TemporalMode(StrEnum):
    """Whether decay steps per bar or per elapsed trading time."""

    BAR_STEP = "bar_step"
    ELAPSED_TRADING_TIME = "elapsed_trading_time"


class Neutralization(StrEnum):
    """Cross-sectional neutralization applied after truncation."""

    NONE = "none"
    MARKET = "market"
    GROUP = "group"
    SECTOR = "sector"
    INDUSTRY = "industry"

    @property
    def is_grouped(self) -> bool:
        """True when weights are demeaned within groups rather than across the whole panel."""
        return self in (Neutralization.GROUP, Neutralization.SECTOR, Neutralization.INDUSTRY)


class BreachMode(StrEnum):
    """What a portfolio constraint does when it is violated."""

    RESCALE = "rescale"
    RAISE = "raise"
