"""Market-data environment settings, parsed once per process."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import TypeVar

from alpaca.data.enums import Adjustment, DataFeed

from shunya.enums import Feed

_E = TypeVar("_E", bound=Enum)

LIVE_FEEDS = (DataFeed.SIP, DataFeed.IEX, DataFeed.DELAYED_SIP)


def _env_choice[E: Enum](name: str, default: str, choices: tuple[_E, ...]) -> _E:
    """Member of ``choices`` whose value matches env ``name`` (case-insensitive), else ``ValueError``."""
    raw = (os.environ.get(name) or default).strip().lower()
    for c in choices:
        if c.value == raw:
            return c
    raise ValueError(f"{name} must be one of {[c.value for c in choices]}, got {raw!r}")


@dataclass(frozen=True)
class MarketDataSettings:
    """
    - ``live_feed`` (``SHUNYA_ALPACA_BAR_FEED``): feed for Alpaca REST bar fetches. SIP matches
      the stored bars backtests read; daily bars are fetched after the close, past the free
      plan's 15-minute SIP delay.
    - ``adjustment`` (``SHUNYA_ALPACA_BAR_ADJUSTMENT``): Alpaca's API default is ``raw``, where a
      4:1 split reads as a -75% bar. Adjustments anchor at the latest bar, so the last close stays
      the tradable price.
    - ``stored_feed`` (``SHUNYA_STORED_BAR_FEED``): ``alpaca_bars_daily.feed`` that Timescale-backed
      FinTs, backtests and dashboards read.
    """

    live_feed: DataFeed = DataFeed.SIP
    adjustment: Adjustment = Adjustment.ALL
    stored_feed: Feed = Feed.SIP

    @property
    def live_upstream_id(self) -> str:
        """Routing upstream id of ``live_feed`` (``alpaca_sip`` / ``alpaca_iex`` / ``alpaca_delayed_sip``)."""
        return f"alpaca_{self.live_feed.value}"

    @classmethod
    def from_env(cls) -> MarketDataSettings:
        """Parse the environment; raise ``ValueError`` naming the bad variable."""
        return cls(
            live_feed=_env_choice("SHUNYA_ALPACA_BAR_FEED", "sip", LIVE_FEEDS),
            adjustment=_env_choice("SHUNYA_ALPACA_BAR_ADJUSTMENT", "all", tuple(Adjustment)),
            stored_feed=_env_choice("SHUNYA_STORED_BAR_FEED", "sip", tuple(Feed)),
        )


@lru_cache(maxsize=1)
def market_data_settings() -> MarketDataSettings:
    """Process-wide :class:`MarketDataSettings`; call ``market_data_settings.cache_clear()`` after changing env."""
    return MarketDataSettings.from_env()
