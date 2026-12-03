"""Stored Alpaca bar feed (``alpaca_bars_daily.feed``) and its mapping from routing upstream ids."""

from __future__ import annotations

import os
from typing import Final, Literal

STORED_OHLCV_DEFAULT_UPSTREAM_ID: Final[Literal["alpaca_sip"]] = "alpaca_sip"

_STORED_FEEDS: Final[tuple[str, ...]] = ("sip", "iex")


def stored_bar_feed() -> str:
    """``alpaca_bars_daily.feed`` that Timescale-backed finTs / backtests / dashboards read.

    ``SHUNYA_STORED_BAR_FEED`` (default ``sip``; ``iex`` only if that is what was ingested).
    """
    raw = (os.environ.get("SHUNYA_STORED_BAR_FEED") or "sip").strip().lower()
    if raw not in _STORED_FEEDS:
        raise ValueError(f"SHUNYA_STORED_BAR_FEED must be one of {_STORED_FEEDS}, got {raw!r}")
    return raw


def upstream_to_feed(upstream: str) -> str:
    """Routing upstream id (``alpaca_sip`` / ``alpaca_iex`` / ``alpaca_delayed_sip``) → stored feed."""
    return "iex" if upstream == "alpaca_iex" else "sip"
