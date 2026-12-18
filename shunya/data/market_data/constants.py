"""Stored Alpaca bar feed (``alpaca_bars_daily.feed``) and its mapping from routing upstream ids."""

from __future__ import annotations

import os
from typing import Final, Literal

from shunya.enums import Feed

STORED_OHLCV_DEFAULT_UPSTREAM_ID: Final[Literal["alpaca_sip"]] = "alpaca_sip"


def stored_bar_feed() -> Feed:
    """``alpaca_bars_daily.feed`` that Timescale-backed finTs / backtests / dashboards read.

    ``SHUNYA_STORED_BAR_FEED`` (default ``sip``; ``iex`` only if that is what was ingested).
    """
    raw = (os.environ.get("SHUNYA_STORED_BAR_FEED") or Feed.SIP).strip().lower()
    try:
        return Feed(raw)
    except ValueError:
        raise ValueError(f"SHUNYA_STORED_BAR_FEED must be one of {[f.value for f in Feed]}, got {raw!r}") from None
