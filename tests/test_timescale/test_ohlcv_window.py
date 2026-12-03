"""Unit tests for instrument OHLCV window mapping."""

from __future__ import annotations

import pandas as pd
import pytest

from shunya.data.timeframes import BarUnit
from shunya.data.timescale.ohlcv_window import period_to_utc_bounds, interval_key_to_bar_spec


def test_interval_key_to_bar_spec() -> None:
    assert interval_key_to_bar_spec("1d").unit == BarUnit.DAYS
    assert interval_key_to_bar_spec("60m").step == 60
    assert interval_key_to_bar_spec("1h").unit == BarUnit.HOURS


def test_interval_key_unknown() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        interval_key_to_bar_spec("2h")


def test_period_to_utc_bounds_ytd_anchor() -> None:
    anchor = pd.Timestamp("2024-06-15", tz="UTC")
    start, end_excl = period_to_utc_bounds("ytd", anchor=anchor)
    assert start == pd.Timestamp("2024-01-01", tz="UTC")
    assert end_excl == pd.Timestamp("2024-06-16", tz="UTC")
