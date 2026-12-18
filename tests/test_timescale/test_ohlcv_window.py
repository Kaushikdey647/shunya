"""Unit tests for instrument OHLCV window mapping."""

from __future__ import annotations

import pandas as pd
import pytest

from shunya.data.timescale.ohlcv_window import period_to_utc_bounds


def test_period_to_utc_bounds_ytd_anchor() -> None:
    anchor = pd.Timestamp("2024-06-15", tz="UTC")
    start, end_excl = period_to_utc_bounds("ytd", anchor=anchor)
    assert start == pd.Timestamp("2024-01-01", tz="UTC")
    assert end_excl == pd.Timestamp("2024-06-16", tz="UTC")
