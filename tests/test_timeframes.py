"""Tests for :mod:`shunya.data.timeframes`."""

from __future__ import annotations

import pandas as pd
import pytest

from shunya.data.timeframes import (
    US_EQUITIES_SESSION_SECONDS,
    BarIndexPolicy,
    build_trading_calendar,
    normalize_history_index,
    timestamp_is_on_trading_grid,
    trading_time_distance,
)


def _one_bar(ts: str) -> pd.DataFrame:
    return pd.DataFrame(
        {"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [10.0]},
        index=pd.DatetimeIndex([pd.Timestamp(ts)]),
    )


def test_normalize_history_index_daily_default_ny() -> None:
    daily = normalize_history_index(_one_bar("2024-01-02 16:00:00+00:00"))
    assert daily.index[0] == pd.Timestamp("2024-01-02")
    assert daily.index.name == "Date"


def test_normalize_history_index_uses_policy_zone_date() -> None:
    # 03:00 UTC on Jan 3 is still Jan 2 in New York.
    out = normalize_history_index(_one_bar("2024-01-03 03:00:00+00:00"))
    assert out.index[0] == pd.Timestamp("2024-01-02")


def test_normalize_history_index_daily_anchor_utc_matches_prior_semantics() -> None:
    pol = BarIndexPolicy(timezone="UTC", daily_anchor="utc")
    daily = normalize_history_index(_one_bar("2024-01-03 03:00:00+00:00"), policy=pol)
    assert daily.index[0] == pd.Timestamp("2024-01-03")


def test_build_trading_calendar_daily_skips_weekends() -> None:
    cal = build_trading_calendar("2024-01-05", "2024-01-08", policy=BarIndexPolicy())
    assert list(cal) == [pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-08")]


def test_timestamp_is_on_trading_grid_daily() -> None:
    pol = BarIndexPolicy()
    assert timestamp_is_on_trading_grid("2024-01-02", policy=pol)
    assert not timestamp_is_on_trading_grid("2024-01-02 09:30:00", policy=pol)
    assert not timestamp_is_on_trading_grid("2024-01-06", policy=pol)


def test_trading_time_distance_ignores_weekend_wall_clock_gap() -> None:
    bars, seconds = trading_time_distance("2024-01-05", "2024-01-08", policy=BarIndexPolicy())
    assert bars == 1
    assert seconds == pytest.approx(US_EQUITIES_SESSION_SECONDS)
    bars_rev, seconds_rev = trading_time_distance("2024-01-08", "2024-01-05", policy=BarIndexPolicy())
    assert (bars_rev, seconds_rev) == (-1, pytest.approx(-US_EQUITIES_SESSION_SECONDS))


def test_trading_time_distance_rejects_off_grid() -> None:
    with pytest.raises(ValueError, match="not on trading grid"):
        trading_time_distance("2024-01-06", "2024-01-08")


def test_date_range_normalizes_and_rejects_reversed() -> None:
    from shunya.time.types import DateRange, to_session_date

    r = DateRange.of("2024-01-02 15:30", pd.Timestamp("2024-01-05"))
    assert (r.start, r.end) == (pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-05"))
    assert to_session_date("2024-01-02 09:30") == pd.Timestamp("2024-01-02")
    with pytest.raises(ValueError, match="after end"):
        DateRange.of("2024-01-05", "2024-01-02")
