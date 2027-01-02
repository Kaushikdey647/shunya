"""Unit tests for :func:`resolve_instrument_ohlcv_sync` (stored bars only; mocked provider and coverage)."""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import pandas as pd
import pytest

from api.services.instrument_ohlcv import (
    _dataframe_to_bars,
    resolve_instrument_ohlcv_sync,
)
from shunya.data.ohlcv_multindex import flatten_ohlcv_for_symbol as _flatten_ohlcv_for_symbol
from shunya.errors import ErrorCode, ShunyaError


def _daily_df(days: list[str]) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in days], name="Date")
    n = len(days)
    return pd.DataFrame(
        {
            "Open": [10.0 + i for i in range(n)],
            "High": [11.0 + i for i in range(n)],
            "Low": [9.0 + i for i in range(n)],
            "Close": [10.5 + i for i in range(n)],
            "Volume": [1e6] * n,
        },
        index=idx,
    )


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.setenv("DATABASE_URL", "postgresql://unused")
    prov = MagicMock()
    monkeypatch.setattr("api.services.instrument_ohlcv.TimescaleAlpacaProvider", lambda **kw: prov)
    return prov


def test_complete_coverage_reads_timescale(stored: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.coverage.coverage_gaps", lambda *a: {})
    stored.download.return_value = _daily_df(["2024-01-02", "2024-01-03"])
    out = resolve_instrument_ohlcv_sync("ZZZ", "1d", "1mo")
    assert out.provenance is not None and out.provenance.read_path == "timescale"
    assert out.provenance.upstream_source_id == "alpaca_sip"
    assert [b.close for b in out.bars] == [10.5, 11.5]


def test_gaps_raise_data_incomplete_without_reading(stored: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    gaps = {"ZZZ": [(date(2024, 1, 2), date(2024, 1, 31))]}
    monkeypatch.setattr("api.coverage.coverage_gaps", lambda *a: gaps)
    with pytest.raises(ShunyaError) as ei:
        resolve_instrument_ohlcv_sync("ZZZ", "1d", "1mo")
    assert ei.value.code == ErrorCode.DATA_INCOMPLETE and ei.value.http_status == 409
    assert ei.value.context == {
        "dataset": "daily",
        "tickers": ["ZZZ"],
        "start": "2024-01-02",
        "end": "2024-01-31",
        "missing": {"ZZZ": [["2024-01-02", "2024-01-31"]]},
    }
    stored.download.assert_not_called()


def test_max_period_is_clamped_to_sip_history(stored: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list = []
    monkeypatch.setattr("api.coverage.coverage_gaps", lambda t, s, e, d: (seen.append(s), {})[1])
    stored.download.return_value = pd.DataFrame()
    resolve_instrument_ohlcv_sync("ZZZ", "1mo", "max")
    assert seen == [date(2016, 1, 1)]


def test_weekly_aggregates_daily_bars(stored: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.coverage.coverage_gaps", lambda *a: {})
    # Thu, Fri, then Mon of the next week.
    stored.download.return_value = _daily_df(["2024-01-04", "2024-01-05", "2024-01-08"])
    out = resolve_instrument_ohlcv_sync("ZZZ", "1wk", "1mo")
    assert len(out.bars) == 2
    first = out.bars[0]
    assert first.time.startswith("2024-01-04")
    assert (first.open, first.high, first.low, first.close, first.volume) == (10.0, 12.0, 9.0, 11.5, 2e6)


def test_price_first_multiindex_flattens_to_bars() -> None:
    """MultiIndex (Field, Ticker) frames flatten to bars."""
    idx = pd.DatetimeIndex([pd.Timestamp("2024-01-02", tz="UTC")])
    cols = pd.MultiIndex.from_tuples(
        [
            ("Open", "AAA"),
            ("High", "AAA"),
            ("Low", "AAA"),
            ("Close", "AAA"),
            ("Volume", "AAA"),
        ],
        names=["Price", "Ticker"],
    )
    raw = pd.DataFrame([[1.0, 2.0, 0.5, 1.5, 100.0]], index=idx, columns=cols)
    flat = _flatten_ohlcv_for_symbol(raw, "AAA")
    assert flat is not None
    bars = _dataframe_to_bars(flat, max_rows=5000)
    assert len(bars) == 1
    assert bars[0].close == 1.5
