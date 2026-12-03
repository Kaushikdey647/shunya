"""Unit tests for :func:`resolve_instrument_ohlcv_sync` branches (mocked providers)."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from api.services.instrument_ohlcv import (
    _dataframe_to_bars,
    resolve_instrument_ohlcv_sync,
)
from shunya.data.ohlcv_multindex import flatten_ohlcv_for_symbol as _flatten_ohlcv_for_symbol


def _sample_ohlcv_df() -> pd.DataFrame:
    idx = pd.DatetimeIndex(
        [pd.Timestamp("2024-01-02", tz="America/New_York"), pd.Timestamp("2024-01-03", tz="America/New_York")],
        name="Date",
    )
    return pd.DataFrame(
        {
            "Open": [10.0, 11.0],
            "High": [11.0, 12.0],
            "Low": [9.0, 10.0],
            "Close": [10.5, 11.5],
            "Volume": [1e6, 1e6],
        },
        index=idx,
    )


@pytest.fixture
def no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SHUNYA_DATABASE_URL", raising=False)


@pytest.fixture
def alpaca_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APCA_API_KEY_ID", "k")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setenv("SHUNYA_ALPACA_BAR_FEED", "sip")


def test_case3_no_database_uses_alpaca(
    no_database: None, alpaca_keys: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = _sample_ohlcv_df()

    mock_prov = MagicMock()
    mock_prov.download.return_value = df
    monkeypatch.setattr(
        "shunya.data.market_router.AlpacaHistoricalMarketDataProvider",
        lambda **kwargs: mock_prov,
    )

    out = resolve_instrument_ohlcv_sync("ZZZ", "1d", "1mo")
    assert out.response.provenance is not None
    assert out.response.provenance.read_path == "live_fetch"
    assert out.response.provenance.upstream_source_id.startswith("alpaca")
    assert out.response.storage_skipped is True
    assert len(out.response.bars) == 2
    assert out.pending_deferred_writeback is None


def test_case1_timescale_complete(monkeypatch: pytest.MonkeyPatch, alpaca_keys: None) -> None:
    """Force DSN present and Timescale path returning valid coverage."""
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:59999/nope")

    df = _sample_ohlcv_df()

    inner = MagicMock()
    inner.execute = MagicMock()
    outer = MagicMock()
    outer.__enter__.return_value = inner
    outer.__exit__.return_value = None
    monkeypatch.setattr("psycopg.connect", MagicMock(return_value=outer))

    ts_prov = MagicMock()
    ts_prov.download.return_value = df
    monkeypatch.setattr(
        "shunya.data.timescale.market_provider.TimescaleMarketDataProvider",
        lambda dsn=None, source="alpaca_sip": ts_prov,
    )

    monkeypatch.setattr(
        "shunya.data.market_router.validate_core_ohlcv_coverage",
        lambda *a, **k: None,
    )

    monkeypatch.setattr(
        "shunya.data.market_router.fetch_ohlcv_manifest_last_refresh_sync",
        lambda *a, **k: datetime.now(timezone.utc),
    )

    mock_live = MagicMock()
    monkeypatch.setattr(
        "shunya.data.market_router.AlpacaHistoricalMarketDataProvider",
        lambda **kwargs: mock_live,
    )

    out = resolve_instrument_ohlcv_sync("ZZZ", "1d", "1mo")
    assert out.response.provenance is not None
    assert out.response.provenance.read_path == "timescale"
    assert len(out.response.bars) == 2
    mock_live.download.assert_not_called()


def test_case2_timescale_incomplete_triggers_alpaca_writeback(
    monkeypatch: pytest.MonkeyPatch,
    alpaca_keys: None,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:59999/nope")

    df_ok = _sample_ohlcv_df()
    df_incomplete = df_ok.iloc[:1]

    inner = MagicMock()
    inner.execute = MagicMock()
    outer = MagicMock()
    outer.__enter__.return_value = inner
    outer.__exit__.return_value = None
    monkeypatch.setattr("psycopg.connect", MagicMock(return_value=outer))

    ts_prov = MagicMock()
    ts_prov.download.return_value = df_incomplete
    monkeypatch.setattr(
        "shunya.data.timescale.market_provider.TimescaleMarketDataProvider",
        lambda dsn=None, source="alpaca_sip": ts_prov,
    )

    def _manifest_now(*_a: object, **_k: object) -> datetime:
        return datetime.now(timezone.utc)

    monkeypatch.setattr(
        "shunya.data.market_router.fetch_ohlcv_manifest_last_refresh_sync",
        _manifest_now,
    )
    monkeypatch.setattr(
        "shunya.data.timescale.market_cache_lib.fetch_ohlcv_manifest_last_refresh_sync",
        _manifest_now,
    )

    def _validate_incomplete(*_a: object, **_k: object) -> None:
        raise ValueError("incomplete")

    monkeypatch.setattr(
        "shunya.data.market_router.validate_core_ohlcv_coverage",
        _validate_incomplete,
    )

    mock_live = MagicMock()
    mock_live.download.return_value = df_ok
    monkeypatch.setattr(
        "shunya.data.market_router.AlpacaHistoricalMarketDataProvider",
        lambda **kwargs: mock_live,
    )

    with patch("api.services.instrument_ohlcv.replace_ohlcv_range_sync") as wr:
        wr.return_value = (1, 2)
        out = resolve_instrument_ohlcv_sync("ZZZ", "1d", "1mo", defer_storage=False)
    assert out.response.provenance is not None
    assert out.response.provenance.read_path == "live_fetch"
    assert out.response.provenance.upstream_source_id.startswith("alpaca")
    assert out.response.storage_status == "ok"
    assert len(out.response.bars) == 2
    wr.assert_called_once()
    assert out.pending_deferred_writeback is None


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
