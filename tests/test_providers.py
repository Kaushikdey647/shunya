from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd
import pytest

from shunya.data.market_data.settings import market_data_settings
from shunya.data.providers import AlpacaHistoricalMarketDataProvider


@dataclass
class _Bar:
    open: float
    high: float
    low: float
    close: float
    volume: float
    timestamp: pd.Timestamp
    vwap: float | None = None
    trade_count: int | None = None


class _BarSet:
    def __init__(self, data):
        self.data = data


class _ClientWithData:
    def __init__(self, data):
        self._data = data

    def get_stock_bars(self, _req):
        return _BarSet(self._data)


def test_alpaca_provider_multi_ticker_shape_and_normalized_index(monkeypatch):
    class _FakeClientFactory:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self._client = _ClientWithData(
                {
                    "AAPL": [
                        _Bar(
                            100.0,
                            101.0,
                            99.0,
                            100.5,
                            1_000_000,
                            pd.Timestamp(datetime(2024, 1, 2, 21, 0, tzinfo=timezone.utc)),
                        )
                    ],
                    "MSFT": [
                        _Bar(
                            200.0,
                            202.0,
                            199.0,
                            201.0,
                            2_000_000,
                            pd.Timestamp(datetime(2024, 1, 2, 21, 0, tzinfo=timezone.utc)),
                        )
                    ],
                }
            )

        def get_stock_bars(self, req):
            return self._client.get_stock_bars(req)

    monkeypatch.setattr(
        "shunya.data.providers.build_stock_historical_data_client",
        lambda _settings: _FakeClientFactory(),
    )
    p = AlpacaHistoricalMarketDataProvider(api_key="k", secret_key="s")
    out = p.download(["AAPL", "MSFT"], "2024-01-01", "2024-01-10")

    assert isinstance(out.columns, pd.MultiIndex)
    assert ("AAPL", "Open") in out.columns
    assert ("MSFT", "Close") in out.columns
    assert out.index.name == "Date"
    assert out.index.tz is None
    assert out.index[0] == pd.Timestamp("2024-01-02")


def test_alpaca_provider_single_ticker_shape(monkeypatch):
    class _FakeClientFactory:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self._client = _ClientWithData(
                {
                    "AAPL": [
                        _Bar(
                            100.0,
                            101.0,
                            99.0,
                            100.5,
                            1_000_000,
                            pd.Timestamp("2024-01-02 21:00:00+00:00"),
                        )
                    ]
                }
            )

        def get_stock_bars(self, req):
            return self._client.get_stock_bars(req)

    monkeypatch.setattr(
        "shunya.data.providers.build_stock_historical_data_client",
        lambda _settings: _FakeClientFactory(),
    )
    p = AlpacaHistoricalMarketDataProvider(api_key="k", secret_key="s")
    out = p.download(["AAPL"], "2024-01-01", "2024-01-10")
    assert not isinstance(out.columns, pd.MultiIndex)
    assert {"Open", "High", "Low", "Close", "Volume"}.issubset(set(out.columns))
    assert out.index[0] == pd.Timestamp("2024-01-02")


def test_alpaca_provider_raises_when_symbols_missing(monkeypatch):
    class _FakeClientFactory:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self._client = _ClientWithData(
                {
                    "AAPL": [
                        _Bar(
                            100.0,
                            101.0,
                            99.0,
                            100.5,
                            1_000_000,
                            pd.Timestamp("2024-01-02 21:00:00+00:00"),
                        )
                    ]
                }
            )

        def get_stock_bars(self, req):
            return self._client.get_stock_bars(req)

    monkeypatch.setattr(
        "shunya.data.providers.build_stock_historical_data_client",
        lambda _settings: _FakeClientFactory(),
    )
    p = AlpacaHistoricalMarketDataProvider(api_key="k", secret_key="s")
    with pytest.raises(ValueError, match="MSFT"):
        p.download(["AAPL", "MSFT"], "2024-01-01", "2024-01-10")


def test_alpaca_provider_raises_on_empty_response(monkeypatch):
    class _FakeClientFactory:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self._client = _ClientWithData({})

        def get_stock_bars(self, req):
            return self._client.get_stock_bars(req)

    monkeypatch.setattr(
        "shunya.data.providers.build_stock_historical_data_client",
        lambda _settings: _FakeClientFactory(),
    )
    p = AlpacaHistoricalMarketDataProvider(api_key="k", secret_key="s")
    with pytest.raises(ValueError, match="AAPL"):
        p.download(["AAPL"], "2024-01-01", "2024-01-10")


class _RecordingClient(_ClientWithData):
    def __init__(self, data):
        super().__init__(data)
        self.requests = []

    def get_stock_bars(self, req):
        self.requests.append(req)
        return super().get_stock_bars(req)


def _one_bar() -> list:
    return [_Bar(100.0, 101.0, 99.0, 100.5, 1_000, pd.Timestamp("2024-01-02 05:00:00+00:00"))]


def test_alpaca_provider_defaults_to_sip_and_adjusted_bars(monkeypatch):
    from alpaca.data.enums import Adjustment, DataFeed

    monkeypatch.delenv("SHUNYA_ALPACA_BAR_FEED", raising=False)
    monkeypatch.delenv("SHUNYA_ALPACA_BAR_ADJUSTMENT", raising=False)
    client = _RecordingClient({"AAPL": _one_bar()})
    monkeypatch.setattr("shunya.data.providers.build_stock_historical_data_client", lambda _s: client)
    AlpacaHistoricalMarketDataProvider(api_key="k", secret_key="s").download(["AAPL"], "2024-01-01", "2024-01-10")
    req = client.requests[0]
    assert req.feed == DataFeed.SIP
    assert req.adjustment == Adjustment.ALL

    monkeypatch.setenv("SHUNYA_ALPACA_BAR_ADJUSTMENT", "nope")
    market_data_settings.cache_clear()
    with pytest.raises(ValueError, match="SHUNYA_ALPACA_BAR_ADJUSTMENT"):
        AlpacaHistoricalMarketDataProvider(api_key="k", secret_key="s")


def test_alpaca_provider_tolerates_missing_symbols_up_to_fraction(monkeypatch):
    client = _RecordingClient({t: _one_bar() for t in ("A", "B", "C")})
    monkeypatch.setattr("shunya.data.providers.build_stock_historical_data_client", lambda _s: client)
    p = AlpacaHistoricalMarketDataProvider(api_key="k", secret_key="s", max_missing_fraction=0.25)
    out = p.download(["A", "B", "C", "D"], "2024-01-01", "2024-01-10")
    assert set(out.columns.get_level_values(0)) == {"A", "B", "C"}
    assert p.missing_symbols == ["D"]
    with pytest.raises(ValueError, match="D, E"):
        p.download(["A", "B", "C", "D", "E"], "2024-01-01", "2024-01-10")
