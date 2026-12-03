"""Instruments API: search, news, OHLCV (mocked Alpaca / DB)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.schemas.models import (
    InstrumentOhlcvResponse,
    InstrumentSearchQuote,
    InstrumentSearchResponse,
    InstrumentTickerNewsItem,
    InstrumentTickerNewsResponse,
    OhlcvBar,
    OhlcvProvenance,
)
from api.services.instrument_ohlcv import InstrumentOhlcvResult
from api.services.market_exceptions import MarketProviderError


def test_search_requires_q() -> None:
    client = TestClient(create_app())
    r = client.get("/instruments/search")
    assert r.status_code == 422


def test_search_returns_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake(q: str) -> InstrumentSearchResponse:
        assert q == "te"
        return InstrumentSearchResponse(
            quotes=[
                InstrumentSearchQuote(symbol="TEST", shortname="Test Co", exchange="NMS"),
            ],
            news=[],
            nav_links=[],
        )

    monkeypatch.setattr("api.routers.instruments.search_instruments_from_db", _fake)
    client = TestClient(create_app())
    r = client.get("/instruments/search?q=te")
    assert r.status_code == 200
    data = r.json()
    assert data["quotes"][0]["symbol"] == "TEST"
    assert data["news"] == []


def test_ohlcv_invalid_symbol() -> None:
    client = TestClient(create_app())
    r = client.get("/instruments/bad%20sym/ohlcv")
    assert r.status_code == 400


def test_ohlcv_returns_bars(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake(
        sym: str, interval: str, period: str, *, defer_storage: bool = False, route: str = "auto"
    ) -> InstrumentOhlcvResult:
        return InstrumentOhlcvResult(
            response=InstrumentOhlcvResponse(
                symbol=sym,
                interval=interval,
                period=period,
                bars=[
                    OhlcvBar(
                        time="2024-01-02T00:00:00+00:00",
                        open=1.0,
                        high=2.0,
                        low=0.5,
                        close=1.5,
                        volume=100.0,
                    ),
                ],
                provenance=OhlcvProvenance(
                    read_path="live_fetch",
                    upstream_source_id="alpaca_sip",
                    route_rule_id="test",
                ),
                storage_status="none",
            )
        )

    monkeypatch.setattr("api.routers.instruments.resolve_instrument_ohlcv_sync", _fake)
    client = TestClient(create_app())
    r = client.get("/instruments/AAPL/ohlcv?interval=1d&period=1mo")
    assert r.status_code == 200
    data = r.json()
    assert data["symbol"] == "AAPL"
    assert len(data["bars"]) == 1
    assert data["bars"][0]["close"] == 1.5
    assert data["provenance"]["read_path"] == "live_fetch"
    assert data["provenance"]["upstream_source_id"] == "alpaca_sip"


def test_ingestion_run_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SHUNYA_DATABASE_URL", raising=False)
    client = TestClient(create_app())
    r = client.get("/instruments/ingestion-runs/1")
    assert r.status_code == 503


def test_ticker_news_returns_items(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake(sym: str, limit: int) -> InstrumentTickerNewsResponse:
        assert sym == "ZZZ"
        assert limit == 40
        return InstrumentTickerNewsResponse(
            symbol=sym,
            news=[
                InstrumentTickerNewsItem(
                    title="Headline",
                    link="https://example.com/a",
                    publisher="Alpaca",
                    published_at="2024-06-01T12:00:00+00:00",
                ),
            ],
        )

    monkeypatch.setattr("api.routers.instruments.fetch_ticker_news", _fake)
    client = TestClient(create_app())
    r = client.get("/instruments/ZZZ/news")
    assert r.status_code == 200
    data = r.json()
    assert data["symbol"] == "ZZZ"
    assert data["news"][0]["title"] == "Headline"
    assert data["news"][0]["published_at"] == "2024-06-01T12:00:00+00:00"


def test_ticker_news_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(sym: str, limit: int) -> InstrumentTickerNewsResponse:
        raise MarketProviderError("news provider unavailable")

    monkeypatch.setattr("api.routers.instruments.fetch_ticker_news", _boom)
    client = TestClient(create_app())
    r = client.get("/instruments/ZZZ/news")
    assert r.status_code == 502


def test_ticker_news_invalid_symbol() -> None:
    client = TestClient(create_app())
    r = client.get("/instruments/bad%20sym/news")
    assert r.status_code == 400


def test_overview_removed() -> None:
    client = TestClient(create_app())
    r = client.get("/instruments/AAPL/overview")
    assert r.status_code == 404
