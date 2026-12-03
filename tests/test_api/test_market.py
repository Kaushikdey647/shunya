"""Market dashboard API and services (mocked Alpaca clients)."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.schemas.models import (
    MarketHeadlineItem,
    MarketMoverRow,
    MarketSnapshotRow,
)
from api.services.market_exceptions import MarketProviderError
from api.services.market_headlines import fetch_market_headlines
from api.services.market_movers import fetch_movers
from api.services.market_snapshot import build_snapshot
from api.services.market_symbols import normalize_market_symbol


def test_normalize_market_symbol() -> None:
    assert normalize_market_symbol(" spy ") == "SPY"
    assert normalize_market_symbol("^VIX") == "^VIX"
    with pytest.raises(ValueError):
        normalize_market_symbol("bad sym!")


def test_build_snapshot_single_ticker(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = pd.MultiIndex.from_product(
        [["SPY"], pd.DatetimeIndex([pd.Timestamp("2024-01-02", tz="UTC"), pd.Timestamp("2024-01-03", tz="UTC")])],
        names=["symbol", "timestamp"],
    )
    df = pd.DataFrame(
        {
            "open": [10.0, 10.5],
            "high": [10.5, 11.0],
            "low": [9.8, 10.2],
            "close": [10.2, 10.5],
            "volume": [1e6, 1.1e6],
        },
        index=idx,
    )

    class _Client:
        def get_stock_bars(self, _req):  # noqa: ANN001
            return SimpleNamespace(df=df)

    monkeypatch.setenv("APCA_API_KEY_ID", "k")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setenv("SHUNYA_ALPACA_BAR_FEED", "sip")
    rows = build_snapshot(["SPY"], client=_Client())
    assert len(rows) == 1
    assert rows[0].symbol == "SPY"
    assert rows[0].last == pytest.approx(10.5)
    assert rows[0].pct_change_1d is not None
    assert pytest.approx(rows[0].pct_change_1d, rel=1e-6) == (10.5 - 10.2) / 10.2 * 100.0
    assert rows[0].provenance is not None
    assert rows[0].provenance.upstream_source_id == "alpaca_sip"


def test_build_snapshot_raises_when_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Client:
        def get_stock_bars(self, _req):  # noqa: ANN001
            return SimpleNamespace(df=pd.DataFrame())

    with pytest.raises(MarketProviderError):
        build_snapshot(["SPY"], client=_Client())


def test_fetch_movers_gainers(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Client:
        def get_market_movers(self, _req):  # noqa: ANN001
            return SimpleNamespace(
                gainers=[SimpleNamespace(symbol="AAA", price=12.5, percent_change=2.0)],
                losers=[],
            )

        def get_most_actives(self, _req):  # noqa: ANN001
            raise AssertionError("should not call most actives for gainers")

    rows = fetch_movers("gainers", 10, client=_Client())
    assert len(rows) == 1
    assert rows[0] == MarketMoverRow(ticker="AAA", price=12.5, pct_change=2.0, volume=None)


def test_fetch_movers_active() -> None:
    class _Client:
        def get_most_actives(self, _req):  # noqa: ANN001
            return SimpleNamespace(
                most_actives=[SimpleNamespace(symbol="BBB", volume=9e6, trade_count=100)]
            )

    rows = fetch_movers("active", 10, client=_Client())
    assert rows[0].ticker == "BBB"
    assert rows[0].volume == pytest.approx(9e6)


def test_fetch_headlines() -> None:
    class _Client:
        def get_news(self, _req):  # noqa: ANN001
            return SimpleNamespace(
                data={
                    "news": [
                        SimpleNamespace(
                            headline="Hi",
                            source="Reuters",
                            url="https://x.test/a",
                            created_at=datetime(2024, 1, 2, tzinfo=timezone.utc),
                        )
                    ]
                }
            )

    items = fetch_market_headlines(5, client=_Client())
    assert len(items) == 1
    assert items[0].title == "Hi"


def test_post_snapshot_router(monkeypatch: pytest.MonkeyPatch) -> None:
    def _snap(symbols: list[str]) -> list[MarketSnapshotRow]:
        assert symbols == ["SPY"]
        return [
            MarketSnapshotRow(
                symbol="SPY",
                last=100.0,
                pct_change_1d=1.0,
                volume=1e6,
                sparkline_close=[99.0, 100.0],
            )
        ]

    monkeypatch.setattr("api.routers.market.build_snapshot", _snap)
    client = TestClient(create_app())
    r = client.post("/market/snapshot", json={"symbols": ["spy"]})
    assert r.status_code == 200
    body = r.json()
    assert body["rows"][0]["symbol"] == "SPY"
    assert body["rows"][0]["last"] == 100.0


def test_post_snapshot_invalid_symbol() -> None:
    client = TestClient(create_app())
    r = client.post("/market/snapshot", json={"symbols": ["bad symbol"]})
    assert r.status_code == 400


def test_get_movers_router(monkeypatch: pytest.MonkeyPatch) -> None:
    def _mov(kind: str, limit: int) -> list[MarketMoverRow]:  # noqa: ARG001
        return [MarketMoverRow(ticker="ZZ", price=1.0)]

    monkeypatch.setattr("api.routers.market.fetch_movers", _mov)
    client = TestClient(create_app())
    r = client.get("/market/movers?kind=losers&limit=5")
    assert r.status_code == 200
    assert r.json()["kind"] == "losers"


def test_get_headlines_router(monkeypatch: pytest.MonkeyPatch) -> None:
    def _head(limit: int) -> list[MarketHeadlineItem]:
        assert limit == 10
        return [MarketHeadlineItem(title="W")]

    monkeypatch.setattr("api.routers.market.fetch_market_headlines", _head)
    client = TestClient(create_app())
    r = client.get("/market/headlines?limit=10")
    assert r.status_code == 200
    assert r.json()["headlines"][0]["title"] == "W"


def test_snapshot_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(_symbols: list[str]) -> None:
        raise MarketProviderError("x")

    monkeypatch.setattr("api.routers.market.build_snapshot", _boom)
    client = TestClient(create_app())
    r = client.post("/market/snapshot", json={"symbols": ["SPY"]})
    assert r.status_code == 502
