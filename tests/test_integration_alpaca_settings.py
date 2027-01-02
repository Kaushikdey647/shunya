"""Tests for :mod:`shunya.integration.alpaca_settings`."""

from __future__ import annotations

import pytest

from shunya.integration.alpaca_settings import (
    AlpacaRuntimeSettings,
    build_stock_historical_data_client,
    build_trading_client,
    load_alpaca_settings_from_env,
    try_load_alpaca_settings_from_env,
)


def test_load_alpaca_settings_paper_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APCA_API_KEY_ID", "kid")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "sec")
    monkeypatch.setenv("SHUNYA_ALPACA_PAPER", "false")
    s = load_alpaca_settings_from_env()
    assert s.api_key_id == "kid"
    assert s.secret_key == "sec"
    assert s.paper is False


def test_shunya_alpaca_key_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    monkeypatch.setenv("SHUNYA_ALPACA_API_KEY_ID", "a")
    monkeypatch.setenv("SHUNYA_ALPACA_API_SECRET_KEY", "b")
    s = load_alpaca_settings_from_env()
    assert s.api_key_id == "a"
    assert s.secret_key == "b"


def test_try_load_returns_none_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    monkeypatch.delenv("SHUNYA_ALPACA_API_KEY_ID", raising=False)
    monkeypatch.delenv("SHUNYA_ALPACA_API_SECRET_KEY", raising=False)
    assert try_load_alpaca_settings_from_env() is None


def test_build_trading_client_uses_paper_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APCA_API_KEY_ID", "k")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    s = AlpacaRuntimeSettings(api_key_id="k", secret_key="s", paper=True)
    c = build_trading_client(s)
    assert c is not None


def test_build_trading_client_default_tls_verify_on_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SHUNYA_TLS_VERIFY", raising=False)
    s = AlpacaRuntimeSettings(api_key_id="k", secret_key="s", paper=True)
    c = build_trading_client(s)
    assert c._session.verify is not False


def test_build_trading_client_shunya_tls_zero_sets_verify_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHUNYA_TLS_VERIFY", "0")
    s = AlpacaRuntimeSettings(api_key_id="k", secret_key="s", paper=True)
    c = build_trading_client(s)
    assert c._session.verify is False


def test_build_stock_historical_data_client_shunya_tls_zero_sets_verify_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHUNYA_TLS_VERIFY", "0")
    s = AlpacaRuntimeSettings(api_key_id="k", secret_key="s", paper=True)
    c = build_stock_historical_data_client(s)
    assert c._session.verify is False



def test_bulk_clients_share_one_request_pace(monkeypatch) -> None:
    from shunya.integration import alpaca_settings as mod

    waits: list[float] = []
    monkeypatch.setattr(mod.time, "monotonic", lambda: 1000.0)
    monkeypatch.setattr(mod.time, "sleep", waits.append)
    monkeypatch.setattr(mod.HTTPAdapter, "send", lambda self, *a, **k: "sent")
    monkeypatch.setattr(mod._PacedAdapter, "_next", 0.0)
    first, second = mod._PacedAdapter(), mod._PacedAdapter()
    assert [first.send(), second.send(), first.send()] == ["sent"] * 3
    assert waits == pytest.approx([0.0, 60 / 190, 120 / 190])


def test_bulk_client_retries_dropped_connections_then_gives_up(monkeypatch) -> None:
    from requests.exceptions import ConnectionError as Dropped

    from shunya.integration import alpaca_settings as mod

    failures = [2]

    def send(self, *a, **k):
        if failures[0]:
            failures[0] -= 1
            raise Dropped("Remote end closed connection")
        return "sent"

    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod.HTTPAdapter, "send", send)
    assert mod._PacedAdapter().send() == "sent"
    failures[0] = 99
    with pytest.raises(Dropped):
        mod._PacedAdapter().send()
    assert failures[0] == 99 - 5
