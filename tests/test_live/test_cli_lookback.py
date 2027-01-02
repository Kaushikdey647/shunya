"""The live loader always asks for enough history for the panel features."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from shunya.enums import ExecutionMode
from shunya.live import cli


def test_short_sleeve_lookback_is_raised_to_the_feature_minimum(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, int] = {}
    day = date(2026, 12, 31)
    monkeypatch.setattr(cli, "get_engine", lambda: None)
    monkeypatch.setattr(cli, "alpaca_clients", lambda: None)
    monkeypatch.setattr(cli, "SecCompanyfactsFundamentalProvider", lambda: None)
    monkeypatch.setattr(cli, "live_provider", lambda mode: None)
    monkeypatch.setattr(cli, "load_classifications_for_tickers", lambda tickers: {})
    monkeypatch.setattr(cli, "ensure_live_bars", lambda e, c, t, d, lookback, m: seen.update(bars=lookback))
    monkeypatch.setattr(cli.signals, "load_daily_fin_ts", lambda t, d, lookback, **kw: seen.update(panel=lookback))
    monkeypatch.setattr(cli, "ensure_history", lambda e, c, t, start, end, m: seen.update(history=(day - start).days))

    cli._fin_ts_loader()(["AAPL"], day, 90, ExecutionMode.CLOSE)
    cli._load_close_history(["AAPL"], day, 90)
    assert seen == dict.fromkeys(("bars", "panel", "history"), cli.MIN_LOOKBACK_DAYS)

    cli._fin_ts_loader()(["AAPL"], day, 500, ExecutionMode.CLOSE)
    assert seen["panel"] == 500
    # 200 bars plus holidays fit even in a short look-back.
    assert timedelta(days=cli.MIN_LOOKBACK_DAYS) >= timedelta(days=200 / 252 * 365 + 20)
