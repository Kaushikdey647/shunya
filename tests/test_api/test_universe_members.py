"""Universe member tickers: historical reads see every member, trading paths only tradable ones."""

from __future__ import annotations

import pytest

from api.repositories import universes as repo
from tests.sa_fake import FakeEngine

_UID = "00000000-0000-0000-0000-0000000000aa"


@pytest.mark.parametrize(
    ("read", "filtered"), [(repo.constituent_tickers, False), (repo.tradable_constituent_tickers, True)]
)
def test_only_trading_paths_filter_on_tradability(read, filtered: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = FakeEngine({"FROM symbols": [("AAPL",), ("BK",)]})
    monkeypatch.setattr(repo, "connect", engine.connect)
    assert read(_UID) == ["AAPL", "BK"]
    ((_, sql, _),) = engine.log
    assert ("is_alpaca_tradable" in sql) is filtered
