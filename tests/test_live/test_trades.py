"""Trade log: Alpaca paging, storing each fill once, slippage and the check against our orders."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from shunya.enums import ExecutionMode
from shunya.live import broker as broker_mod
from shunya.live.broker import AlpacaBroker
from shunya.live.store import Control
from shunya.live.trades import sync_fills, trade_report
from tests.test_live.fakes import FakeBroker, MemStore


def _activity(i: int) -> dict:
    """Shape of one ``/v2/account/activities/FILL`` row (recorded from a paper account)."""
    return {
        "id": f"2026123109302825{i}::83bd", "activity_type": "FILL", "transaction_time": "2026-12-31T14:30:28.252831Z",
        "type": "partial_fill", "price": "26.49", "qty": "5", "side": "buy", "symbol": "PFE", "leaves_qty": "1",
        "order_id": f"o{i}", "cum_qty": "5", "order_status": "partially_filled",
    }


def test_alpaca_fills_follow_every_page(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(broker_mod, "FILL_PAGE", 2)
    rows, asked = [_activity(i) for i in range(5)], []

    def get(path: str, params: dict) -> list[dict]:
        asked.append(dict(params))
        start = next((i + 1 for i, r in enumerate(rows) if r["id"] == params.get("page_token")), 0)
        return rows[start : start + 2]

    out = AlpacaBroker(SimpleNamespace(get=get), lambda: Control(state="armed")).fills(datetime(2026, 12, 30, tzinfo=UTC))
    assert [f.alpaca_order_id for f in out] == ["o0", "o1", "o2", "o3", "o4"]
    assert (out[0].qty, out[0].price, out[0].filled_at.tzinfo is not None) == (5.0, 26.49, True)
    assert len(asked) == 3 and all(a["after"] == "2026-12-30T00:00:00+00:00" for a in asked)


def test_each_fill_is_stored_once() -> None:
    store, broker = MemStore(), FakeBroker(lambda: Control(state="armed"))
    broker.price["AAA"] = 10.0
    broker.submit_auction(ExecutionMode.OPEN, symbol="AAA", side="buy", qty=3, client_order_id="c1")
    assert sync_fills(store, broker) == 0
    broker.fill_all()
    assert (sync_fills(store, broker), sync_fills(store, broker)) == (1, 0)


def test_report_has_slippage_and_marks_outside_trades() -> None:
    at = datetime(2026, 11, 4, tzinfo=UTC)
    base = {"id": "1", "filled_at": at, "symbol": "AAA", "qty": 1.0, "alpaca_order_id": "o", "run_id": None}
    trades = [
        {**base, "side": "buy", "price": 101.0, "client_order_id": "c1", "signal_price": 100.0},
        {**base, "side": "sell", "price": 101.0, "client_order_id": "c2", "signal_price": 100.0},
        {**base, "side": "sell", "price": 101.0, "client_order_id": None, "signal_price": None},
    ]
    store = SimpleNamespace(list_trades=lambda limit: trades, fill_mismatches=list)
    slips = [t["slippage_bps"] for t in trade_report(store)["trades"]]
    assert slips == [pytest.approx(100.0), pytest.approx(-100.0), None]
