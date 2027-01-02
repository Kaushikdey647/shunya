"""The trade log: every fill Alpaca reports, stored once and compared with our own orders."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from shunya.live.broker import Broker
from shunya.live.store import PostgresLiveStore

_log = logging.getLogger(__name__)
# Fetched again on every sync; fills already stored are skipped by their Alpaca id.
OVERLAP = timedelta(days=1)


def sync_fills(store: PostgresLiveStore, broker: Broker) -> int:
    """Store the fills Alpaca reported since the last sync, manual trades and liquidations included."""
    last = store.last_fill_at()
    new = store.insert_fills(broker.fills(None if last is None else last - OVERLAP))
    for f in new:
        _log.info("fill: %s %g %s @ %.4f at %s (order %s)", f.side, f.qty, f.symbol, f.price, f.filled_at, f.alpaca_order_id)
    return len(new)


def trade_report(store: PostgresLiveStore, *, limit: int = 200) -> dict[str, Any]:
    """Newest trades, and the reconciled orders whose recorded quantity differs from Alpaca's fills.

    ``slippage_bps`` is the cost against the price the order was sized on (positive = worse). Trades without a
    ``client_order_id`` were not placed by a run: manual trades or a kill-switch flatten.
    """
    trades = []
    for t in store.list_trades(limit=limit):
        sign = 1.0 if t["side"] == "buy" else -1.0
        signal = t["signal_price"]
        trades.append({**t, "slippage_bps": 1e4 * sign * (t["price"] - signal) / signal if signal else None})
    return {"trades": trades, "mismatches": store.fill_mismatches()}


__all__ = ["sync_fills", "trade_report"]
