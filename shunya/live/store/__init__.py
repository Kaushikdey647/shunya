"""Postgres persistence for the live daily runner (``live_*`` tables).

Split by aggregate:
- :mod:`.control` — kill switch, audit, heartbeat
- :mod:`.books` — strategy versions, books, sleeves
- :mod:`.ledger` — runs, orders, targets, sleeve positions/snapshots
"""

from __future__ import annotations

from .books import BooksStoreMixin
from .control import ControlStoreMixin
from .ledger import LedgerStoreMixin
from .types import Book, Control, OrderRow, Run, Sleeve, StrategyVersion


class PostgresLiveStore(ControlStoreMixin, BooksStoreMixin, LedgerStoreMixin):
    """One short transaction per call on the shared engine (daily cadence)."""


__all__ = [
    "Book",
    "Control",
    "OrderRow",
    "PostgresLiveStore",
    "Run",
    "Sleeve",
    "StrategyVersion",
]
