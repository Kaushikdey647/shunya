"""The local cron: a loop that ticks when something can be due and updates bars after each session.

``close`` mode has about four minutes between the last readable bar and Alpaca's order cutoff, so a fixed
15-minute cron would miss it. This loop polls every few seconds inside that window and rarely otherwise.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta, UTC
from typing import Any

from shunya.enums import ExecutionMode, RunStatus, SleeveStatus
from shunya.live.broker import Broker
from shunya.live.runner import FinTsLoader, RunnerConfig, plan_sessions, position_drift, send_alert, tick
from shunya.live.store import PostgresLiveStore
from shunya.live.trades import sync_fills

_log = logging.getLogger(__name__)

# (tickers, signal date, look-back days): store the closed sessions before the signal date.
HistoryLoader = Callable[[Sequence[str], date, int], None]

PENDING_RUNS = (RunStatus.RUNNING, RunStatus.SUBMITTED, RunStatus.RECONCILING)
IDLE_SECONDS = 300.0
WINDOW_SECONDS = 15.0
# History is loaded only while the next ``close`` window is at least this far away.
WARM_MARGIN = timedelta(minutes=20)
# After late prints settle, before ``open``-mode orders are planned (4 h 15 min after the close).
INGEST_AFTER_CLOSE = timedelta(hours=3, minutes=30)


def seconds_to_next_tick(broker: Broker, now: datetime, cfg: RunnerConfig) -> float:
    """Short inside the ``close`` submit window, otherwise idle but never past the start of that window."""
    start, end = plan_sessions(broker, now, ExecutionMode.CLOSE).submit_window(cfg)
    if start <= now < end:
        return WINDOW_SECONDS
    return min(IDLE_SECONDS, (start - now).total_seconds()) if now < start else IDLE_SECONDS


def ingest_due(broker: Broker, now: datetime, last: date | None) -> date | None:
    """Session whose bars should be ingested now, or ``None`` when ``last`` already covers it."""
    session = plan_sessions(broker, now, ExecutionMode.OPEN).signal
    if session.day == last or now < session.close + INGEST_AFTER_CLOSE:
        return None
    return session.day


def warm_close_sleeves(
    store: PostgresLiveStore,
    broker: Broker,
    now: datetime,
    load_history: HistoryLoader,
    cfg: RunnerConfig = RunnerConfig(),
) -> int:
    """Load the history of active ``close``-mode sleeves ahead of their submit window; returns how many."""
    plan = plan_sessions(broker, now, ExecutionMode.CLOSE)
    start, end = plan.submit_window(cfg)
    if start - WARM_MARGIN < now < end:
        return 0
    warmed = 0
    for book in store.list_books(active_only=True):
        for sleeve in store.list_sleeves(book.id):
            version = sleeve.version
            if sleeve.status is SleeveStatus.ACTIVE and version.execution_mode is ExecutionMode.CLOSE:
                load_history(version.tickers, plan.signal.day, version.lookback_days)
                warmed += 1
    return warmed


def check_drift(store: PostgresLiveStore, broker: Broker, cfg: RunnerConfig) -> dict[str, dict[str, float]]:
    """Ledger-vs-broker differences of the active books (manual trades, splits); empty while orders are pending."""
    ledgers: list[dict[str, float]] = []
    for book in store.list_books(active_only=True):
        if any(r.status in PENDING_RUNS for r in store.list_runs(book_id=book.id, limit=5)):
            return {}
        ledgers += store.get_sleeve_positions(book.id).values()
    return position_drift(ledgers, {p.symbol: p for p in broker.positions()}, cfg.position_tolerance_shares)


def run_forever(  # noqa: PLR0913
    store: PostgresLiveStore,
    broker: Broker,
    *,
    load_fin_ts: FinTsLoader,
    ingest: Callable[[], Any] | None = None,
    load_history: HistoryLoader | None = None,
    cfg: RunnerConfig = RunnerConfig(),
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> None:
    """Loop until interrupted. Every step is idempotent, so a restart at any moment is safe."""
    drift: dict[str, dict[str, float]] = {}
    while True:
        wait = IDLE_SECONDS
        try:
            if ingest is not None:
                day = ingest_due(broker, clock(), store.get_ingested_session())
                if day is not None:
                    _log.info("ingesting bars of %s", day)
                    ingest()
                    store.set_ingested_session(day)
            if load_history is not None:
                warm_close_sleeves(store, broker, clock(), load_history, cfg)
            result = tick(store, broker, now=clock(), cfg=cfg, load_fin_ts=load_fin_ts)
            _log.info("tick: %s %s", result["status"], result["books"])
            sync_fills(store, broker)
            now_drift = check_drift(store, broker, cfg)
            if now_drift and now_drift != drift:
                _log.warning("position drift: %s", now_drift)
                send_alert(f"position drift: {now_drift}")
            drift = now_drift
            wait = seconds_to_next_tick(broker, clock(), cfg)
        except Exception:  # noqa: BLE001 — network or DB outage: keep the loop alive and try again
            _log.exception("scheduler step failed")
            wait = 60.0
        sleep(max(1.0, wait))
