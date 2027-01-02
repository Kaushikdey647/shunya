"""``shunya-live``: migrate, scheduler loop, single tick, dry-run, kill / resume, status."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import date, datetime, timedelta, UTC
from typing import Any
from collections.abc import Sequence

from shunya.data.fints import FinTs
from shunya.data.timescale.alpaca_ingest import alpaca_clients, update_daily
from shunya.data.timescale.classifications import load_classifications_for_tickers
from shunya.data.timescale.live_bars import ensure_history, ensure_live_bars, live_provider
from shunya.data.timescale.sec_facts_provider import SecCompanyfactsFundamentalProvider
from shunya.db.engine import get_engine
from shunya.db.migrate import upgrade
from shunya.env_file import load_env_file
from shunya.enums import ExecutionMode, TickStatus
from shunya.integration.alpaca_settings import build_trading_client, load_alpaca_settings_from_env
from shunya.live import signals
from shunya.live.broker import TZ_NY, AlpacaBroker
from shunya.live.control import engage_kill, read_control, resume
from shunya.live.runner import FinTsLoader, RunnerConfig, plan_book, plan_sessions, tick
from shunya.live.scheduler import run_forever, warm_close_sleeves
from shunya.live.status import build_status
from shunya.live.store import PostgresLiveStore
from shunya.live.trades import sync_fills, trade_report


# Calendar days that always hold the 200 bars the panel features need, whatever a sleeve's own look-back is.
MIN_LOOKBACK_DAYS = 320


def _fin_ts_loader() -> FinTsLoader:
    """Top up the stored bars from Alpaca once, then build the panel from the DB exactly as a backtest does."""
    engine = get_engine()
    clients = alpaca_clients()
    fund = SecCompanyfactsFundamentalProvider()

    def load(tickers: Sequence[str], signal_date: date, lookback_days: int, mode: ExecutionMode) -> FinTs:
        lookback_days = max(lookback_days, MIN_LOOKBACK_DAYS)
        ensure_live_bars(engine, clients, tickers, signal_date, lookback_days, mode)
        return signals.load_daily_fin_ts(
            tickers,
            signal_date,
            lookback_days,
            market_data=live_provider(mode),
            execution_mode=mode,
            fundamental_data=fund,
            classifications=load_classifications_for_tickers(tickers),
        )

    return load


def _load_close_history(tickers: Sequence[str], signal_date: date, lookback_days: int) -> None:
    start = signal_date - timedelta(days=max(lookback_days, MIN_LOOKBACK_DAYS))
    ensure_history(get_engine(), alpaca_clients(), tickers, start, signal_date - timedelta(days=1), ExecutionMode.CLOSE)


def _broker_and_store() -> tuple[AlpacaBroker, PostgresLiveStore]:
    store = PostgresLiveStore()
    settings = load_alpaca_settings_from_env()
    if not settings.paper and os.environ.get("SHUNYA_LIVE_ALLOW_REAL_MONEY") != "1":
        raise SystemExit("Refusing live (real-money) Alpaca keys; set SHUNYA_LIVE_ALLOW_REAL_MONEY=1.")
    client = build_trading_client(settings)
    return AlpacaBroker(client, lambda: read_control(store)), store


def _dump(obj: Any) -> None:
    json.dump(obj, sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")


def _print_trades(report: dict[str, Any]) -> None:
    print(f"{'time (New York)':20} {'side':5} {'qty':>7} {'symbol':8} {'price':>10} {'slippage':>10}  order")
    for t in report["trades"]:
        slip = "" if t["slippage_bps"] is None else f"{t['slippage_bps']:.1f} bps"
        at = t["filled_at"].astimezone(TZ_NY)
        order = t["client_order_id"] or "not placed by Shunya"
        print(f"{at:%Y-%m-%d %H:%M:%S}  {t['side']:5} {t['qty']:7g} {t['symbol']:8} {t['price']:10.4f} {slip:>10}  {order}")
    for m in report["mismatches"]:
        print(f"MISMATCH {m['client_order_id']}: we recorded {m['recorded_qty']:g}, Alpaca filled {m['alpaca_qty']:g}")
    if not report["mismatches"]:
        print("Every reconciled order matches Alpaca's fills.")


def _parse_now(value: str | None) -> datetime:
    """``value`` as an aware datetime (UTC unless it says otherwise), or the current time."""
    now = datetime.fromisoformat(value) if value else datetime.now(UTC)
    return now if now.tzinfo else now.replace(tzinfo=UTC)


def _cmd_plan(args: argparse.Namespace, store: PostgresLiveStore, broker: AlpacaBroker) -> int:
    """Dry run of one book's cycle."""
    book = store.get_book(args.book)
    if book is None:
        print(f"book {args.book} not found", file=sys.stderr)
        return 2
    plan = plan_sessions(broker, _parse_now(args.now), ExecutionMode(args.mode))
    try:
        bp = plan_book(
            book,
            store.list_sleeves(book.id),
            store.get_sleeve_positions(book.id),
            broker,
            plan,
            cfg=RunnerConfig(),
            load_fin_ts=_fin_ts_loader(),
        )
    except signals.StaleDataError as exc:
        print(f"no plan for signal date {plan.signal.day}: {exc}", file=sys.stderr)
        return 1
    _dump({"signal_date": plan.signal.day, "session_date": plan.fill.day, **bp.summary()})
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch ``shunya-live`` subcommands."""
    p = argparse.ArgumentParser(prog="shunya-live", description="Shunya daily live runner (Alpaca)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("migrate", help="Upgrade the schema to the latest Alembic revision")
    t = sub.add_parser("tick", help="One scheduler firing (from cron; close mode needs one per minute, see run)")
    t.add_argument("--now", default=None, help="Override current time (ISO 8601, for testing)")
    r = sub.add_parser("run", help="Scheduler loop: ticks when something is due and ingests bars after each session")
    r.add_argument("--no-ingest", action="store_true", help="Leave the daily bar update to another job")
    d = sub.add_parser("plan", help="Dry-run: compute targets and orders for a book without submitting")
    d.add_argument("--book", required=True, help="Book id")
    d.add_argument("--mode", choices=[m.value for m in ExecutionMode], default="open")
    d.add_argument("--now", default=None, help="Preview the cycle of another time (ISO 8601)")
    h = sub.add_parser("halt", help="Engage the kill switch")
    h.add_argument("--level", choices=("halt", "cancel", "flatten"), default="cancel")
    h.add_argument("--reason", required=True)
    r = sub.add_parser("resume", help="Re-arm trading")
    r.add_argument("--reason", required=True)
    sub.add_parser("status", help="Kill switch, heartbeat, account, books, ledger drift")
    tr = sub.add_parser("trades", help="Fetch new fills, list the trade log and check it against our orders")
    tr.add_argument("--limit", type=int, default=50)
    tr.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.cmd == "migrate":
        upgrade()
        return 0

    broker, store = _broker_and_store()
    if args.cmd == "tick":
        now = _parse_now(args.now)
        warm_close_sleeves(store, broker, now, _load_close_history)
        out = tick(store, broker, now=now, load_fin_ts=_fin_ts_loader())
        sync_fills(store, broker)
        _dump(out)
        return 0 if out.get("status") in (TickStatus.OK, TickStatus.HALTED) else 1
    if args.cmd == "run":
        ingest = None if args.no_ingest else lambda: update_daily(get_engine(), *alpaca_clients())
        run_forever(store, broker, load_fin_ts=_fin_ts_loader(), ingest=ingest, load_history=_load_close_history)
        return 0
    if args.cmd == "plan":
        return _cmd_plan(args, store, broker)
    if args.cmd == "halt":
        _dump(engage_kill(store, broker, level=args.level, reason=args.reason, actor="cli"))
        return 0
    if args.cmd == "resume":
        resume(store, reason=args.reason, actor="cli")
        return 0
    if args.cmd == "trades":
        sync_fills(store, broker)
        report = trade_report(store, limit=args.limit)
        _dump(report) if args.json else _print_trades(report)
        return 1 if report["mismatches"] else 0
    if args.cmd == "status":
        _dump(build_status(store, broker))
        return 0
    return 2


def console() -> int:
    """Console-script entry point: like :func:`main`, with the variables of a local ``.env``."""
    load_env_file()
    return main()


if __name__ == "__main__":
    raise SystemExit(console())
