"""CLI: apply Alembic migrations and bootstrap TimescaleDB from live providers."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path
from collections.abc import Sequence

from shunya.db.engine import database_url, get_engine
from shunya.db.migrate import upgrade
from shunya.env_file import load_env_file
from shunya.enums import BarDataset

from . import alpaca_ingest as ai
from .companyfacts_sync import (
    download_companyfacts_zip,
    ingest_companyfacts_for_ciks,
    ingest_companyfacts_zip,
    tradable_ciks,
)
from .alpaca_write import index_tickers
from .factors import sync_factors
from .index_membership_sync import load_py_ticker_index_union, sync_symbol_index_memberships
from .reference_sync import SecClient, pad_cik, sec_user_agent, sync_reference


def _extract_database_url_from_argv(argv: Sequence[str]) -> tuple[list[str], str | None]:
    """
    Pull ``--database-url`` / ``--database-url=`` out of argv so it works before or after the
    subcommand (the root parser only sees options that appear *before* the subcommand name).
    """
    out: list[str] = []
    found: str | None = None
    i = 0
    seq = list(argv)
    while i < len(seq):
        a = seq[i]
        if a == "--database-url":
            if i + 1 >= len(seq):
                raise SystemExit("error: --database-url expects a value")
            found = str(seq[i + 1])
            i += 2
            continue
        if a.startswith("--database-url="):
            found = a.split("=", 1)[1]
            if not found:
                raise SystemExit("error: --database-url= expects a non-empty value")
            i += 1
            continue
        out.append(a)
        i += 1
    return out, found


def _parse_symbols(s: str) -> list[str]:
    return [x.strip() for x in s.replace(",", " ").split() if x.strip()]


def cmd_sync_reference(args: argparse.Namespace) -> int:
    """SEC tickers/CIK, Alpaca tradability flag, then SEC submissions (SIC) for missing CIKs."""
    stats = sync_reference(
        get_engine(),
        skip_submissions=args.skip_submissions,
        skip_alpaca=args.skip_alpaca,
        refresh=args.refresh,
        limit=args.limit,
    )
    print(json.dumps(stats))
    return 0


def cmd_ingest_bars(args: argparse.Namespace) -> int:
    """Calendar, raw Alpaca daily bars and (unless skipped) corporate actions for a date range."""
    engine = get_engine()
    tickers = _parse_symbols(args.symbols) if args.symbols else None
    if args.index:
        with engine.connect() as conn:
            tickers = index_tickers(conn, args.index)
        if not tickers:
            print(f"no members for index {args.index!r}; run sync-index-memberships first", file=sys.stderr)
            return 2
    trading, data, corp = ai.alpaca_clients()
    stats = ai.run_ingest(
        engine,
        trading,
        data,
        corp,
        date.fromisoformat(args.start),
        date.fromisoformat(args.end),
        tickers=tickers,
        scope=args.scope or "tradable",
        limit=args.db_limit,
        offset=int(args.db_offset or 0),
        feed=args.feed,
        dataset=BarDataset(args.dataset),
        top=args.top,
        corporate_actions=not args.skip_corporate_actions,
    )
    stats["empty"] = len(stats["empty"])
    print(json.dumps(stats))
    return 0


def cmd_ingest_corporate_actions(args: argparse.Namespace) -> int:
    """Corporate actions for a date range, then factor recompute (run after bars)."""
    _, _, corp = ai.alpaca_clients()
    stats = ai.ingest_corporate_actions(
        get_engine(), corp, date.fromisoformat(args.start), date.fromisoformat(args.end), feed=args.feed
    )
    print(json.dumps(stats))
    return 0


def cmd_update_daily(args: argparse.Namespace) -> int:
    """Cron job: heal the last N closed sessions for tradable symbols."""
    trading, data, corp = ai.alpaca_clients()
    stats = ai.update_daily(get_engine(), trading, data, corp, sessions=args.sessions, feed=args.feed)
    stats["empty"] = len(stats["empty"])
    print(json.dumps(stats))
    return 0


def cmd_migrate(_: argparse.Namespace) -> int:
    """Upgrade the schema to the latest Alembic revision."""
    upgrade()
    return 0


def cmd_sync_factors(_: argparse.Namespace) -> int:
    """Load daily Fama-French factors into ``ff_factors_daily``."""
    print(f"sync-factors: {sync_factors(get_engine())} days")
    return 0


def cmd_sync_index_memberships(_: argparse.Namespace) -> int:
    """Fill ``symbol_index_membership`` from PyTickerSymbols (no OHLCV download)."""
    symbols, membership_sets, display_names = load_py_ticker_index_union()
    if not symbols:
        print("PyTickerSymbols returned no tickers", file=sys.stderr)
        return 1
    sync_symbol_index_memberships(get_engine(), symbols, membership_sets, display_names)
    print(f"sync-index-memberships: upserted memberships for {len(symbols)} tickers")
    return 0


def cmd_ingest_companyfacts(args: argparse.Namespace) -> int:
    """Load SEC companyfacts into ``sec_facts`` (bulk zip and/or per-CIK incremental)."""
    try:
        sec_user_agent()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    engine = get_engine()
    sec = SecClient()
    if args.zip_path or args.download_zip:
        zip_path = args.zip_path
        if args.download_zip:
            print("downloading companyfacts.zip (needs-paper-verification) …")
            zip_path = str(download_companyfacts_zip(sec, dest=None if not zip_path else Path(zip_path)))
            print(f"saved {zip_path}")
        if not zip_path:
            print("--zip-path required unless --download-zip writes a temp file", file=sys.stderr)
            return 2
        ciks = None
        if args.tradable_only:
            with engine.begin() as conn:
                ciks = tradable_ciks(conn, limit=args.limit)
        stats = ingest_companyfacts_zip(engine, zip_path, ciks=ciks)
        print(f"ingest-companyfacts zip: {stats}")
        return 0

    if args.ciks:
        ciks = [pad_cik(c) for c in _parse_symbols(args.ciks)]
    else:
        with engine.begin() as conn:
            ciks = tradable_ciks(conn, limit=args.limit)
    if not ciks:
        print("no CIKs to refresh (run sync-reference first, or pass --ciks / --zip-path)", file=sys.stderr)
        return 2
    stats = ingest_companyfacts_for_ciks(engine, ciks, sec=sec)
    print(f"ingest-companyfacts: {stats}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``shunya-timescale`` argparse parser and subcommands."""
    p = argparse.ArgumentParser(
        prog="python -m shunya.data.timescale.cli",
        epilog=(
            "Database URL: set DATABASE_URL or SHUNYA_DATABASE_URL, or pass --database-url "
            "anywhere on the command line (before or after the subcommand), e.g. "
            "`shunya-timescale migrate --database-url postgresql://postgres:postgres@localhost:5432/shunya`."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("migrate", help="Upgrade the schema to the latest Alembic revision (shunya/db/alembic)")

    sub.add_parser(
        "sync-index-memberships",
        help="Populate symbol_index_membership (+ symbols names) from PyTickerSymbols (SP100, SP500, …)",
    )

    sub.add_parser("sync-factors", help="Load daily Fama-French factors into the DB (used by backtest reports)")

    p_b = sub.add_parser(
        "ingest-bars",
        help="Alpaca raw daily bars + calendar + corporate actions into alpaca_bars_daily (needs APCA_* keys)",
    )
    b_sym = p_b.add_mutually_exclusive_group(required=True)
    b_sym.add_argument("--symbols", default=None, help="Space or comma separated tickers")
    b_sym.add_argument(
        "--index",
        default=None,
        help="Current members of an index from sync-index-memberships (SP100, SP500, NASDAQ100, DOWJONES, SP600)",
    )
    b_sym.add_argument(
        "--scope",
        choices=["tradable", "data", "assets", "all"],
        help="Symbols from the DB: tradable, has_alpaca_data, every Alpaca asset incl. delisted, or all",
    )
    p_b.add_argument("--start", required=True, help="YYYY-MM-DD (SIP history begins 2016)")
    p_b.add_argument("--end", required=True, help="YYYY-MM-DD; clamped to 15 min before now, open sessions skipped")
    p_b.add_argument("--feed", choices=["sip", "iex"], default="sip", help="iex only as a fallback")
    p_b.add_argument(
        "--dataset", choices=[d.value for d in BarDataset], default="daily",
        help="preclose also builds the bars that close-mode alphas use (30 minutes before the close)",
    )
    p_b.add_argument(
        "--top", type=int, default=None,
        help="Keep only symbols that were among the top N by dollar volume in some month of the range",
    )
    p_b.add_argument("--skip-corporate-actions", action="store_true")
    p_b.add_argument("--db-limit", type=int, default=None)
    p_b.add_argument("--db-offset", type=int, default=0)

    p_ca = sub.add_parser("ingest-corporate-actions", help="Alpaca corporate actions for a range; recompute factors")
    p_ca.add_argument("--start", required=True)
    p_ca.add_argument("--end", required=True)
    p_ca.add_argument("--feed", choices=["sip", "iex"], default="sip", help="Feed whose raw closes feed cash-dividend factors")

    p_u = sub.add_parser(
        "update-daily",
        help="Cron: after the close, re-fetch the last N closed sessions for tradable symbols (heals corrections)",
    )
    p_u.add_argument("--sessions", type=int, default=5)
    p_u.add_argument("--feed", choices=["sip", "iex"], default="sip")

    p_cf = sub.add_parser(
        "ingest-companyfacts",
        help="Ingest SEC XBRL companyfacts into sec_facts (needs SHUNYA_SEC_USER_AGENT)",
    )
    p_cf.add_argument("--zip-path", default=None, help="Local companyfacts.zip for bulk load")
    p_cf.add_argument(
        "--download-zip",
        action="store_true",
        help="Download companyfacts.zip from SEC (needs-paper-verification)",
    )
    p_cf.add_argument(
        "--tradable-only",
        action="store_true",
        help="With zip load: restrict to Alpaca-tradable CIKs",
    )
    p_cf.add_argument("--ciks", default=None, help="Space/comma CIKs for incremental refresh")
    p_cf.add_argument("--limit", type=int, default=None, help="Max CIKs this run")

    p_r = sub.add_parser(
        "sync-reference",
        help="SEC company_tickers + submissions (SIC) and Alpaca is_alpaca_tradable flag (needs SHUNYA_SEC_USER_AGENT)",
    )
    p_r.add_argument("--refresh", action="store_true", help="Re-fetch submissions for every CIK, not only missing ones")
    p_r.add_argument("--limit", type=int, default=None, help="Max submissions to fetch this run")
    p_r.add_argument("--skip-submissions", action="store_true")
    p_r.add_argument("--skip-alpaca", action="store_true", help="Leave is_alpaca_tradable untouched")

    return p


def main(argv: Sequence[str] | None = None) -> int:  # noqa: C901
    """Parse argv, require a Postgres DSN, and dispatch the selected subcommand."""
    argv = list(sys.argv[1:] if argv is None else argv)
    argv, argv_durl = _extract_database_url_from_argv(argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    if argv_durl:
        os.environ["DATABASE_URL"] = argv_durl
    try:
        database_url()
    except RuntimeError:
        print(
            "No database URL: set DATABASE_URL (or SHUNYA_DATABASE_URL), or pass "
            "--database-url anywhere on the command line, e.g.\n"
            "  export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/shunya\n"
            "  shunya-timescale migrate\n"
            "or (local Docker Compose Timescale service):\n"
            "  shunya-timescale migrate --database-url "
            "postgresql://postgres:postgres@localhost:5432/shunya",
            file=sys.stderr,
        )
        return 2

    if args.cmd == "migrate":
        return cmd_migrate(args)
    if args.cmd == "sync-reference":
        return cmd_sync_reference(args)
    if args.cmd == "sync-index-memberships":
        return cmd_sync_index_memberships(args)
    if args.cmd == "sync-factors":
        return cmd_sync_factors(args)
    if args.cmd == "ingest-bars":
        return cmd_ingest_bars(args)
    if args.cmd == "ingest-corporate-actions":
        return cmd_ingest_corporate_actions(args)
    if args.cmd == "update-daily":
        return cmd_update_daily(args)
    if args.cmd == "ingest-companyfacts":
        return cmd_ingest_companyfacts(args)
    return 1


def console() -> int:
    """Console-script entry point: like :func:`main`, with the variables of a local ``.env``."""
    load_env_file()
    return main()


if __name__ == "__main__":
    raise SystemExit(console())
