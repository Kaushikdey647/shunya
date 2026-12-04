"""CLI: apply migrations and bootstrap TimescaleDB from live providers."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import List, Sequence

from .dbutil import apply_migrations, get_database_url
from .index_membership_sync import load_py_ticker_index_union, sync_symbol_index_memberships
from .ingest_lib import ensure_symbols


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


def _parse_symbols(s: str) -> List[str]:
    return [x.strip() for x in s.replace(",", " ").split() if x.strip()]


def _tickers_from_symbols_table(*, limit: int | None, offset: int) -> List[str]:
    import psycopg

    dsn = get_database_url()
    parts = ["SELECT ticker FROM symbols WHERE is_alpaca_tradable ORDER BY ticker"]
    params: list[int] = []
    if limit is not None:
        parts.append("LIMIT %s")
        params.append(int(limit))
    if offset:
        parts.append("OFFSET %s")
        params.append(int(offset))
    sql = " ".join(parts)
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return [str(r[0]) for r in cur.fetchall()]


def cmd_sync_reference(args: argparse.Namespace) -> int:
    """SEC tickers/CIK, Alpaca tradability flag, then SEC submissions (SIC) for missing CIKs."""
    import psycopg

    from .reference_sync import sync_reference

    with psycopg.connect(get_database_url()) as conn:
        stats = sync_reference(
            conn,
            skip_submissions=args.skip_submissions,
            skip_alpaca=args.skip_alpaca,
            refresh=args.refresh,
            limit=args.limit,
        )
    print(json.dumps(stats))
    return 0


def _alpaca_clients() -> tuple:
    """``(trading, historical data, corporate actions)`` clients from env keys.

    Market data is not served from the paper sandbox host, so the data client always uses live
    data endpoints (paper keys work there).
    """
    from dataclasses import replace

    from shunya.integration.alpaca_settings import (
        build_corporate_actions_client,
        build_stock_historical_data_client,
        build_trading_client,
        load_alpaca_settings_from_env,
    )

    st = load_alpaca_settings_from_env()
    return (
        build_trading_client(st),
        build_stock_historical_data_client(replace(st, paper=False)),
        build_corporate_actions_client(st),
    )


def cmd_ingest_bars(args: argparse.Namespace) -> int:
    """Calendar, raw Alpaca daily bars and (unless skipped) corporate actions for a date range."""
    import psycopg

    from . import alpaca_ingest as ai

    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    trading, data, corp = _alpaca_clients()
    with psycopg.connect(get_database_url()) as conn:
        with conn.cursor() as cur:
            ai.sync_calendar(cur, trading, start, end)
            if args.symbols:
                symbol_ids = ensure_symbols(cur, _parse_symbols(args.symbols))
            else:
                symbol_ids = ai.symbols_to_ingest(cur, args.scope, limit=args.db_limit, offset=int(args.db_offset or 0))
        conn.commit()
        stats = ai.ingest_bars(conn, data, symbol_ids, start, end, feed=args.feed)
        if not args.skip_corporate_actions:
            stats["corporate_actions"] = ai.ingest_corporate_actions(conn, corp, start, end, feed=args.feed)
    stats["empty"] = len(stats["empty"])
    print(json.dumps(stats))
    return 0


def cmd_ingest_corporate_actions(args: argparse.Namespace) -> int:
    """Corporate actions for a date range, then factor recompute (run after bars)."""
    import psycopg

    from . import alpaca_ingest as ai

    _, _, corp = _alpaca_clients()
    with psycopg.connect(get_database_url()) as conn:
        stats = ai.ingest_corporate_actions(
            conn, corp, date.fromisoformat(args.start), date.fromisoformat(args.end), feed=args.feed
        )
    print(json.dumps(stats))
    return 0


def cmd_update_daily(args: argparse.Namespace) -> int:
    """Cron job: heal the last N closed sessions for tradable symbols."""
    import psycopg

    from . import alpaca_ingest as ai

    trading, data, corp = _alpaca_clients()
    with psycopg.connect(get_database_url()) as conn:
        stats = ai.update_daily(conn, trading, data, corp, sessions=args.sessions, feed=args.feed)
    stats["empty"] = len(stats["empty"])
    print(json.dumps(stats))
    return 0


def cmd_migrate(_: argparse.Namespace) -> int:
    """Apply packaged SQL migrations via :func:`apply_migrations`."""
    apply_migrations()
    return 0


def cmd_sync_index_memberships(_: argparse.Namespace) -> int:
    """Fill ``symbol_index_membership`` from PyTickerSymbols (no OHLCV download)."""
    import psycopg

    symbols, membership_sets, display_names = load_py_ticker_index_union()
    if not symbols:
        print("PyTickerSymbols returned no tickers", file=sys.stderr)
        return 1
    dsn = get_database_url()
    sync_symbol_index_memberships(psycopg, dsn, symbols, membership_sets, display_names)
    print(f"sync-index-memberships: upserted memberships for {len(symbols)} tickers")
    return 0


def cmd_ingest_companyfacts(args: argparse.Namespace) -> int:
    """Load SEC companyfacts into ``sec_facts`` (bulk zip and/or per-CIK incremental)."""
    import psycopg

    from .companyfacts_sync import (
        download_companyfacts_zip,
        ingest_companyfacts_for_ciks,
        ingest_companyfacts_zip,
        tradable_ciks,
    )
    from .reference_sync import SecClient, pad_cik, sec_user_agent

    try:
        sec_user_agent()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    dsn = get_database_url()
    sec = SecClient()
    with psycopg.connect(dsn) as conn:
        if args.zip_path or args.download_zip:
            zip_path = args.zip_path
            if args.download_zip:
                print("downloading companyfacts.zip (needs-paper-verification) …")
                zip_path = str(
                    download_companyfacts_zip(sec, dest=None if not zip_path else Path(zip_path))
                )
                print(f"saved {zip_path}")
            if not zip_path:
                print("--zip-path required unless --download-zip writes a temp file", file=sys.stderr)
                return 2
            ciks = None
            if args.tradable_only:
                with conn.cursor() as cur:
                    ciks = tradable_ciks(cur, limit=args.limit)
            stats = ingest_companyfacts_zip(conn, zip_path, ciks=ciks)
            print(f"ingest-companyfacts zip: {stats}")
            return 0

        with conn.cursor() as cur:
            ciks = tradable_ciks(cur, limit=args.limit)
        if args.ciks:
            ciks = [pad_cik(c) for c in _parse_symbols(args.ciks)]
        if not ciks:
            print("no CIKs to refresh (run sync-reference first, or pass --ciks / --zip-path)", file=sys.stderr)
            return 2
        stats = ingest_companyfacts_for_ciks(conn, ciks, sec=sec)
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

    sub.add_parser("migrate", help="Apply packaged SQL migrations (shunya/data/timescale/migrations/*.sql)")

    sub.add_parser(
        "sync-index-memberships",
        help="Populate symbol_index_membership (+ symbols names) from PyTickerSymbols (SP100, SP500, …)",
    )

    p_b = sub.add_parser(
        "ingest-bars",
        help="Alpaca raw daily bars + calendar + corporate actions into alpaca_bars_daily (needs APCA_* keys)",
    )
    b_sym = p_b.add_mutually_exclusive_group(required=True)
    b_sym.add_argument("--symbols", default=None, help="Space or comma separated tickers")
    b_sym.add_argument(
        "--scope",
        choices=["tradable", "data", "all"],
        help="Symbols from the DB: tradable, has_alpaca_data, or all (probes delisted names for data too)",
    )
    p_b.add_argument("--start", required=True, help="YYYY-MM-DD (SIP history begins 2016)")
    p_b.add_argument("--end", required=True, help="YYYY-MM-DD; clamped to 15 min before now, open sessions skipped")
    p_b.add_argument("--feed", choices=["sip", "iex"], default="sip", help="iex only as a fallback")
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


def main(argv: Sequence[str] | None = None) -> int:
    """Parse argv, require a Postgres DSN, and dispatch the selected subcommand."""
    argv = list(sys.argv[1:] if argv is None else argv)
    argv, argv_durl = _extract_database_url_from_argv(argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    durl = (
        argv_durl
        or os.environ.get("DATABASE_URL")
        or os.environ.get("SHUNYA_DATABASE_URL")
    )
    if not durl:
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
    os.environ["DATABASE_URL"] = durl

    if args.cmd == "migrate":
        return cmd_migrate(args)
    if args.cmd == "sync-reference":
        return cmd_sync_reference(args)
    if args.cmd == "sync-index-memberships":
        return cmd_sync_index_memberships(args)
    if args.cmd == "ingest-bars":
        return cmd_ingest_bars(args)
    if args.cmd == "ingest-corporate-actions":
        return cmd_ingest_corporate_actions(args)
    if args.cmd == "update-daily":
        return cmd_update_daily(args)
    if args.cmd == "ingest-companyfacts":
        return cmd_ingest_companyfacts(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
