"""CLI: apply migrations and bootstrap TimescaleDB from live providers."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from datetime import date, datetime, timezone
from typing import List, Sequence

import pandas as pd

from ..providers import (
    AlphaVantageMarketDataProvider,
    TiingoMarketDataProvider,
    YFinanceMarketDataProvider,
    env_yfinance_repair_default,
    fetch_yfinance_classifications,
)
from ..timeframes import BarSpec, default_bar_index_policy, default_bar_spec
from .dbutil import apply_migrations, get_database_url
from .index_membership_sync import load_py_ticker_index_union, sync_symbol_index_memberships
from .ingest_lib import (
    UPSERT_FUND_SQL,
    UPSERT_OHLCV_SQL,
    UPSERT_SYMBOL_CLASSIFICATIONS_SQL,
    ensure_symbols,
    fundamentals_eav_rows,
    rows_from_provider_ohlcv,
    symbol_classification_upsert_tuple,
)
from .intervals import bar_spec_to_interval_key
from .market_cache_lib import touch_ohlcv_refresh_manifest_on_cursor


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


def cmd_ingest_ohlcv(args: argparse.Namespace) -> int:
    """Ingest OHLCV from yfinance, Alpha Vantage, Tiingo, or Alpaca into ``ohlcv_bars``."""
    import psycopg

    if args.symbols_from_db:
        symbols = _tickers_from_symbols_table(limit=args.db_limit, offset=int(args.db_offset or 0))
    else:
        symbols = _parse_symbols(args.symbols or "")
    if not symbols:
        print("no symbols", file=sys.stderr)
        return 2

    session = None
    if args.insecure_curl:
        try:
            from curl_cffi import requests as curl_requests

            session = curl_requests.Session(impersonate="chrome", verify=False)
        except ImportError:
            print("curl_cffi not installed; omit --insecure-curl or pip install curl-cffi", file=sys.stderr)
            return 1

    spec = default_bar_spec()
    policy = default_bar_index_policy()
    if args.bar_unit is not None:
        from ..timeframes import BarUnit

        spec = BarSpec(BarUnit(args.bar_unit), int(args.bar_step))

    interval = bar_spec_to_interval_key(spec)
    source = str(args.source)
    if args.provider == "alphavantage" and source == "yfinance":
        source = "alphavantage"
    if args.provider == "tiingo" and source == "yfinance":
        source = "tiingo"
    if args.provider == "alpaca" and source == "yfinance":
        from ..market_data.resolve import env_alpaca_bar_upstream_id

        source = env_alpaca_bar_upstream_id()  # alpaca_iex unless SHUNYA_ALPACA_BAR_FEED says otherwise

    if args.provider == "yfinance":
        prov = YFinanceMarketDataProvider(session=session, repair=env_yfinance_repair_default())
        raw = prov.download(
            symbols,
            args.start,
            args.end,
            bar_spec=spec,
            bar_index_policy=policy,
            repair=env_yfinance_repair_default(),
        )
    elif args.provider == "alpaca":
        from ..providers import AlpacaHistoricalMarketDataProvider

        prov = AlpacaHistoricalMarketDataProvider(
            bar_feed_upstream=source,
            max_missing_fraction=float(args.alpaca_max_missing_fraction),
        )
        raw = prov.download(symbols, args.start, args.end, bar_spec=spec, bar_index_policy=policy)
        if prov.missing_symbols:
            print(f"alpaca: no bars for {len(prov.missing_symbols)} symbols: {' '.join(prov.missing_symbols[:30])}", file=sys.stderr)
            symbols = [t for t in symbols if t not in set(prov.missing_symbols)]
    elif args.provider == "tiingo":
        prov = TiingoMarketDataProvider(
            inter_request_delay_seconds=float(args.tiingo_delay_seconds),
        )
        raw = prov.download(
            symbols,
            args.start,
            args.end,
            bar_spec=spec,
            bar_index_policy=policy,
        )
    else:
        prov = AlphaVantageMarketDataProvider(
            session=session,
            outputsize=args.av_outputsize,
            inter_request_delay_seconds=float(args.av_delay_seconds),
        )
        raw = prov.download(
            symbols,
            args.start,
            args.end,
            bar_spec=spec,
            bar_index_policy=policy,
        )
    if raw.empty:
        print("provider returned empty frame", file=sys.stderr)
        return 1

    dsn = get_database_url()
    n = 0
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingestion_runs (job, provider, params, status)
                VALUES ('ingest_ohlcv', %s, %s, 'running')
                RETURNING id
                """,
                (
                    source,
                    json.dumps(
                        {
                            "symbols": symbols,
                            "start": args.start,
                            "end": args.end,
                            "interval": interval,
                            "provider": args.provider,
                            "av_outputsize": args.av_outputsize,
                            "av_delay_seconds": args.av_delay_seconds,
                            "tiingo_delay_seconds": args.tiingo_delay_seconds,
                            "symbols_from_db": bool(args.symbols_from_db),
                            "db_limit": args.db_limit,
                            "db_offset": args.db_offset,
                        }
                    ),
                ),
            )
            run_id = int(cur.fetchone()[0])
            tmap = ensure_symbols(cur, symbols)
            rows = rows_from_provider_ohlcv(raw, tmap, interval=interval, source=source)
            for chunk_start in range(0, len(rows), 2000):
                chunk = rows[chunk_start : chunk_start + 2000]
                cur.executemany(UPSERT_OHLCV_SQL, chunk)
                n += len(chunk)
            for _sym_t, sym_id in tmap.items():
                touch_ohlcv_refresh_manifest_on_cursor(
                    cur, symbol_id=sym_id, interval=interval, source=source
                )
            cur.execute(
                """
                UPDATE ingestion_runs
                SET finished_at = now(), rows_upserted = %s, status = 'ok'
                WHERE id = %s
                """,
                (n, run_id),
            )
        conn.commit()
    print(f"ingest_ohlcv: upserted {n} bars for {len(symbols)} symbols ({interval}, {source})")
    return 0


def cmd_ingest_fundamentals(args: argparse.Namespace) -> int:
    """Ingest fundamentals into EAV/wide tables and sync relational events."""
    import psycopg

    symbols = _parse_symbols(args.symbols)
    if not symbols:
        return 2

    session = None
    if args.insecure_curl:
        try:
            from curl_cffi import requests as curl_requests

            session = curl_requests.Session(impersonate="chrome", verify=False)
        except ImportError:
            print("curl_cffi required for --insecure-curl", file=sys.stderr)
            return 1

    if args.provider != "yfinance":
        print("only --provider yfinance is implemented (examples provider)", file=sys.stderr)
        return 2

    try:
        from examples.yfinance_fundamental_provider import YFinanceFundamentalDataProvider
    except ImportError:
        print(
            "Could not import examples.yfinance_fundamental_provider; run from repo with PYTHONPATH=.",
            file=sys.stderr,
        )
        return 1

    from shunya.data.fundamentals import FUNDAMENTAL_FIELDS

    from shunya.data.timescale.fundamentals_relational_lib import (
        dataframe_to_columns_records,
        earnings_dates_dataframe_to_rows,
        insider_table_to_rows,
        periodic_frame_to_wide_rows,
        ticker_info_to_daily_row,
        valuation_measures_to_daily_rows,
        yfinance_dividends_splits_to_corporate_actions,
    )
    from shunya.data.timescale.ingest_lib import (
        UPSERT_CORPORATE_ACTIONS_SQL,
        UPSERT_EARNINGS_DATES_SQL,
        UPSERT_FUND_ANNUAL_SQL,
        UPSERT_FUND_DAILY_SQL,
        UPSERT_FUND_QUARTERLY_SQL,
        UPSERT_INSIDER_TRANSACTIONS_SQL,
    )
    from shunya.integration.yahoo_public import YahooPublicAdapter

    fund = YFinanceFundamentalDataProvider(session=session, enable_fetch_cache=False)
    if args.fields and str(args.fields).strip():
        fields = [x.strip() for x in str(args.fields).replace(",", " ").split() if x.strip()]
    else:
        fields = list(FUNDAMENTAL_FIELDS)
    freq_q = not args.yearly
    periodic = fund.fetch(
        symbols,
        args.start,
        args.end,
        fields=fields,
        quarterly=freq_q,
        bar_spec=default_bar_spec(),
    )
    if periodic.empty:
        print("fundamentals fetch returned empty", file=sys.stderr)
        return 1

    freq = "quarterly" if freq_q else "yearly"
    source = str(args.source)
    dsn = get_database_url()
    n = 0
    fields_full = list(FUNDAMENTAL_FIELDS)
    yahoo = YahooPublicAdapter(session=session)
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingestion_runs (job, provider, params, status)
                VALUES ('ingest_fundamentals', %s, %s, 'running')
                RETURNING id
                """,
                (source, json.dumps({"symbols": symbols, "start": args.start, "end": args.end})),
            )
            run_id = int(cur.fetchone()[0])
            tmap = ensure_symbols(cur, symbols)
            rows = fundamentals_eav_rows(periodic, tmap, freq=freq, source=source)
            for chunk_start in range(0, len(rows), 5000):
                chunk = rows[chunk_start : chunk_start + 5000]
                cur.executemany(UPSERT_FUND_SQL, chunk)
                n += len(chunk)

            if freq_q:
                wq = periodic_frame_to_wide_rows(periodic, tmap, source=source)
                if wq:
                    cur.executemany(UPSERT_FUND_QUARTERLY_SQL, wq)
                other = fund.fetch(
                    symbols,
                    args.start,
                    args.end,
                    fields=fields_full,
                    quarterly=False,
                    bar_spec=default_bar_spec(),
                )
                if not other.empty:
                    wa = periodic_frame_to_wide_rows(other, tmap, source=source)
                    if wa:
                        cur.executemany(UPSERT_FUND_ANNUAL_SQL, wa)
            else:
                wa = periodic_frame_to_wide_rows(periodic, tmap, source=source)
                if wa:
                    cur.executemany(UPSERT_FUND_ANNUAL_SQL, wa)
                other = fund.fetch(
                    symbols,
                    args.start,
                    args.end,
                    fields=fields_full,
                    quarterly=True,
                    bar_spec=default_bar_spec(),
                )
                if not other.empty:
                    wq = periodic_frame_to_wide_rows(other, tmap, source=source)
                    if wq:
                        cur.executemany(UPSERT_FUND_QUARTERLY_SQL, wq)

            # TODO(market-data-router): Narrow exceptions or add debug logging for optional yfinance tables; avoid silent pass.
            as_of_info = datetime.now(timezone.utc)
            for sym in symbols:
                sid = tmap[str(sym)]
                t = yahoo.ticker(str(sym))
                try:
                    info = t.info or {}
                except Exception:
                    info = {}
                if isinstance(info, Mapping) and info:
                    try:
                        drow = ticker_info_to_daily_row(sid, info, as_of=as_of_info, source=source)
                        cur.execute(UPSERT_FUND_DAILY_SQL, drow)
                    except Exception:
                        pass
                try:
                    vm = t.get_valuation_measures()
                except Exception:
                    vm = None
                cols, recs = dataframe_to_columns_records(vm if isinstance(vm, pd.DataFrame) else None)
                if recs:
                    drows = valuation_measures_to_daily_rows(
                        sid, columns=cols, records=recs, source=source
                    )
                    if drows:
                        cur.executemany(UPSERT_FUND_DAILY_SQL, drows)
                try:
                    ca = yfinance_dividends_splits_to_corporate_actions(
                        sid, dividends=t.dividends, splits=t.splits, source=source
                    )
                    if ca:
                        cur.executemany(UPSERT_CORPORATE_ACTIONS_SQL, ca)
                except Exception:
                    pass
                try:
                    ins = t.get_insider_transactions()
                except Exception:
                    ins = None
                icols, irecs = dataframe_to_columns_records(ins if isinstance(ins, pd.DataFrame) else None)
                if irecs:
                    irows = insider_table_to_rows(sid, columns=icols, records=irecs, source=source)
                    if irows:
                        cur.executemany(UPSERT_INSIDER_TRANSACTIONS_SQL, irows)
                try:
                    edf = t.earnings_dates
                except Exception:
                    edf = None
                erows = earnings_dates_dataframe_to_rows(sid, edf, source=source)
                if erows:
                    cur.executemany(UPSERT_EARNINGS_DATES_SQL, erows)

            cur.execute(
                """
                UPDATE ingestion_runs
                SET finished_at = now(), rows_upserted = %s, status = 'ok'
                WHERE id = %s
                """,
                (n, run_id),
            )
        conn.commit()
    print(f"ingest_fundamentals: upserted {n} EAV cells ({freq}, {source}); wide + events synced")
    return 0


def cmd_ingest_classifications(args: argparse.Namespace) -> int:
    """Upsert yfinance sector/industry into ``symbol_classifications``."""
    import psycopg

    symbols = _parse_symbols(args.symbols)
    if not symbols:
        return 2

    session = None
    if args.insecure_curl:
        try:
            from curl_cffi import requests as curl_requests

            session = curl_requests.Session(impersonate="chrome", verify=False)
        except ImportError:
            print("curl_cffi required for --insecure-curl", file=sys.stderr)
            return 1

    cmap = fetch_yfinance_classifications(symbols, session=session)
    as_of = date.today()
    source = str(args.source)
    dsn = get_database_url()
    n = 0
    sql = UPSERT_SYMBOL_CLASSIFICATIONS_SQL
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingestion_runs (job, provider, params, status)
                VALUES ('ingest_classifications', %s, %s, 'running')
                RETURNING id
                """,
                (source, json.dumps({"symbols": symbols})),
            )
            run_id = int(cur.fetchone()[0])
            tmap = ensure_symbols(cur, symbols)
            for t in symbols:
                sid = tmap.get(str(t))
                if sid is None:
                    continue
                meta = cmap.get(str(t), {})
                cur.execute(sql, symbol_classification_upsert_tuple(meta, sid, as_of, source))
                n += 1
            cur.execute(
                """
                UPDATE ingestion_runs
                SET finished_at = now(), rows_upserted = %s, status = 'ok'
                WHERE id = %s
                """,
                (n, run_id),
            )
        conn.commit()
    print(f"ingest_classifications: upserted {n} rows ({source}, as_of={as_of})")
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

    p_ohlcv = sub.add_parser(
        "ingest-ohlcv",
        help="Download OHLCV (yfinance, Alpha Vantage, Tiingo, or Alpaca) and upsert ohlcv_bars",
    )
    sym_grp = p_ohlcv.add_mutually_exclusive_group(required=True)
    sym_grp.add_argument(
        "--symbols",
        default=None,
        help="Space or comma separated tickers (mutually exclusive with --symbols-from-db)",
    )
    sym_grp.add_argument(
        "--symbols-from-db",
        action="store_true",
        help="Ingest all is_alpaca_tradable tickers in the symbols table (see --db-limit / --db-offset)",
    )
    p_ohlcv.add_argument("--start", required=True)
    p_ohlcv.add_argument("--end", required=True)
    p_ohlcv.add_argument(
        "--source",
        default="yfinance",
        help="Stored in ohlcv_bars.source; default becomes alphavantage when --provider alphavantage",
    )
    p_ohlcv.add_argument(
        "--provider",
        choices=["yfinance", "alphavantage", "tiingo", "alpaca"],
        default="yfinance",
        help="Market data API (alphavantage/tiingo: daily only; alpaca: SHUNYA_ALPACA_BAR_FEED feed, "
        "split/dividend adjusted per SHUNYA_ALPACA_BAR_ADJUSTMENT; set API keys per provider)",
    )
    p_ohlcv.add_argument(
        "--alpaca-max-missing-fraction",
        type=float,
        default=0.2,
        help="alpaca: skip (not fail) symbols without bars while at most this fraction is missing",
    )
    p_ohlcv.add_argument(
        "--av-outputsize",
        choices=["compact", "full"],
        default="compact",
        help="Alpha Vantage TIME_SERIES_DAILY outputsize; full requires premium per AV docs",
    )
    p_ohlcv.add_argument(
        "--av-delay-seconds",
        type=float,
        default=12.0,
        help="Pause between Alpha Vantage symbol requests (default 12s ~ 5/min free tier)",
    )
    p_ohlcv.add_argument(
        "--tiingo-delay-seconds",
        type=float,
        default=0.0,
        help="Pause between Tiingo symbol requests (default 0; use for large batches under quotas)",
    )
    p_ohlcv.add_argument(
        "--db-limit",
        type=int,
        default=None,
        help="With --symbols-from-db: max number of tickers to process",
    )
    p_ohlcv.add_argument(
        "--db-offset",
        type=int,
        default=0,
        help="With --symbols-from-db: skip first N tickers (ordered)",
    )
    p_ohlcv.add_argument("--insecure-curl", action="store_true", help="Use curl_cffi session verify=False")
    p_ohlcv.add_argument("--bar-unit", default=None, help="Override BarUnit name e.g. DAYS")
    p_ohlcv.add_argument("--bar-step", type=int, default=1)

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

    p_f = sub.add_parser("ingest-fundamentals", help="Fetch fundamentals and upsert fundamentals_field_values")
    p_f.add_argument("--symbols", required=True)
    p_f.add_argument("--start", required=True)
    p_f.add_argument("--end", required=True)
    p_f.add_argument("--source", default="yfinance_statements")
    p_f.add_argument("--provider", default="yfinance", choices=["yfinance"])
    p_f.add_argument("--yearly", action="store_true", help="Use yearly statements instead of quarterly")
    p_f.add_argument("--fields", default="", help="Optional space-separated subset; default all FUNDAMENTAL_FIELDS")
    p_f.add_argument("--insecure-curl", action="store_true")

    p_c = sub.add_parser("ingest-classifications", help="Fetch yfinance sector/industry into symbol_classifications")
    p_c.add_argument("--symbols", required=True)
    p_c.add_argument("--source", default="yfinance")
    p_c.add_argument("--insecure-curl", action="store_true")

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
    if args.cmd == "ingest-ohlcv":
        return cmd_ingest_ohlcv(args)
    if args.cmd == "ingest-fundamentals":
        return cmd_ingest_fundamentals(args)
    if args.cmd == "ingest-classifications":
        return cmd_ingest_classifications(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
