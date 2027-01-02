"""Normalize :class:`~api.schemas.BacktestCreate` for index-universe backtests."""

from __future__ import annotations

import logging

from api.index_universe import (
    constituent_tickers,
    index_exists,
    tickers_with_ohlcv_in_window,
    validate_ohlcv_window,
)
from api.schemas import BacktestCreate
from shunya.enums import MarketDataMode
from shunya.errors import ErrorCode, ShunyaError

_log = logging.getLogger(__name__)


def resolve_index_backtest_if_needed(body: BacktestCreate) -> BacktestCreate:
    """
    When ``index_code`` is set: load constituents from Timescale, force Timescale-only ``fin_ts``, and
    validate daily-bar coverage for members (+ ``benchmark_ticker`` when given; otherwise the result
    uses the cap-weighted member benchmark).
    """
    raw_code = body.index_code
    if raw_code is None or not str(raw_code).strip():
        return body

    code = str(raw_code).strip().upper()
    if not index_exists(code):
        raise ShunyaError(
            f"Index {code!r} not found in equity_indexes.",
            code=ErrorCode.BACKTEST_INDEX_NOT_FOUND,
            http_status=404,
        )

    tickers = constituent_tickers(code)
    if not tickers:
        raise ShunyaError(
            (
                f"No symbol_index_membership rows for index {code!r}. "
                "Populate from PyTickerSymbols (no OHLCV required): "
                "`uv run python -m shunya.data.timescale.cli sync-index-memberships` "
                "with DATABASE_URL set (after migrations)."
            ),
            code=ErrorCode.BACKTEST_INDEX_NO_MEMBERS,
            http_status=400,
        )

    start_d = body.fin_ts.start_date
    end_d = body.fin_ts.end_date
    bench = (body.benchmark_ticker or "").strip()

    if bench:
        try:
            validate_ohlcv_window([bench], start_date=start_d, end_date=end_d)
        except ValueError as exc:
            raise ShunyaError(
                (
                    f"Benchmark {bench!r} has no daily bars in the backtest window ({start_d!r} .. {end_d!r}). "
                    f"Ingest it, e.g. `shunya-timescale ingest-bars --symbols {bench} "
                    f"--start {start_d} --end {end_d}`. Original error: {exc}"
                ),
                code=ErrorCode.BACKTEST_INDEX_OHLCV,
                http_status=400,
            ) from exc

    if body.omit_index_members_missing_ohlcv:
        covered = tickers_with_ohlcv_in_window(
            tickers,
            start_date=start_d,
            end_date=end_d,
        )
        dropped = len(tickers) - len(covered)
        if not covered:
            raise ShunyaError(
                (
                    "No index constituents have OHLCV in the backtest window after filtering; "
                    "ingest bars or disable omit_index_members_missing_ohlcv to see the strict error."
                ),
                code=ErrorCode.BACKTEST_INDEX_OHLCV,
                http_status=400,
            )
        if dropped:
            _log.info(
                "Index %s: omitting %d/%d constituents missing OHLCV in [%s, %s)",
                code,
                dropped,
                len(tickers),
                start_d,
                end_d,
            )
        tickers = covered
    else:
        try:
            validate_ohlcv_window(tickers, start_date=start_d, end_date=end_d)
        except ValueError as exc:
            raise ShunyaError(
                str(exc),
                code=ErrorCode.BACKTEST_INDEX_OHLCV,
                http_status=400,
            ) from exc

    ft = body.fin_ts.model_copy(
        update={
            "ticker_list": tickers,
            "market_data_provider": MarketDataMode.TIMESCALE,
        }
    )
    return body.model_copy(
        update={
            "index_code": code,
            "fin_ts": ft,
        }
    )
