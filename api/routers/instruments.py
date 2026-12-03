"""Instrument search, Alpaca news, and OHLCV resolution."""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

from api.schemas.models import (
    IngestionRunOut,
    InstrumentOhlcvResponse,
    InstrumentSearchResponse,
    InstrumentTickerNewsResponse,
)
from api.services.instrument_news import fetch_ticker_news
from api.services.instrument_ohlcv import PendingOhlcvWriteback, resolve_instrument_ohlcv_sync
from api.services.instrument_search import search_instruments_from_db
from api.services.market_exceptions import MarketProviderError
from api.services.market_symbols import normalize_market_symbol
from shunya.data.timescale.ohlcv_writeback import (
    create_deferred_ingestion_run_sync,
    get_ingestion_run_sync,
    replace_ohlcv_range_sync,
)

_log = logging.getLogger(__name__)

router = APIRouter(prefix="/instruments", tags=["instruments"])

ALLOWED_INTERVALS = frozenset(
    {
        "1m",
        "2m",
        "5m",
        "15m",
        "30m",
        "60m",
        "90m",
        "1h",
        "1d",
        "5d",
        "1wk",
        "1mo",
        "3mo",
    }
)

ALLOWED_PERIODS = frozenset(
    {
        "1d",
        "5d",
        "1mo",
        "3mo",
        "6mo",
        "1y",
        "2y",
        "5y",
        "10y",
        "ytd",
        "max",
    }
)

MAX_SEARCH_LEN = 64


def _normalize_symbol(raw: str) -> str:
    try:
        return normalize_market_symbol(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid symbol") from exc


def _deferred_replace_task(pw: PendingOhlcvWriteback, run_id: int) -> None:
    replace_ohlcv_range_sync(
        pw.dsn,
        symbol=pw.symbol,
        interval_key=pw.interval_key,
        source=pw.source,
        start_inclusive=pw.start_inclusive,
        end_exclusive=pw.end_exclusive,
        ohlcv_df=pw.ohlcv_df,
        ingestion_run_id=run_id,
    )


@router.get("/search", response_model=InstrumentSearchResponse)
async def get_instrument_search(
    q: str = Query(..., min_length=1, max_length=MAX_SEARCH_LEN),
) -> InstrumentSearchResponse:
    """Search cached ``symbols`` (SEC + Alpaca assets) by ticker or name."""
    query = q.strip()
    if not query:
        raise HTTPException(status_code=400, detail="q is required")
    return await asyncio.to_thread(search_instruments_from_db, query)


@router.get("/ingestion-runs/{run_id}", response_model=IngestionRunOut)
async def get_ingestion_run(run_id: int) -> IngestionRunOut:
    """Loads one Timescale ingestion_runs row by id."""
    if run_id < 1:
        raise HTTPException(status_code=400, detail="invalid run id")
    try:
        from shunya.data.timescale.dbutil import get_database_url

        dsn = get_database_url()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="database not configured") from exc

    row = await asyncio.to_thread(get_ingestion_run_sync, dsn, run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="ingestion run not found")
    return IngestionRunOut(**row)


@router.get("/{symbol}/news", response_model=InstrumentTickerNewsResponse)
async def get_instrument_news(
    symbol: str,
    limit: int = Query(40, ge=1, le=100),
) -> InstrumentTickerNewsResponse:
    """Returns ticker news from Alpaca News."""
    sym = _normalize_symbol(symbol)
    try:
        return await asyncio.to_thread(fetch_ticker_news, sym, limit)
    except MarketProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc) or "news provider unavailable") from exc


@router.get("/{symbol}/ohlcv", response_model=InstrumentOhlcvResponse)
async def get_instrument_ohlcv(
    symbol: str,
    background_tasks: BackgroundTasks,
    interval: Literal[
        "1m",
        "2m",
        "5m",
        "15m",
        "30m",
        "60m",
        "90m",
        "1h",
        "1d",
        "5d",
        "1wk",
        "1mo",
        "3mo",
    ] = Query("1d"),
    period: Literal["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"] = Query(
        "1y"
    ),
    defer_storage: bool = Query(False, description="If true, queue Timescale writeback and poll ingestion-runs"),
    route: str = Query(
        "auto",
        description="Market route: auto, best_effort, or explicit upstream (alpaca_sip, alpaca_iex, …).",
    ),
) -> InstrumentOhlcvResponse:
    """Resolves OHLCV with optional deferred Timescale writeback job."""
    sym = _normalize_symbol(symbol)
    if interval not in ALLOWED_INTERVALS:
        raise HTTPException(status_code=400, detail="invalid interval")
    if period not in ALLOWED_PERIODS:
        raise HTTPException(status_code=400, detail="invalid period")

    result = await asyncio.to_thread(
        resolve_instrument_ohlcv_sync, sym, interval, period, defer_storage=defer_storage, route=route
    )

    if result.pending_deferred_writeback is not None:
        pw = result.pending_deferred_writeback
        params = {
            "symbol": pw.symbol,
            "interval": pw.interval_key,
            "start": pw.start_inclusive.isoformat(),
            "end_exclusive": pw.end_exclusive.isoformat(),
        }
        run_id = await asyncio.to_thread(
            create_deferred_ingestion_run_sync,
            pw.dsn,
            source=pw.source,
            job="api_ohlcv_replace",
            params=params,
        )
        background_tasks.add_task(_deferred_replace_task, pw, run_id)
        return result.response.model_copy(update={"storage_job_id": run_id})

    return result.response
