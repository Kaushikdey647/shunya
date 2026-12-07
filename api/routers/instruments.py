"""Instrument search, Alpaca news, and OHLCV resolution."""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from api.schemas.models import (
    InstrumentOhlcvResponse,
    InstrumentSearchResponse,
    InstrumentTickerNewsResponse,
)
from api.services.instrument_news import fetch_ticker_news
from api.services.instrument_ohlcv import resolve_instrument_ohlcv_sync
from api.services.instrument_search import search_instruments_from_db
from api.services.market_exceptions import MarketProviderError
from api.services.market_symbols import normalize_market_symbol

_log = logging.getLogger(__name__)

router = APIRouter(prefix="/instruments", tags=["instruments"])

ALLOWED_INTERVALS = frozenset({"1d", "1wk", "1mo"})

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


@router.get("/search", response_model=InstrumentSearchResponse)
async def get_instrument_search(
    q: str = Query(..., min_length=1, max_length=MAX_SEARCH_LEN),
) -> InstrumentSearchResponse:
    """Search cached ``symbols`` (SEC + Alpaca assets) by ticker or name."""
    query = q.strip()
    if not query:
        raise HTTPException(status_code=400, detail="q is required")
    return await asyncio.to_thread(search_instruments_from_db, query)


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
    interval: Literal["1d", "1wk", "1mo"] = Query("1d", description="Daily bars, or weekly / monthly aggregates of them."),
    period: Literal["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"] = Query(
        "1y"
    ),
) -> InstrumentOhlcvResponse:
    """Stored Alpaca daily bars only; DATA_INCOMPLETE (409) when the period is not fully ingested."""
    sym = _normalize_symbol(symbol)
    if interval not in ALLOWED_INTERVALS:
        raise HTTPException(status_code=400, detail="invalid interval")
    if period not in ALLOWED_PERIODS:
        raise HTTPException(status_code=400, detail="invalid period")

    return await asyncio.to_thread(resolve_instrument_ohlcv_sync, sym, interval, period)
