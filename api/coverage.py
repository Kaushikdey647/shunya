"""Stored-bar coverage checks: raise ``DATA_INCOMPLETE`` so the UI can offer a download."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Sequence

import psycopg

from api.db import resolve_database_url
from shunya.data.market_data.settings import market_data_settings
from shunya.data.timescale.alpaca_ingest import missing_coverage
from shunya.errors import ErrorCode, ShunyaError


def coverage_gaps(tickers: Sequence[str], start: date, end: date) -> dict[str, list[tuple[date, date]]]:
    """``ticker -> uncovered [start, end]`` ranges (inclusive) for the stored feed."""
    with psycopg.connect(resolve_database_url()) as conn, conn.cursor() as cur:
        return missing_coverage(cur, tickers, start, end, feed=market_data_settings().stored_feed)


def incomplete_fields(gaps: dict[str, list[tuple[date, date]]]) -> dict[str, Any]:
    """Error ``fields``: the download request that fills every gap, plus the gaps per ticker."""
    return {
        "tickers": sorted(gaps),
        "start": min(a for g in gaps.values() for a, _ in g).isoformat(),
        "end": max(b for g in gaps.values() for _, b in g).isoformat(),
        "missing": {t: [[a.isoformat(), b.isoformat()] for a, b in g] for t, g in gaps.items()},
    }


def require_coverage(tickers: Sequence[str], start: date, end_exclusive: date) -> None:
    """Raise ``DATA_INCOMPLETE`` (409) when stored bars do not cover ``[start, end_exclusive)``."""
    gaps = coverage_gaps(tickers, start, end_exclusive - timedelta(days=1))
    if gaps:
        n = len(gaps)
        raise ShunyaError(
            f"Stored bars are incomplete for {n} ticker{'s' if n != 1 else ''}; download the missing data.",
            code=ErrorCode.DATA_INCOMPLETE,
            http_status=409,
            context=incomplete_fields(gaps),
        )
