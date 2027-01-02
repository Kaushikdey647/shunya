"""Stored-bar coverage checks: raise ``DATA_INCOMPLETE`` so the UI can offer a download."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any
from collections.abc import Sequence

from shunya.db.engine import connect
from shunya.data.market_data.settings import market_data_settings
from shunya.data.timescale.alpaca_ingest import missing_coverage
from shunya.enums import BarDataset, ExecutionMode
from shunya.errors import ErrorCode, ShunyaError


def coverage_gaps(
    tickers: Sequence[str], start: date, end: date, dataset: BarDataset = BarDataset.DAILY
) -> dict[str, list[tuple[date, date]]]:
    """``ticker -> uncovered [start, end]`` ranges (inclusive) for the stored feed."""
    with connect() as conn:
        return missing_coverage(conn, tickers, start, end, feed=market_data_settings().stored_feed, dataset=dataset)


def incomplete_fields(gaps: dict[str, list[tuple[date, date]]], dataset: BarDataset = BarDataset.DAILY) -> dict[str, Any]:
    """Error ``fields``: the download request that fills every gap, plus the gaps per ticker."""
    return {
        "dataset": dataset.value,
        "tickers": sorted(gaps),
        "start": min(a for g in gaps.values() for a, _ in g).isoformat(),
        "end": max(b for g in gaps.values() for _, b in g).isoformat(),
        "missing": {t: [[a.isoformat(), b.isoformat()] for a, b in g] for t, g in gaps.items()},
    }


def require_coverage(
    tickers: Sequence[str], start: date, end_exclusive: date, *, mode: ExecutionMode = ExecutionMode.OPEN
) -> None:
    """Raise ``DATA_INCOMPLETE`` (409) when stored bars do not cover ``[start, end_exclusive)``.

    ``close`` mode also needs the pre-close bars; daily gaps are reported first.
    """
    datasets = [BarDataset.DAILY] + ([BarDataset.PRECLOSE] if mode is ExecutionMode.CLOSE else [])
    for dataset in datasets:
        gaps = coverage_gaps(tickers, start, end_exclusive - timedelta(days=1), dataset)
        if not gaps:
            continue
        n = len(gaps)
        kind = "Stored pre-close bars" if dataset is BarDataset.PRECLOSE else "Stored bars"
        raise ShunyaError(
            f"{kind} are incomplete for {n} ticker{'s' if n != 1 else ''}; download the missing data.",
            code=ErrorCode.DATA_INCOMPLETE,
            http_status=409,
            context=incomplete_fields(gaps, dataset),
        )
