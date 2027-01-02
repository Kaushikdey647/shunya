"""Stored-bar coverage and UI-driven download (Alpaca ingest) jobs."""

from __future__ import annotations

import asyncio
from datetime import date

from fastapi import APIRouter, Query, status

from api.coverage import coverage_gaps
from api.repositories import ingest_jobs as repo
from api.schemas import CoverageOut, DownloadCreate, IngestJobOut
from shunya.data.market_data.settings import market_data_settings
from shunya.enums import BarDataset
from shunya.errors import ErrorCode, ShunyaError

router = APIRouter(tags=["downloads"])


@router.get("/data/coverage", response_model=CoverageOut)
async def get_coverage(
    tickers: str = Query(..., description="Comma separated tickers"),
    start: date = Query(..., description="YYYY-MM-DD, inclusive"),
    end: date = Query(..., description="YYYY-MM-DD, inclusive"),
    dataset: BarDataset = BarDataset.DAILY,
) -> CoverageOut:
    """Uncovered ranges per ticker: what ingest has not attempted yet (closed sessions, SIP era)."""
    syms = sorted({t.strip().upper() for t in tickers.split(",") if t.strip()})
    if not syms:
        raise ShunyaError("tickers must be non-empty", code=ErrorCode.VALIDATION_ERROR, http_status=400)
    gaps = await asyncio.to_thread(coverage_gaps, syms, start, end, dataset)
    return CoverageOut(
        complete=not gaps,
        missing={t: [[a.isoformat(), b.isoformat()] for a, b in g] for t, g in gaps.items()},
    )


@router.post("/downloads", response_model=IngestJobOut, status_code=status.HTTP_201_CREATED)
def create_download(body: DownloadCreate) -> IngestJobOut:
    """Queue a download, or return the queued / running job that already covers the request."""
    feed = market_data_settings().stored_feed
    existing = repo.find_active_job(body.tickers, body.start, body.end, feed, body.dataset)
    if existing is not None:
        return existing
    return repo.insert_job(body.tickers, body.start, body.end, feed, body.dataset)


@router.get("/downloads", response_model=list[IngestJobOut])
def list_downloads(limit: int = Query(default=50, ge=1, le=200)) -> list[IngestJobOut]:
    """Most recent download jobs first."""
    return repo.list_jobs(limit=limit)


@router.get("/downloads/{job_id}", response_model=IngestJobOut)
def get_download(job_id: str) -> IngestJobOut:
    """One download job with progress counters."""
    job = repo.get_job(job_id)
    if job is None:
        raise ShunyaError("Download job not found.", code=ErrorCode.INGEST_JOB_NOT_FOUND, http_status=404)
    return job
