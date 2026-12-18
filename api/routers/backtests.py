"""Backtest job enqueue, listing, logs, and result payloads."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, Query, status

from datetime import date

from api.backtest_resolve import resolve_index_backtest_if_needed
from api.backtest_windows import normalize_backtest_create
from api.coverage import require_coverage
from api.index_universe import constituent_tickers as index_tickers
from api.universe_resolve import resolve_universe_backtest_if_needed
from api.repositories import alphas as alphas_repo
from api.repositories import backtests as jobs_repo
from api.repositories import universes as universes_repo
from api.services.notify_background import schedule_notification
from api.schemas.models import (
    BacktestCreate,
    BacktestJobOut,
    BacktestJobsDeleteBatchOut,
    BacktestJobsDeleteBatchRequest,
    BacktestLogLineOut,
)
from shunya.enums import JobStatus
from shunya.errors import ErrorCode, ShunyaError

router = APIRouter(prefix="/backtests", tags=["backtests"])


def _requested_tickers(body: BacktestCreate) -> list[str]:
    """Members (index, universe or explicit list) plus the benchmark, before resolution."""
    if body.index_code and body.index_code.strip():
        tickers = index_tickers(body.index_code)
    elif body.universe_id and body.universe_id.strip():
        tickers = universes_repo.constituent_tickers(body.universe_id.strip())
    else:
        tickers = list(body.fin_ts.ticker_list)
    bench = (body.benchmark_ticker or "").strip()
    return tickers + [bench] if bench else tickers


@router.post("", response_model=BacktestJobOut, status_code=status.HTTP_201_CREATED)
def enqueue_backtest(body: BacktestCreate, background_tasks: BackgroundTasks) -> BacktestJobOut:
    """Checks stored-bar coverage (DATA_INCOMPLETE), resolves universe/index, inserts a queued job."""
    if alphas_repo.get_alpha_raw(body.alpha_id) is None:
        raise ShunyaError("Alpha not found.", code=ErrorCode.ALPHA_NOT_FOUND, http_status=404)
    body = normalize_backtest_create(body)
    tickers = _requested_tickers(body)
    if tickers:
        require_coverage(
            tickers, date.fromisoformat(body.fin_ts.start_date), date.fromisoformat(body.fin_ts.end_date)
        )
    resolved = resolve_universe_backtest_if_needed(resolve_index_backtest_if_needed(body))
    out = jobs_repo.insert_job(resolved)
    label = out.alpha_name or out.alpha_id
    schedule_notification(
        background_tasks,
        level="info",
        title="Backtest queued",
        message=f'Backtest queued for "{label}" (job {out.id}).',
        code="backtest.queued",
        context={"job_id": out.id, "alpha_id": out.alpha_id},
    )
    return out


@router.get("", response_model=list[BacktestJobOut])
def list_backtests(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    alpha_id: Optional[str] = None,
    status_filter: Optional[str] = Query(default=None, alias="status"),
) -> list[BacktestJobOut]:
    """Lists jobs; invalid status filter raises INVALID_STATUS_FILTER."""
    if status_filter is not None and status_filter not in tuple(JobStatus):
        raise ShunyaError(
            "Invalid status filter.",
            code=ErrorCode.INVALID_STATUS_FILTER,
            http_status=400,
        )
    return jobs_repo.list_jobs(limit=limit, offset=offset, alpha_id=alpha_id, status=status_filter)


@router.post("/delete-batch", response_model=BacktestJobsDeleteBatchOut)
def delete_backtests_batch(body: BacktestJobsDeleteBatchRequest, background_tasks: BackgroundTasks) -> BacktestJobsDeleteBatchOut:
    """Deletes up to 200 UUID jobs; DELETE_BATCH_TOO_LARGE when over cap."""
    try:
        deleted = jobs_repo.delete_jobs_by_ids(body.ids)
    except ValueError as exc:
        if str(exc) == "delete_batch_too_large":
            raise ShunyaError(
                "Too many job ids after deduplication (max 200 per request).",
                code=ErrorCode.DELETE_BATCH_TOO_LARGE,
                http_status=400,
            ) from exc
        raise
    if deleted > 0:
        schedule_notification(
            background_tasks,
            level="info",
            title="Backtests deleted",
            message=f"Deleted {deleted} backtest job(s).",
            code="backtest.batch_deleted",
            context={"deleted": deleted},
        )
    return BacktestJobsDeleteBatchOut(deleted=deleted)


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_backtest(job_id: str, background_tasks: BackgroundTasks) -> None:
    """Deletes one job or raises BACKTEST_JOB_NOT_FOUND."""
    ok = jobs_repo.delete_job(job_id)
    if not ok:
        raise ShunyaError("Job not found.", code=ErrorCode.BACKTEST_JOB_NOT_FOUND, http_status=404)
    schedule_notification(
        background_tasks,
        level="info",
        title="Backtest deleted",
        message=f"Deleted backtest job {job_id}.",
        code="backtest.deleted",
        context={"job_id": job_id},
    )


@router.get("/{job_id}", response_model=BacktestJobOut)
def get_backtest(job_id: str) -> BacktestJobOut:
    """Returns job metadata from Postgres."""
    row = jobs_repo.get_job(job_id)
    if row is None:
        raise ShunyaError("Job not found.", code=ErrorCode.BACKTEST_JOB_NOT_FOUND, http_status=404)
    return row


@router.get("/{job_id}/logs", response_model=list[BacktestLogLineOut])
def get_backtest_logs(job_id: str) -> list[BacktestLogLineOut]:
    """Returns log lines when the job exists."""
    if jobs_repo.get_job(job_id) is None:
        raise ShunyaError("Job not found.", code=ErrorCode.BACKTEST_JOB_NOT_FOUND, http_status=404)
    rows = jobs_repo.get_job_logs(job_id)
    return [BacktestLogLineOut(**r) for r in rows]


@router.get("/{job_id}/result")
def get_backtest_result(job_id: str) -> dict[str, Any]:
    """Returns stored result only when job status is succeeded."""
    job = jobs_repo.get_job(job_id)
    if job is None:
        raise ShunyaError("Job not found.", code=ErrorCode.BACKTEST_JOB_NOT_FOUND, http_status=404)
    if job.status is not JobStatus.SUCCEEDED:
        raise ShunyaError(
            f"Job is {job.status}; result available only when succeeded.",
            code=ErrorCode.BACKTEST_RESULT_NOT_READY,
            http_status=409,
        )
    payload = jobs_repo.get_result_payload(job_id)
    if not payload:
        raise ShunyaError(
            "Result payload missing.",
            code=ErrorCode.BACKTEST_RESULT_MISSING,
            http_status=404,
        )
    return {"job_id": job_id, **payload}
