"""Postgres queue and progress for ``api_ingest_jobs`` (UI downloads)."""
from __future__ import annotations

from datetime import date
from uuid import UUID

from sqlalchemy import RowMapping, func, insert, select, update

from api.repositories.ids import parse_uuid
from api.schemas import IngestJobOut
from shunya.db.engine import connect
from shunya.db.models import ApiIngestJob as J
from shunya.enums import BarDataset, Feed, JobStatus


def _row_to_out(row: RowMapping) -> IngestJobOut:
    return IngestJobOut(
        id=str(row["id"]),
        status=row["status"],
        tickers=list(row["tickers"]),
        start=row["start_date"],
        end=row["end_date"],
        feed=row["feed"],
        dataset=row["dataset"],
        phase=row["phase"],
        total_symbols=int(row["total_symbols"]),
        done_symbols=int(row["done_symbols"]),
        bars_written=int(row["bars_written"]),
        error_message=row["error_message"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
    )


def _one(stmt) -> IngestJobOut | None:
    with connect() as conn:
        row = conn.execute(stmt).mappings().first()
    return _row_to_out(row) if row else None


def find_active_job(tickers: list[str], start: date, end: date, feed: Feed, dataset: BarDataset) -> IngestJobOut | None:
    """A queued / running job whose tickers and range contain the request, if any."""
    return _one(
        select(J)
        .where(
            J.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]),
            J.feed == feed,
            J.dataset == dataset,
            J.tickers.contains(tickers),
            J.start_date <= start,
            J.end_date >= end,
        )
        .order_by(J.created_at.asc())
        .limit(1)
    )


def insert_job(tickers: list[str], start: date, end: date, feed: Feed, dataset: BarDataset) -> IngestJobOut:
    """Enqueue a download with status ``queued``."""
    out = _one(
        insert(J)
        .values(
            status=JobStatus.QUEUED.value,
            tickers=tickers,
            start_date=start,
            end_date=end,
            feed=feed,
            dataset=dataset,
            total_symbols=len(tickers),
        )
        .returning(*J.__table__.c)
    )
    if out is None:
        raise RuntimeError("insert_job: INSERT did not return a row")
    return out


def list_jobs(*, limit: int = 50) -> list[IngestJobOut]:
    """Most recent jobs first."""
    with connect() as conn:
        rows = conn.execute(select(J).order_by(J.created_at.desc()).limit(limit)).mappings()
        return [_row_to_out(r) for r in rows]


def get_job(job_id: str) -> IngestJobOut | None:
    """One job, or ``None`` for an unknown / malformed id."""
    uid = parse_uuid(job_id)
    return _one(select(J).where(J.id == uid)) if uid else None


def claim_next_queued_job() -> IngestJobOut | None:
    """Atomically set the oldest queued job to running."""
    oldest_queued = (
        select(J.id)
        .where(J.status == JobStatus.QUEUED.value)
        .order_by(J.created_at.asc())
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    return _one(
        update(J)
        .where(J.id == oldest_queued)
        .values(status=JobStatus.RUNNING.value, started_at=func.now())
        .returning(*J.__table__.c)
    )


def update_progress(
    job_id: str,
    *,
    phase: str | None = None,
    done_symbols: int | None = None,
    total_symbols: int | None = None,
    bars_written: int | None = None,
) -> None:
    """Set the given progress fields; ``None`` keeps the stored value."""
    given = {"phase": phase, "done_symbols": done_symbols, "total_symbols": total_symbols, "bars_written": bars_written}
    values = {k: v for k, v in given.items() if v is not None}
    if not values:
        return
    with connect() as conn:
        conn.execute(update(J).where(J.id == UUID(job_id)).values(**values))


def mark_job_succeeded(job_id: str) -> None:
    """Status ``succeeded``, phase ``done``."""
    with connect() as conn:
        conn.execute(
            update(J)
            .where(J.id == UUID(job_id))
            .values(status=JobStatus.SUCCEEDED.value, phase="done", error_message=None, finished_at=func.now())
        )


def mark_job_failed(job_id: str, message: str) -> None:
    """Status ``failed`` with a truncated message; the phase shows where it stopped."""
    with connect() as conn:
        conn.execute(
            update(J)
            .where(J.id == UUID(job_id))
            .values(status=JobStatus.FAILED.value, error_message=message[:8000], finished_at=func.now())
        )


def reconcile_stale_running_jobs() -> None:
    """Fail every ``running`` job after an API restart (the worker is in-process)."""
    with connect() as conn:
        conn.execute(
            update(J)
            .where(J.status == JobStatus.RUNNING.value)
            .values(
                status=JobStatus.FAILED.value,
                error_message="Server restarted while the download was running.",
                finished_at=func.now(),
            )
        )
