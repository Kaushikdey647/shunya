"""Postgres queue and progress for ``api_ingest_jobs`` (UI downloads)."""
from __future__ import annotations

from datetime import date
from typing import Any, Optional
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from api.db import resolve_database_url
from api.schemas.models import IngestJobOut
from shunya.enums import Feed

_COLUMNS = """
    id, status, tickers, start_date, end_date, feed, phase, total_symbols, done_symbols, bars_written,
    error_message, created_at, started_at, finished_at
"""


def _row_to_out(row: dict[str, Any]) -> IngestJobOut:
    return IngestJobOut(
        id=str(row["id"]),
        status=row["status"],
        tickers=list(row["tickers"]),
        start=row["start_date"],
        end=row["end_date"],
        feed=row["feed"],
        phase=row["phase"],
        total_symbols=int(row["total_symbols"]),
        done_symbols=int(row["done_symbols"]),
        bars_written=int(row["bars_written"]),
        error_message=row.get("error_message"),
        created_at=row["created_at"],
        started_at=row.get("started_at"),
        finished_at=row.get("finished_at"),
    )


def find_active_job(tickers: list[str], start: date, end: date, feed: Feed) -> Optional[IngestJobOut]:
    """A queued / running job whose tickers and range contain the request, if any."""
    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"""
                SELECT {_COLUMNS} FROM api_ingest_jobs
                WHERE status IN ('queued', 'running') AND feed = %s
                  AND tickers @> %s AND start_date <= %s AND end_date >= %s
                ORDER BY created_at ASC LIMIT 1
                """,
                (feed, tickers, start, end),
            )
            row = cur.fetchone()
    return _row_to_out(row) if row else None


def insert_job(tickers: list[str], start: date, end: date, feed: Feed) -> IngestJobOut:
    """Enqueue a download with status ``queued``."""
    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"""
                INSERT INTO api_ingest_jobs (status, tickers, start_date, end_date, feed, total_symbols)
                VALUES ('queued', %s, %s, %s, %s, %s)
                RETURNING {_COLUMNS}
                """,
                (tickers, start, end, feed, len(tickers)),
            )
            row = cur.fetchone()
        conn.commit()
    if row is None:
        raise RuntimeError("insert_job: INSERT did not return a row")
    return _row_to_out(row)


def list_jobs(*, limit: int = 50) -> list[IngestJobOut]:
    """Most recent jobs first."""
    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(f"SELECT {_COLUMNS} FROM api_ingest_jobs ORDER BY created_at DESC LIMIT %s", (limit,))
            rows = cur.fetchall()
    return [_row_to_out(r) for r in rows]


def get_job(job_id: str) -> Optional[IngestJobOut]:
    """One job, or ``None`` for an unknown / malformed id."""
    try:
        UUID(job_id)
    except ValueError:
        return None
    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(f"SELECT {_COLUMNS} FROM api_ingest_jobs WHERE id = %s", (job_id,))
            row = cur.fetchone()
    return _row_to_out(row) if row else None


def claim_next_queued_job() -> Optional[IngestJobOut]:
    """Atomically set the oldest queued job to running."""
    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"""
                WITH c AS (
                    SELECT id FROM api_ingest_jobs WHERE status = 'queued'
                    ORDER BY created_at ASC LIMIT 1 FOR UPDATE SKIP LOCKED
                )
                UPDATE api_ingest_jobs j SET status = 'running', started_at = now()
                FROM c WHERE j.id = c.id
                RETURNING {", ".join("j." + c.strip() for c in _COLUMNS.split(","))}
                """
            )
            row = cur.fetchone()
        conn.commit()
    return _row_to_out(row) if row else None


def update_progress(
    job_id: str,
    *,
    phase: Optional[str] = None,
    done_symbols: Optional[int] = None,
    total_symbols: Optional[int] = None,
    bars_written: Optional[int] = None,
) -> None:
    """Set the given progress fields; ``None`` keeps the stored value."""
    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE api_ingest_jobs SET
                    phase = COALESCE(%s, phase),
                    done_symbols = COALESCE(%s, done_symbols),
                    total_symbols = COALESCE(%s, total_symbols),
                    bars_written = COALESCE(%s, bars_written)
                WHERE id = %s
                """,
                (phase, done_symbols, total_symbols, bars_written, job_id),
            )
        conn.commit()


def mark_job_succeeded(job_id: str) -> None:
    """Status ``succeeded``, phase ``done``."""
    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE api_ingest_jobs
                SET status = 'succeeded', phase = 'done', error_message = NULL, finished_at = now()
                WHERE id = %s
                """,
                (job_id,),
            )
        conn.commit()


def mark_job_failed(job_id: str, message: str) -> None:
    """Status ``failed`` with a truncated message; the phase shows where it stopped."""
    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE api_ingest_jobs SET status = 'failed', error_message = %s, finished_at = now() WHERE id = %s",
                (message[:8000], job_id),
            )
        conn.commit()


def reconcile_stale_running_jobs() -> None:
    """Fail every ``running`` job after an API restart (the worker is in-process)."""
    with psycopg.connect(resolve_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE api_ingest_jobs
                SET status = 'failed', error_message = 'Server restarted while the download was running.',
                    finished_at = now()
                WHERE status = 'running'
                """
            )
        conn.commit()
