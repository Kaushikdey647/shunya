"""Postgres queue and results for ``api_backtest_jobs``."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, UTC
from typing import Any
from uuid import UUID

from sqlalchemy import Boolean, RowMapping, delete, false, func, insert, literal, select, update
from sqlalchemy.dialects.postgresql import JSONB

from api.repositories.ids import parse_uuid
from api.schemas import BacktestCreate, BacktestJobOut
from shunya.db.engine import connect
from shunya.db.models import ApiAlpha, ApiBacktestJob as J
from shunya.enums import JobStatus

_DELETE_BATCH_MAX = 200


def _payload_text(key: str):
    """``request_payload ->> key`` with empty strings as NULL."""
    return func.nullif(J.request_payload[key].astext, "")


_JOB_SELECT = (
    select(
        J.id,
        J.alpha_id,
        J.status,
        J.error_message,
        J.error_code,
        J.result_summary,
        J.created_at,
        J.started_at,
        J.finished_at,
        J.suite_id,
        J.scenario_key,
        ApiAlpha.name.label("alpha_name"),
        _payload_text("index_code").label("index_code"),
        _payload_text("universe_id").label("universe_id"),
        func.coalesce(J.request_payload["include_test_period_in_results"].astext.cast(Boolean), false()).label(
            "include_test_period_in_results"
        ),
    )
    .select_from(J)
    .outerjoin(ApiAlpha, ApiAlpha.id == J.alpha_id)
)


def _job_row_to_out(row: RowMapping) -> BacktestJobOut:
    """Map a ``_JOB_SELECT`` row to ``BacktestJobOut``."""
    return BacktestJobOut(
        id=str(row["id"]),
        alpha_id=str(row["alpha_id"]),
        alpha_name=row["alpha_name"],
        index_code=row["index_code"],
        universe_id=row["universe_id"],
        include_test_period_in_results=bool(row["include_test_period_in_results"]),
        status=row["status"],
        error_message=row["error_message"],
        error_code=row["error_code"],
        result_summary=row["result_summary"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        suite_id=str(row["suite_id"]) if row["suite_id"] else None,
        scenario_key=row["scenario_key"],
    )


def job_values(payload: BacktestCreate, alpha_snapshot: dict[str, Any]) -> dict[str, Any]:
    """Column values of a queued job; the alpha is frozen so later edits don't change what it runs."""
    return {
        "alpha_id": UUID(payload.alpha_id),
        "status": JobStatus.QUEUED.value,
        "request_payload": payload.model_dump(mode="json"),
        "alpha_snapshot": alpha_snapshot,
    }


def insert_job(payload: BacktestCreate, alpha_snapshot: dict[str, Any]) -> BacktestJobOut:
    """Enqueue a backtest, or return the queued / running job that already runs the same request and code."""
    values = job_values(payload, alpha_snapshot)
    same = (
        select(J.id)
        .where(
            J.alpha_id == values["alpha_id"],
            J.suite_id.is_(None),
            J.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]),
            J.request_payload == literal(values["request_payload"], JSONB),
            J.alpha_snapshot == literal(alpha_snapshot, JSONB),
        )
        .limit(1)
    )
    with connect() as conn:
        job_id = conn.scalar(same) or conn.execute(insert(J).values(**values).returning(J.id)).scalar_one()
    enriched = get_job(str(job_id))
    if enriched is None:
        raise RuntimeError("insert_job: row missing after insert")
    return enriched


def list_jobs(
    *,
    limit: int = 50,
    offset: int = 0,
    alpha_id: str | None = None,
    status: str | None = None,
) -> list[BacktestJobOut]:
    """List jobs with optional ``alpha_id`` and ``status`` filters."""
    stmt = _JOB_SELECT
    if alpha_id:
        uid = parse_uuid(alpha_id)
        if uid is None:
            return []
        stmt = stmt.where(J.alpha_id == uid)
    if status:
        stmt = stmt.where(J.status == status)
    stmt = stmt.order_by(J.created_at.desc()).limit(limit).offset(offset)
    with connect() as conn:
        return [_job_row_to_out(r) for r in conn.execute(stmt).mappings()]


def get_job(job_id: str) -> BacktestJobOut | None:
    """Fetch one job joined to alpha name, or ``None`` for bad UUID."""
    uid = parse_uuid(job_id)
    if uid is None:
        return None
    with connect() as conn:
        row = conn.execute(_JOB_SELECT.where(J.id == uid)).mappings().first()
    return _job_row_to_out(row) if row else None


def claim_next_queued_job() -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """Atomically set one queued job to running; return (job_id, request_payload, alpha_snapshot) or None."""
    oldest_queued = (
        select(J.id)
        .where(J.status == JobStatus.QUEUED.value)
        .order_by(J.created_at.asc())
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    stmt = (
        update(J)
        .where(J.id == oldest_queued)
        .values(status=JobStatus.RUNNING.value, started_at=func.now())
        .returning(J.id, J.request_payload, J.alpha_snapshot)
    )
    with connect() as conn:
        row = conn.execute(stmt).first()
    if not row:
        return None
    return str(row.id), dict(row.request_payload), dict(row.alpha_snapshot or {})


def mark_job_succeeded(job_id: str, result: dict[str, Any], summary: dict[str, Any]) -> None:
    """Store ``result_payload`` and ``result_summary`` and clear error fields."""
    append_job_log(job_id, "Finished successfully.")
    stmt = (
        update(J)
        .where(J.id == UUID(job_id))
        .values(
            status=JobStatus.SUCCEEDED.value,
            result_payload=result,
            result_summary=summary,
            error_message=None,
            error_code=None,
            finished_at=func.now(),
        )
    )
    with connect() as conn:
        conn.execute(stmt)


def mark_job_failed(job_id: str, message: str, error_code: str | None = None) -> None:
    """Set status ``failed`` with truncated message and optional ``error_code``."""
    append_job_log(job_id, "FAILED: " + message[:1200])
    stmt = (
        update(J)
        .where(J.id == UUID(job_id))
        .values(
            status=JobStatus.FAILED.value,
            error_message=message[:8000],
            error_code=error_code,
            finished_at=func.now(),
        )
    )
    with connect() as conn:
        conn.execute(stmt)


def append_job_log(job_id: str, message: str) -> None:
    """Append one structured line to ``execution_log`` (JSON array of {ts, message})."""
    uid = parse_uuid(job_id)
    if uid is None:
        return
    entry = [{"ts": datetime.now(UTC).isoformat(), "message": message[:4000]}]
    stmt = update(J).where(J.id == uid).values(execution_log=J.execution_log.op("||")(literal(entry, JSONB)))
    with connect() as conn:
        conn.execute(stmt)


def get_job_logs(job_id: str) -> list[dict[str, Any]]:
    """Return parsed ``execution_log`` entries as ``{ts, message}`` dicts."""
    uid = parse_uuid(job_id)
    if uid is None:
        return []
    with connect() as conn:
        raw = conn.scalar(select(J.execution_log).where(J.id == uid))
    if not isinstance(raw, list):
        return []
    return [
        {"ts": str(item.get("ts", "")), "message": str(item["message"])}
        for item in raw
        if isinstance(item, dict) and "message" in item
    ]


def delete_job(job_id: str) -> bool:
    """Delete one job row by id when UUID is valid."""
    uid = parse_uuid(job_id)
    if uid is None:
        return False
    with connect() as conn:
        return conn.execute(delete(J).where(J.id == uid)).rowcount > 0


def delete_jobs_by_ids(job_ids: Sequence[str]) -> int:
    """Delete jobs by id. Skips strings that are not valid UUIDs. At most ``_DELETE_BATCH_MAX`` ids."""
    parsed = list(dict.fromkeys(u for u in map(parse_uuid, job_ids) if u is not None))
    if len(parsed) > _DELETE_BATCH_MAX:
        raise ValueError("delete_batch_too_large")
    if not parsed:
        return 0
    with connect() as conn:
        return int(conn.execute(delete(J).where(J.id.in_(parsed))).rowcount)


def get_result_payload(job_id: str) -> dict[str, Any] | None:
    """Return ``result_payload`` only when job status is ``succeeded``."""
    uid = parse_uuid(job_id)
    if uid is None:
        return None
    with connect() as conn:
        row = conn.execute(select(J.status, J.result_payload).where(J.id == uid)).first()
    if not row or row.status != JobStatus.SUCCEEDED:
        return None
    return dict(row.result_payload) if row.result_payload else None


def reconcile_stale_running_jobs() -> None:
    """Mark every ``running`` job failed with ``BACKTEST_JOB_SERVER_RESTART`` after API restart."""
    stmt = (
        update(J)
        .where(J.status == JobStatus.RUNNING.value)
        .values(
            status=JobStatus.FAILED.value,
            error_message="Server restarted while job was running.",
            error_code="BACKTEST_JOB_SERVER_RESTART",
            finished_at=func.now(),
        )
    )
    with connect() as conn:
        conn.execute(stmt)
