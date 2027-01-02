"""Postgres storage of scenario suites and their backtest jobs."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from statistics import median
from typing import Any
from uuid import UUID

from sqlalchemy import RowMapping, delete, func, insert, literal, select
from sqlalchemy.dialects.postgresql import JSONB

from api.repositories.backtests import job_values
from api.repositories.ids import parse_uuid
from api.schemas import BacktestCreate
from api.schemas.scenarios import ScenarioFeasibility, ScenarioResult, SuiteCreate, SuiteOut, SuiteSummary
from shunya.db.engine import connect
from shunya.db.models import ApiAlpha, ApiBacktestJob as J, ApiScenarioSuite as S
from shunya.enums import JobStatus


def _config(body: SuiteCreate) -> dict[str, Any]:
    return body.model_dump(mode="json", exclude={"alpha_id", "tier"})


@contextmanager
def unfinished_suite(body: SuiteCreate, alpha_snapshot: dict[str, Any]) -> Iterator[str | None]:
    """Id of a queued or running suite with the same request and code, if any.

    Identical requests wait for each other inside the ``with`` block, so a retry finds the suite the first one creates.
    """
    key = json.dumps([body.model_dump(mode="json"), alpha_snapshot], sort_keys=True)
    same = (
        select(S.id)
        .join(J, J.suite_id == S.id)
        .where(
            S.alpha_id == UUID(body.alpha_id),
            S.tier == body.tier.value,
            S.config == literal(_config(body), JSONB),
            J.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]),
            J.alpha_snapshot == literal(alpha_snapshot, JSONB),
        )
        .limit(1)
    )
    with connect() as conn:
        conn.execute(select(func.pg_advisory_xact_lock(func.hashtextextended(key, 0))))
        found = conn.scalar(same)
        yield str(found) if found else None


def insert_suite(
    body: SuiteCreate,
    feasibility: list[ScenarioFeasibility],
    jobs: list[tuple[str, BacktestCreate]],
    alpha_snapshot: dict[str, Any],
) -> str:
    """Insert the suite and its queued jobs in one transaction; returns the suite id."""
    with connect() as conn:
        suite_id = conn.execute(
            insert(S)
            .values(
                alpha_id=UUID(body.alpha_id),
                tier=body.tier.value,
                config=_config(body),
                feasibility=[f.model_dump(mode="json") for f in feasibility],
            )
            .returning(S.id)
        ).scalar_one()
        conn.execute(
            insert(J),
            [{**job_values(job, alpha_snapshot), "suite_id": suite_id, "scenario_key": key} for key, job in jobs],
        )
    return str(suite_id)


def summarize(results: list[ScenarioResult]) -> SuiteSummary:
    """Count and rank the finished scenarios."""
    done = [r.metrics for r in results if r.status is JobStatus.SUCCEEDED and r.metrics]

    def values(key: str) -> list[float]:
        return [float(m[key]) for m in done if m.get(key) is not None and math.isfinite(float(m[key]))]

    returns, sharpes, drawdowns = values("total_return_pct"), values("sharpe_ratio"), values("max_drawdown_pct")
    return SuiteSummary(
        finished=len(done),
        total=sum(r.feasible for r in results),
        positive=sum(v > 0 for v in returns),
        beat_benchmark=sum(v > 0 for v in values("excess_return_pct")),
        median_return_pct=median(returns) if returns else None,
        worst_return_pct=min(returns, default=None),
        worst_drawdown_pct=max(drawdowns, default=None),
        median_sharpe=median(sharpes) if sharpes else None,
    )


def _to_out(row: RowMapping, jobs: dict[str, RowMapping]) -> SuiteOut:
    results = []
    for f in row["feasibility"]:
        j = jobs.get(f["key"])
        extra = (
            {
                "job_id": str(j["id"]),
                "status": j["status"],
                "error_message": j["error_message"],
                "metrics": j["result_summary"],
            }
            if j
            else {}
        )
        results.append(ScenarioResult(**f, **extra))
    return SuiteOut(
        id=str(row["id"]),
        alpha_id=str(row["alpha_id"]),
        alpha_name=row["alpha_name"],
        tier=row["tier"],
        config=row["config"],
        created_at=row["created_at"],
        scenarios=results,
        summary=summarize(results),
    )


def _select(*where: Any, limit: int) -> list[SuiteOut]:
    stmt = (
        select(S.id, S.alpha_id, S.tier, S.config, S.feasibility, S.created_at, ApiAlpha.name.label("alpha_name"))
        .outerjoin(ApiAlpha, ApiAlpha.id == S.alpha_id)
        .where(*where)
        .order_by(S.created_at.desc())
        .limit(limit)
    )
    with connect() as conn:
        suites = list(conn.execute(stmt).mappings())
        jobs: dict[Any, dict[str, RowMapping]] = {}
        if suites:
            cols = select(J.id, J.suite_id, J.scenario_key, J.status, J.error_message, J.result_summary)
            for j in conn.execute(cols.where(J.suite_id.in_([s["id"] for s in suites]))).mappings():
                jobs.setdefault(j["suite_id"], {})[j["scenario_key"]] = j
    return [_to_out(s, jobs.get(s["id"], {})) for s in suites]


def list_suites(*, alpha_id: str | None = None, limit: int = 50) -> list[SuiteOut]:
    """Newest first, optionally for one alpha."""
    if alpha_id is None:
        return _select(limit=limit)
    uid = parse_uuid(alpha_id)
    return _select(S.alpha_id == uid, limit=limit) if uid else []


def get_suite(suite_id: str) -> SuiteOut | None:
    """One suite, or ``None`` for an unknown / malformed id."""
    uid = parse_uuid(suite_id)
    return next(iter(_select(S.id == uid, limit=1)), None) if uid else None


def delete_suite(suite_id: str) -> bool:
    """Delete a suite and its backtest jobs."""
    uid = parse_uuid(suite_id)
    if uid is None:
        return False
    with connect() as conn:
        return conn.execute(delete(S).where(S.id == uid)).rowcount > 0
