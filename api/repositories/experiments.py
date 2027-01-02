"""Model experiments: an ``api_alphas`` row that holds the description, and one backtest job per model.

Names start with :data:`PREFIX`, which no algorithm file can have, so the two never mix.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, UTC
from typing import Any

from sqlalchemy import delete, insert, select
from sqlalchemy.exc import IntegrityError

from api.repositories.backtests import job_values
from api.repositories.ids import parse_uuid
from api.schemas.backtests import BacktestCreate
from shunya.db.engine import connect
from shunya.db.models import ApiAlpha as A, ApiBacktestJob as J
from shunya.errors import ErrorCode, ShunyaError
from shunya.ml.spec import Experiment, ModelSpec

PREFIX = "Model lab: "
_TRIAL = (
    J.id, J.alpha_id, J.status, J.error_message, J.result_summary, J.created_at, J.started_at, J.finished_at,
    J.alpha_snapshot["model"].label("model"),
)  # fmt: skip


def create(experiment: Experiment, request: BacktestCreate, models: Sequence[ModelSpec]) -> str:
    """Store the experiment and queue one job per model; returns the experiment's id."""
    row = {
        "name": PREFIX + experiment.name,
        "description": experiment.notes,
        "source_code": experiment.model_dump_json(),
        "finstrat_config": {},
    }
    with connect() as conn:
        try:
            uid = conn.execute(insert(A).values(**row).returning(A.id)).scalar_one()
        except IntegrityError as exc:
            raise ShunyaError(
                f"There already is an experiment named {experiment.name!r}.",
                code=ErrorCode.EXPERIMENT_NAME_TAKEN,
                http_status=409,
            ) from exc
        body = request.model_copy(update={"alpha_id": str(uid)})
        now = datetime.now(UTC)
        jobs = [
            job_values(
                body,
                {"source_code": "", "finstrat_config": m.strategy_config(), "model": m.model_dump(mode="json")},
            )
            | {"created_at": now + timedelta(microseconds=i)}  # the worker takes the oldest first
            for i, m in enumerate(models)
        ]
        conn.execute(insert(J), jobs)
    return str(uid)


def list_all() -> list[dict[str, Any]]:
    """Every experiment, newest first."""
    stmt = select(A.id, A.source_code, A.created_at).where(A.name.startswith(PREFIX)).order_by(A.created_at.desc())
    with connect() as conn:
        return [dict(r) for r in conn.execute(stmt).mappings()]


def get(experiment_id: str) -> dict[str, Any] | None:
    """One experiment, or ``None``."""
    uid = parse_uuid(experiment_id)
    if uid is None:
        return None
    stmt = select(A.id, A.source_code, A.created_at).where(A.id == uid, A.name.startswith(PREFIX))
    with connect() as conn:
        row = conn.execute(stmt).mappings().first()
    return dict(row) if row else None


def trials(experiment_ids: Sequence[Any]) -> list[dict[str, Any]]:
    """Models of the experiments in the order they were queued."""
    stmt = select(*_TRIAL).where(J.alpha_id.in_(list(experiment_ids))).order_by(J.created_at, J.id)
    with connect() as conn:
        return [dict(r) for r in conn.execute(stmt).mappings()]


def remove(experiment_id: str) -> bool:
    """Delete an experiment with its models and results."""
    if get(experiment_id) is None:
        return False
    uid = parse_uuid(experiment_id)
    with connect() as conn:
        conn.execute(delete(J).where(J.alpha_id == uid))
        conn.execute(delete(A).where(A.id == uid))
    return True
