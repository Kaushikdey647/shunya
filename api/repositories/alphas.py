"""Postgres CRUD for ``api_alphas`` rows."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID

from sqlalchemy import RowMapping, delete, insert, select, update
from sqlalchemy.exc import IntegrityError

from api.repositories.ids import is_unique_violation, parse_uuid
from api.schemas import AlphaCreate, AlphaOut, AlphaPatch
from shunya.db.engine import connect
from shunya.db.models import ApiAlpha, ApiBacktestJob
from shunya.schemas import finstrat_params_json

_COLUMNS = (
    ApiAlpha.id,
    ApiAlpha.name,
    ApiAlpha.description,
    ApiAlpha.source_code,
    ApiAlpha.finstrat_config,
    ApiAlpha.default_universe_id,
    ApiAlpha.created_at,
    ApiAlpha.updated_at,
)

def _opt_uuid(value: Optional[str]) -> Optional[UUID]:
    """``UUID`` for a non-empty id string, else ``None``."""
    return UUID(value) if value else None


def _row_to_out(row: RowMapping) -> AlphaOut:
    """Build an ``AlphaOut`` model from an ``api_alphas`` row."""
    du = row["default_universe_id"]
    return AlphaOut(
        id=str(row["id"]),
        name=row["name"],
        description=row["description"],
        source_code=row["source_code"],
        finstrat_config=dict(row["finstrat_config"] or {}),
        default_universe_id=str(du) if du is not None else None,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def insert_alpha(body: AlphaCreate) -> AlphaOut:
    """Insert a row into ``api_alphas`` and map duplicate names to ``RuntimeError``."""
    stmt = (
        insert(ApiAlpha)
        .values(
            name=body.name,
            description=body.description,
            source_code=body.source_code,
            finstrat_config=finstrat_params_json(body.finstrat_config),
            default_universe_id=_opt_uuid(body.default_universe_id),
        )
        .returning(*_COLUMNS)
    )
    try:
        with connect() as conn:
            row = conn.execute(stmt).mappings().one()
    except IntegrityError as exc:
        if is_unique_violation(exc):
            raise RuntimeError("duplicate_alpha_name") from exc
        raise
    return _row_to_out(row)


def list_alphas(limit: int = 100, offset: int = 0) -> list[AlphaOut]:
    """List alphas newest-first with limit and offset."""
    stmt = select(*_COLUMNS).order_by(ApiAlpha.created_at.desc()).limit(limit).offset(offset)
    with connect() as conn:
        return [_row_to_out(r) for r in conn.execute(stmt).mappings()]


def get_alpha(alpha_id: str) -> Optional[AlphaOut]:
    """Return ``None`` when ``alpha_id`` is not a valid UUID or row is missing."""
    uid = parse_uuid(alpha_id)
    if uid is None:
        return None
    with connect() as conn:
        row = conn.execute(select(*_COLUMNS).where(ApiAlpha.id == uid)).mappings().first()
    return _row_to_out(row) if row else None


def update_alpha(alpha_id: str, patch: AlphaPatch) -> Optional[AlphaOut]:
    """Patch only set fields on ``api_alphas``, or return the current row when empty."""
    uid = parse_uuid(alpha_id)
    if uid is None:
        return None
    data = patch.model_dump(exclude_unset=True)
    values: dict[str, Any] = {k: data[k] for k in ("name", "description", "source_code") if k in data}
    if patch.finstrat_config is not None:
        values["finstrat_config"] = finstrat_params_json(patch.finstrat_config)
    if "default_universe_id" in data:
        values["default_universe_id"] = _opt_uuid(data["default_universe_id"])
    if not values:
        return get_alpha(alpha_id)
    values["updated_at"] = datetime.now(timezone.utc)
    stmt = update(ApiAlpha).where(ApiAlpha.id == uid).values(**values).returning(*_COLUMNS)
    with connect() as conn:
        row = conn.execute(stmt).mappings().first()
    return _row_to_out(row) if row else None


def get_alpha_raw(alpha_id: str) -> Optional[dict[str, Any]]:
    """Row dict for worker: id, source_code, finstrat_config."""
    uid = parse_uuid(alpha_id)
    if uid is None:
        return None
    stmt = select(ApiAlpha.id, ApiAlpha.source_code, ApiAlpha.finstrat_config).where(ApiAlpha.id == uid)
    with connect() as conn:
        row = conn.execute(stmt).mappings().first()
    if not row:
        return None
    return {**row, "finstrat_config": dict(row["finstrat_config"] or {})}


def delete_alpha(alpha_id: str) -> bool:
    """Remove the alpha and all ``api_backtest_jobs`` referencing it (single transaction)."""
    uid = parse_uuid(alpha_id)
    if uid is None:
        return False
    with connect() as conn:
        conn.execute(delete(ApiBacktestJob).where(ApiBacktestJob.alpha_id == uid))
        n = conn.execute(delete(ApiAlpha).where(ApiAlpha.id == uid)).rowcount
    return n > 0
