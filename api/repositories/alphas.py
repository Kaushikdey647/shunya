"""``api_alphas``: the id and last valid copy of each algorithm file, so past backtests stay linked."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.dialects.postgresql import insert

from api.repositories.ids import parse_uuid
from shunya.db.engine import connect
from shunya.db.models import ApiAlpha as A

_COLUMNS = (A.id, A.name, A.description, A.source_code, A.finstrat_config, A.updated_at)


def sync(rows: Sequence[dict[str, Any]]) -> None:
    """Insert or update valid algorithms by ``name``; unchanged rows keep their ``updated_at``."""
    if not rows:
        return
    stmt = insert(A)
    new = stmt.excluded
    stmt = stmt.on_conflict_do_update(
        index_elements=[A.name],
        set_={
            "description": new.description,
            "source_code": new.source_code,
            "finstrat_config": new.finstrat_config,
            "updated_at": func.now(),
        },
        where=or_(
            A.source_code != new.source_code,
            A.finstrat_config != new.finstrat_config,
            A.description.is_distinct_from(new.description),
        ),
    )
    with connect() as conn:
        conn.execute(stmt, list(rows))


def by_name(names: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Stored rows of the named algorithms."""
    with connect() as conn:
        rows = conn.execute(select(*_COLUMNS).where(A.name.in_(list(names)))).mappings()
        return {r["name"]: dict(r) for r in rows}


def get(alpha_id: str) -> dict[str, Any] | None:
    """Stored row, or ``None`` when the id is unknown or not a UUID."""
    uid = parse_uuid(alpha_id)
    if uid is None:
        return None
    with connect() as conn:
        row = conn.execute(select(*_COLUMNS).where(A.id == uid)).mappings().first()
    return dict(row) if row else None


def snapshot(alpha: dict[str, Any]) -> dict[str, Any]:
    """Source and config frozen on every job, so later edits don't change what a result means."""
    return {"source_code": alpha["source_code"], "finstrat_config": alpha["finstrat_config"]}
