"""Read/write ``api_runtime_config`` JSONB (operator tunables, non-secrets)."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional

from sqlalchemy import func, select, update
from sqlalchemy.exc import SQLAlchemyError

from shunya.db.engine import connect
from shunya.db.models import ApiRuntimeConfig

logger = logging.getLogger(__name__)


def fetch_runtime_payload() -> Optional[dict[str, Any]]:
    """Return stored payload dict, or ``None`` if DB unavailable / table missing."""
    try:
        with connect() as conn:
            payload = conn.scalar(select(ApiRuntimeConfig.payload).where(ApiRuntimeConfig.id == 1))
    except (SQLAlchemyError, RuntimeError) as exc:  # DB down / table missing / no URL configured
        logger.debug("runtime_config fetch skipped: %s", exc)
        return None
    return dict(payload or {})


def save_runtime_payload(payload: Mapping[str, Any]) -> None:
    """Replace row 1 payload (caller validates keys)."""
    with connect() as conn:
        conn.execute(
            update(ApiRuntimeConfig)
            .where(ApiRuntimeConfig.id == 1)
            .values(payload=dict(payload), updated_at=func.now())
        )
