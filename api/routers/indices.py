"""Catalog of equity index universes stored in Postgres."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status

from api.index_universe import list_indices_for_api
from api.schemas.models import EquityIndexOut

_log = logging.getLogger(__name__)

router = APIRouter(prefix="/indices", tags=["indices"])


@router.get("", response_model=list[EquityIndexOut])
def list_equity_indices() -> list[EquityIndexOut]:
    """Loads index catalog rows from Postgres for the UI."""
    try:
        rows = list_indices_for_api()
    except Exception as exc:  # noqa: BLE001 — any DB failure maps to 503
        _log.exception("index catalog load failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not load indices from database.",
        ) from exc
    return [EquityIndexOut.model_validate(r) for r in rows]
