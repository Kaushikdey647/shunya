"""Transformations between Pydantic contract models and runtime Shunya types."""

from __future__ import annotations

from typing import Any, Optional

from .fints_models import FinStratConfig


def merge_finstrat_runtime_dict(
    stored: dict[str, Any],
    override: Optional[FinStratConfig],
) -> dict[str, Any]:
    """Merge stored alpha FinStrat JSON with an optional backtest override (validated round-trip)."""
    base = FinStratConfig.model_validate(stored).model_dump(mode="json", exclude_none=True)
    if override is not None:
        base.update(override.model_dump(mode="json", exclude_none=True, exclude_unset=True))
    return FinStratConfig.model_validate(base).model_dump(mode="json", exclude_none=True)
