"""Build runtime FinStrat parameters from stored JSON plus an optional partial override."""

from __future__ import annotations

from typing import Any
from collections.abc import Mapping

from pydantic import TypeAdapter

from ..algorithm.finstrat import FinStratParams

_PARAMS = TypeAdapter(FinStratParams)


def finstrat_params(
    stored: Mapping[str, Any],
    override: Mapping[str, Any] | None = None,
) -> FinStratParams:
    """Validate stored FinStrat JSON with ``override`` keys layered on top."""
    return _PARAMS.validate_python({**stored, **(override or {})})


def finstrat_params_json(params: FinStratParams) -> dict[str, Any]:
    """JSON-ready dict of ``params`` (for storage and API responses)."""
    return _PARAMS.dump_python(params, mode="json")
