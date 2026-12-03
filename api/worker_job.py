"""Synchronous backtest job execution (invoked from async worker via ``asyncio.to_thread``)."""

from __future__ import annotations

import traceback
from typing import Any, Optional

from api.errors import FinTsConfigurationError
from api.repositories import alphas as alphas_repo
from api.repositories import backtests as jobs_repo
from api.runner import run_backtest_from_payload
from shunya.errors import ErrorCode


def _format_exc(exc: BaseException) -> str:
    """Format exception message plus traceback for job error text."""
    return f"{exc!s}\n{traceback.format_exc()}"


def _truncate(msg: str, limit: int) -> str:
    """Truncate long messages with an ellipsis marker."""
    if len(msg) <= limit:
        return msg
    return msg[: max(0, limit - 24)] + "\n...[truncated]..."


def execute_claimed_backtest_job(
    job_id: str, payload: dict[str, Any]
) -> tuple[Optional[str], Optional[str], Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """
    Run backtest once and return ``(error_message, error_code, serialized_result, summary)``.

    On success the first two are ``None`` and the latter two are set; on failure
    ``error_message`` is set and ``error_code`` may be a stable :class:`~shunya.errors.ErrorCode` string.
    """
    jobs_repo.append_job_log(job_id, "Worker started; resolving alpha and universe.")
    alpha_id = str(payload["alpha_id"])
    ar = alphas_repo.get_alpha_raw(alpha_id)
    if ar is None:
        return "Alpha not found.", str(ErrorCode.ALPHA_NOT_FOUND), None, None
    ir = ar.get("import_ref")
    sc = ar.get("source_code")
    finstrat = dict(ar["finstrat_config"])

    try:
        serialized, summary = run_backtest_from_payload(
            payload,
            ir if ir is not None else None,
            sc if sc is not None else None,
            finstrat,
        )
        return None, None, serialized, summary
    except FinTsConfigurationError as exc:
        return _truncate(exc.message, 8000), exc.code, None, None
    except Exception as exc:  # noqa: BLE001
        return (
            _truncate(_format_exc(exc), 8000),
            str(ErrorCode.BACKTEST_JOB_EXECUTION_ERROR),
            None,
            None,
        )
