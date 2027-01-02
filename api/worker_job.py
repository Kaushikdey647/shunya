"""Synchronous backtest job execution (runs in the worker process, see :mod:`api.job_process`)."""

from __future__ import annotations

import traceback
from typing import Any

from api.errors import FinTsConfigurationError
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
    job_id: str, payload: dict[str, Any], alpha_snapshot: dict[str, Any]
) -> tuple[str | None, str | None, dict[str, Any] | None, dict[str, Any] | None]:
    """
    Run backtest once and return ``(error_message, error_code, serialized_result, summary)``.

    On success the first two are ``None`` and the latter two are set; on failure
    ``error_message`` is set and ``error_code`` may be a stable :class:`~shunya.errors.ErrorCode` string.
    """
    jobs_repo.append_job_log(job_id, "Worker started; building the panel.")

    try:
        serialized, summary = run_backtest_from_payload(
            payload,
            alpha_snapshot["source_code"],
            dict(alpha_snapshot["finstrat_config"]),
            model=alpha_snapshot.get("model"),
            log=lambda message: jobs_repo.append_job_log(job_id, message),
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
