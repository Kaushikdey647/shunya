"""Async loop that claims queued backtest jobs and records their outcome."""
from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

from api.job_process import JobProcess, JobTimeout
from api.repositories import backtests as jobs_repo
from api.settings import get_settings
from api.tunable_config import get_effective_tunables
from api.worker_job import execute_claimed_backtest_job
from shunya.errors import ErrorCode

_log = logging.getLogger(__name__)


def run_job(process: JobProcess, job_id: str, payload: dict[str, Any], alpha_snapshot: dict[str, Any]) -> None:
    """Run one claimed job in the worker process and record its outcome, whatever happens to the process."""
    timeout = get_effective_tunables().backtest_timeout_seconds
    if "model" in alpha_snapshot:
        timeout = max(timeout, get_settings().training_timeout_seconds)
    try:
        err, code, serialized, summary = process.run(
            execute_claimed_backtest_job, job_id, payload, alpha_snapshot, timeout=timeout
        )
    except JobTimeout as exc:
        err, code, serialized, summary = f"Backtest {exc}.", ErrorCode.BACKTEST_JOB_TIMEOUT.value, None, None
    except Exception as exc:  # noqa: BLE001 — a crashed child must not leave the job running forever
        _log.exception("backtest job %s crashed its process", job_id)
        err, code, serialized, summary = (
            f"The backtest process died: {exc!r}", ErrorCode.BACKTEST_JOB_EXECUTION_ERROR.value, None, None
        )
    if err is not None:
        _log.error("backtest job %s failed: %s", job_id, err.splitlines()[0])
        jobs_repo.mark_job_failed(job_id, err, code)
    else:
        assert serialized is not None and summary is not None
        jobs_repo.mark_job_succeeded(job_id, serialized, summary)


async def backtest_worker_loop(stop: asyncio.Event) -> None:
    """Claim queued jobs one at a time and run each in a killable child process."""
    process = JobProcess()
    try:
        while not stop.is_set():
            interval = max(0.2, float(get_effective_tunables().worker_poll_interval_seconds))
            try:
                row = await asyncio.to_thread(jobs_repo.claim_next_queued_job)
            except Exception as exc:  # noqa: BLE001 — a database restart must not end the worker
                _log.warning("backtest queue unavailable: %s", exc)
                row = None
            if row is None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=interval)
                continue
            await asyncio.to_thread(run_job, process, *row)
    finally:
        process.close()
