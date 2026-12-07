"""Async loop that claims queued download jobs and runs the Alpaca ingest with progress updates."""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

import psycopg

from api.db import resolve_database_url
from api.repositories import ingest_jobs as repo
from api.schemas.models import IngestJobOut
from api.tunable_config import get_effective_tunables
from shunya.data.timescale import alpaca_ingest as ai

_log = logging.getLogger(__name__)


def execute_ingest_job(job: IngestJobOut) -> Optional[str]:
    """Run :func:`~shunya.data.timescale.alpaca_ingest.run_ingest` for a claimed job; return an error or ``None``."""
    try:
        trading, data, corp = ai.alpaca_clients()
        with psycopg.connect(resolve_database_url()) as conn:
            ai.run_ingest(
                conn,
                trading,
                data,
                corp,
                job.start,
                job.end,
                tickers=job.tickers,
                feed=job.feed,
                log=lambda m: _log.info("ingest %s: %s", job.id, m),
                on_phase=lambda p: repo.update_progress(job.id, phase=p),
                on_progress=lambda done, total, bars: repo.update_progress(
                    job.id, done_symbols=done, total_symbols=total, bars_written=bars
                ),
            )
    except Exception as exc:  # noqa: BLE001
        _log.exception("ingest job %s failed", job.id)
        return f"{type(exc).__name__}: {exc}"
    return None


async def ingest_worker_loop(stop: asyncio.Event) -> None:
    """Poll ``claim_next_queued_job`` and run one download at a time (separate from backtests)."""
    while not stop.is_set():
        interval = max(0.2, float(get_effective_tunables().worker_poll_interval_seconds))
        try:
            job = await asyncio.to_thread(repo.claim_next_queued_job)
        except Exception as exc:  # noqa: BLE001
            _log.warning("ingest queue unavailable: %s", exc)
            job = None
        if job is None:
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except TimeoutError:
                pass
            continue
        err = await asyncio.to_thread(execute_ingest_job, job)
        if err is not None:
            await asyncio.to_thread(repo.mark_job_failed, job.id, err)
        else:
            await asyncio.to_thread(repo.mark_job_succeeded, job.id)
