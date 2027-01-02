"""One long-lived child process for backtests, killed and replaced when a job hangs or crashes it."""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, wait
from typing import Any


class JobTimeout(RuntimeError):
    """The job ran past its limit and its process was killed."""


class JobProcess:
    """Runs one function at a time in a child process, which stays warm (JAX import and jit cache) between jobs.

    A thread cannot be stopped, so an alpha with an endless loop would block the queue forever.
    """

    def __init__(self) -> None:
        self._pool: ProcessPoolExecutor | None = None

    def run(self, fn: Callable[..., Any], *args: Any, timeout: float) -> Any:
        """Result of ``fn(*args)``; :class:`JobTimeout` after ``timeout`` seconds."""
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
        try:
            future = self._pool.submit(fn, *args)
            if not wait([future], timeout=timeout).done:
                raise JobTimeout(f"stopped after {timeout:g} seconds")
            return future.result()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Kill the child process, if any."""
        pool, self._pool = self._pool, None
        if pool is None:
            return
        for p in list((pool._processes or {}).values()):
            p.kill()
        pool.shutdown(wait=False, cancel_futures=True)
