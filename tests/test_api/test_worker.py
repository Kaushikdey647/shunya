"""Backtest worker: killable child process, frozen alpha snapshots and outcome recording."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest

from api import worker
from api.job_process import JobProcess, JobTimeout


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _die() -> None:
    os._exit(3)


def test_job_process_reuses_its_child_and_replaces_a_hung_or_dead_one() -> None:
    p = JobProcess()
    try:
        pid = p.run(os.getpid, timeout=60)
        assert pid != os.getpid() and p.run(os.getpid, timeout=60) == pid
        with pytest.raises(JobTimeout):
            p.run(_sleep, 60, timeout=0.2)
        after = p.run(os.getpid, timeout=60)
        assert after != pid
        with pytest.raises(Exception, match="terminated abruptly"):
            p.run(_die, timeout=60)
        assert p.run(os.getpid, timeout=60) != after
    finally:
        p.close()


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (("boom", "BACKTEST_JOB_EXECUTION_ERROR", None, None), ("failed", "BACKTEST_JOB_EXECUTION_ERROR")),
        ((None, None, {"metrics": {}}, {}), ("succeeded", None)),
        (JobTimeout("stopped after 5 seconds"), ("failed", "BACKTEST_JOB_TIMEOUT")),
        (OSError("pipe closed"), ("failed", "BACKTEST_JOB_EXECUTION_ERROR")),
    ],
)
def test_every_outcome_is_recorded(monkeypatch: pytest.MonkeyPatch, outcome, expected) -> None:
    recorded = []
    monkeypatch.setattr(worker, "get_effective_tunables", lambda: SimpleNamespace(backtest_timeout_seconds=5.0))
    monkeypatch.setattr(worker.jobs_repo, "mark_job_failed", lambda jid, msg, code: recorded.append(("failed", code)))
    monkeypatch.setattr(worker.jobs_repo, "mark_job_succeeded", lambda jid, r, s: recorded.append(("succeeded", None)))

    class _Process:
        def run(self, fn, *args, timeout):
            assert args == ("j1", {"alpha_id": "a"}, {"source_code": "s"}) and timeout == 5.0
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    worker.run_job(_Process(), "j1", {"alpha_id": "a"}, {"source_code": "s"})
    assert recorded == [expected]
