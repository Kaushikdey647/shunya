"""API + DB integration: requires Postgres (see tests/test_api/conftest.py).

The backtest job test uses ``api_database_url_queue_isolated`` so no second process
(e.g. uvicorn) shares the same job queue on ``DATABASE_URL``.
"""

from __future__ import annotations

import asyncio
import logging
import time
import traceback
import uuid
from typing import Any

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.repositories import backtests as jobs_repo
from api.settings import get_settings
import contextlib

pytestmark = pytest.mark.timescale


@pytest.fixture(autouse=True)
def _no_stored_bars_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests cover the job queue; the database holds no bars, so skip the coverage check."""
    monkeypatch.setattr("api.routers.backtests.require_coverage", lambda *_a, **_k: None)

_log = logging.getLogger(__name__)


@pytest.fixture
def algorithms_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """An empty algorithms folder for the API."""
    monkeypatch.setenv("SHUNYA_API_ALGORITHMS_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def _add_algorithm(client: TestClient, folder: Path, name: str) -> str:
    """Drop a file into the folder and return the id the platform gives it."""
    (folder / f"{name}.py").write_text(
        'CONFIG = {"neutralization": "market"}\nBACKTEST = {"tickers": ["AAPL"], "benchmark": "SPY"}\n\n'
        "def alpha(ctx):\n    return ctx.close / ctx.ts.mean(ctx.close, 20)\n",
        encoding="utf-8",
    )
    (a,) = client.get("/alphas").json()["algorithms"]
    assert a["name"] == name and a["error"] is None
    return a["id"]


def _fake_backtest_result(
    _payload: dict[str, Any],
    _source: str,
    _finstrat: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    ser = {
        "metrics": {
            "total_return_pct": 1.23,
            "sharpe_ratio": 0.5,
            "max_drawdown_pct": 2.0,
            "end_value": 101230.0,
            "bar_unit": "DAYS",
            "bar_step": 1,
        },
        "equity_curve": [],
        "turnover_history": [],
        "target_history": [],
    }
    summary = {
        "total_return_pct": 1.23,
        "sharpe_ratio": 0.5,
        "max_drawdown_pct": 2.0,
        "end_value": 101230.0,
        "bar_unit": "DAYS",
        "bar_step": 1,
    }
    return ser, summary


async def _integration_worker_loop(stop: asyncio.Event) -> None:
    """Same control flow as ``backtest_worker_loop`` but writes fake results (no FinTs/live provider)."""
    settings = get_settings()
    interval = max(0.2, float(settings.worker_poll_interval_seconds))
    while not stop.is_set():
        row = await asyncio.to_thread(jobs_repo.claim_next_queued_job)
        if row is None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=interval)
            continue
        job_id, payload, alpha = row
        try:
            serialized, summary = _fake_backtest_result(
                payload,
                alpha["source_code"],
                dict(alpha["finstrat_config"]),
            )
            await asyncio.to_thread(jobs_repo.mark_job_succeeded, job_id, serialized, summary)
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc()
            _log.exception("backtest job %s failed", job_id)
            msg = f"{exc!s}\n{tb}"[:8000]
            await asyncio.to_thread(jobs_repo.mark_job_failed, job_id, msg)


def test_algorithm_file_to_backtest_result(
    api_database_url_queue_isolated: str,
    monkeypatch: pytest.MonkeyPatch,
    algorithms_dir: Path,
) -> None:
    monkeypatch.setenv("DATABASE_URL", api_database_url_queue_isolated)
    from shunya.db.migrate import upgrade

    upgrade()

    import psycopg

    with psycopg.connect(api_database_url_queue_isolated) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM api_backtest_jobs WHERE status IN ('queued', 'running')"
            )
        conn.commit()

    monkeypatch.setattr(
        "api.main.backtest_worker_loop",
        _integration_worker_loop,
    )

    import api.main as _main_mod

    assert _main_mod.backtest_worker_loop is _integration_worker_loop

    from api.main import create_app

    alpha_name = f"api-test-alpha-{uuid.uuid4().hex[:12]}"
    with TestClient(create_app()) as client:
        alpha_id = _add_algorithm(client, algorithms_dir, alpha_name)

        r2 = client.post(
            "/backtests",
            json={
                "alpha_id": alpha_id,
                "fin_ts": {
                    "start_date": "2024-01-01",
                    "end_date": "2024-02-01",
                    "ticker_list": ["AAPL"],
                    "market_data_provider": "timescale",
                },
                "finbt": {"cash": 100000.0},
            },
        )
        assert r2.status_code == 201, r2.text
        job_id = r2.json()["id"]
        assert r2.json().get("include_test_period_in_results") is False

        deadline = time.time() + 10.0
        status = ""
        while time.time() < deadline:
            g = client.get(f"/backtests/{job_id}")
            assert g.status_code == 200
            assert g.json().get("include_test_period_in_results") is False
            status = g.json()["status"]
            if status == "succeeded":
                break
            if status == "failed":
                pytest.fail(g.json().get("error_message", g.text))
            time.sleep(0.05)
        assert status == "succeeded"

        res = client.get(f"/backtests/{job_id}/result")
        assert res.status_code == 200
        body = res.json()
        assert body["job_id"] == job_id
        assert body["metrics"]["total_return_pct"] == 1.23

        ran = client.post(f"/alphas/{alpha_id}/backtest")  # the file's own BACKTEST
        assert ran.status_code == 201 and ran.json()["alpha_name"] == alpha_name, ran.text

        first = client.get(f"/alphas/{alpha_id}").json()
        assert client.get(f"/alphas/{alpha_id}").json()["updated_at"] == first["updated_at"]  # unchanged file
        (algorithms_dir / f"{alpha_name}.py").unlink()
        gone = client.get(f"/alphas/{alpha_id}").json()
        assert "no longer" in gone["error"] and gone["source_code"] == first["source_code"]
        assert client.post(f"/alphas/{alpha_id}/backtest").status_code == 422
        assert client.get(f"/backtests/{job_id}").json()["alpha_name"] == alpha_name


async def _idle_worker_loop(stop: asyncio.Event) -> None:
    """Does not claim jobs (for delete tests that need stable queued rows)."""
    while not stop.is_set():
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=0.2)


def test_delete_backtest_jobs_single_batch_and_cap(
    api_database_url_queue_isolated: str,
    monkeypatch: pytest.MonkeyPatch,
    algorithms_dir: Path,
) -> None:
    monkeypatch.setenv("DATABASE_URL", api_database_url_queue_isolated)
    from shunya.db.migrate import upgrade

    upgrade()

    import psycopg

    with psycopg.connect(api_database_url_queue_isolated) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM api_backtest_jobs WHERE status IN ('queued', 'running')"
            )
        conn.commit()

    monkeypatch.setattr(
        "api.main.backtest_worker_loop",
        _idle_worker_loop,
    )

    from api.main import create_app

    alpha_name = f"api-del-jobs-{uuid.uuid4().hex[:12]}"
    with TestClient(create_app()) as client:
        alpha_id = _add_algorithm(client, algorithms_dir, alpha_name)

        payload = {
            "alpha_id": alpha_id,
            "fin_ts": {
                "start_date": "2024-01-01",
                "end_date": "2024-02-01",
                "ticker_list": ["AAPL"],
                "market_data_provider": "timescale",
            },
            "finbt": {"cash": 100000.0},
        }
        j1 = client.post("/backtests", json=payload).json()["id"]
        assert client.post("/backtests", json=payload).json()["id"] == j1  # still queued: the same job
        other = {**payload, "finbt": {"cash": 50000.0}}
        j2 = client.post("/backtests", json=other).json()["id"]
        assert j2 != j1

        assert client.delete(f"/backtests/{j1}").status_code == 204
        assert client.get(f"/backtests/{j1}").status_code == 404

        batch = client.post(
            "/backtests/delete-batch",
            json={"ids": [j2, "not-a-uuid", j2]},
        )
        assert batch.status_code == 200
        assert batch.json()["deleted"] == 1
        assert client.get(f"/backtests/{j2}").status_code == 404

        too_many = [str(uuid.uuid4()) for _ in range(201)]
        cap = client.post("/backtests/delete-batch", json={"ids": too_many})
        assert cap.status_code == 400

        assert client.delete("/backtests/not-a-uuid").status_code == 404
