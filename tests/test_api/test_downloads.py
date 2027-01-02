"""Download / coverage routes and DATA_INCOMPLETE gating (repositories and coverage mocked; no DB)."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, UTC
import pytest
from fastapi.testclient import TestClient

from api.schemas import IngestJobOut

_GAPS = {"AAPL": [(date(2024, 1, 2), date(2024, 1, 31))]}


async def _no_worker(stop: asyncio.Event) -> None:
    await stop.wait()


def _job(**kw) -> IngestJobOut:
    base = dict(
        id="00000000-0000-0000-0000-000000000001",
        status="queued",
        tickers=["AAPL"],
        start=date(2024, 1, 2),
        end=date(2024, 1, 31),
        feed="sip",
        phase="queued",
        total_symbols=1,
        done_symbols=0,
        bars_written=0,
        created_at=datetime(2024, 2, 1, tzinfo=UTC),
    )
    return IngestJobOut(**{**base, **kw})


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from api.main import create_app

    monkeypatch.setattr("api.main.backtest_worker_loop", _no_worker)
    monkeypatch.setattr("api.main.ingest_worker_loop", _no_worker)
    for name in ("backtests", "ingest_jobs"):
        monkeypatch.setattr(f"api.repositories.{name}.reconcile_stale_running_jobs", lambda: None)
    with TestClient(create_app()) as c:
        yield c


def test_coverage_reports_gaps(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.routers.downloads.coverage_gaps", lambda t, s, e, d: _GAPS if t == ["AAPL", "MSFT"] else {})
    r = client.get("/data/coverage?tickers=msft,aapl&start=2024-01-02&end=2024-01-31")
    assert r.status_code == 200
    assert r.json() == {"complete": False, "missing": {"AAPL": [["2024-01-02", "2024-01-31"]]}}


def test_create_download_inserts_or_reuses_active_job(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    inserted: list = []
    active: list = []
    monkeypatch.setattr("api.repositories.ingest_jobs.find_active_job", lambda *a: active[0] if active else None)
    monkeypatch.setattr(
        "api.repositories.ingest_jobs.insert_job", lambda *a: (inserted.append(a), _job(tickers=a[0]))[1]
    )
    body = {"tickers": [" aapl", "AAPL", "msft"], "start": "2024-01-02", "end": "2024-01-31"}
    r = client.post("/downloads", json=body)
    assert r.status_code == 201
    assert inserted == [(["AAPL", "MSFT"], date(2024, 1, 2), date(2024, 1, 31), "sip", "daily")]

    active.append(_job(status="running", done_symbols=1))
    r = client.post("/downloads", json=body)
    assert r.json()["status"] == "running" and len(inserted) == 1


def test_create_download_rejects_reversed_range(client: TestClient) -> None:
    r = client.post("/downloads", json={"tickers": ["AAPL"], "start": "2024-02-01", "end": "2024-01-01"})
    assert r.status_code == 422


def test_list_and_get_downloads(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.repositories.ingest_jobs.list_jobs", lambda limit: [_job()])
    monkeypatch.setattr("api.repositories.ingest_jobs.get_job", lambda jid: None)
    assert [j["id"] for j in client.get("/downloads").json()] == [_job().id]
    r = client.get("/downloads/nope")
    assert r.status_code == 404 and r.json()["detail"]["code"] == "INGEST_JOB_NOT_FOUND"


def test_instrument_ohlcv_returns_data_incomplete(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.coverage.coverage_gaps", lambda *a: _GAPS)
    r = client.get("/instruments/AAPL/ohlcv?interval=1d&period=1mo")
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["code"] == "DATA_INCOMPLETE"
    assert detail["fields"]["tickers"] == ["AAPL"] and detail["fields"]["start"] == "2024-01-02"


def test_data_summary_returns_data_incomplete(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.coverage.coverage_gaps", lambda *a: _GAPS)
    body = {"start_date": "2024-01-01", "end_date": "2024-02-01", "ticker_list": ["AAPL"]}
    r = client.post("/data", json=body)
    assert r.status_code == 409 and r.json()["detail"]["code"] == "DATA_INCOMPLETE"


def _algorithm(**config):
    from api.schemas import AlphaOut

    return AlphaOut(id="a1", name="a", file="a.py", source_code="", finstrat_config=config)


def test_backtest_checks_universe_members_and_benchmark(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list = []
    monkeypatch.setattr("api.backtest_windows.sim_end_exclusive", lambda: "2027-01-01")
    monkeypatch.setattr("api.routers.backtests.require_runnable", lambda aid: _algorithm())
    monkeypatch.setattr("api.repositories.universes.constituent_tickers", lambda uid: ["AAPL", "MSFT"])
    monkeypatch.setattr("api.coverage.coverage_gaps", lambda t, s, e, d: (seen.append((t, s, e)), _GAPS)[1])
    body = {
        "alpha_id": "a1",
        "universe_id": "00000000-0000-0000-0000-0000000000aa",
        "benchmark_ticker": "SPY",
        "fin_ts": {"start_date": "2020-01-01", "end_date": "2026-01-01"},
    }
    r = client.post("/backtests", json=body)
    assert r.status_code == 409 and r.json()["detail"]["code"] == "DATA_INCOMPLETE"
    # The full backtest window, end exclusive → last inclusive day.
    assert seen == [(["AAPL", "MSFT", "SPY"], date(2016, 1, 1), date(2026, 12, 31))]


def test_ingest_worker_runs_job_and_records_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    from api import ingest_worker

    updates: list = []
    monkeypatch.setattr(ingest_worker.ai, "alpaca_clients", lambda: (None, None, None))
    monkeypatch.setattr(ingest_worker, "get_engine", lambda: "engine")

    def _run(engine, t, d, c, start, end, *, tickers, feed, dataset, log, on_phase, on_progress):
        on_phase("bars")
        on_progress(1, 1, 20)
        return {}

    monkeypatch.setattr(ingest_worker.ai, "run_ingest", _run)
    monkeypatch.setattr(ingest_worker.repo, "update_progress", lambda jid, **kw: updates.append(kw))
    assert ingest_worker.execute_ingest_job(_job()) is None
    assert updates == [{"phase": "bars"}, {"done_symbols": 1, "total_symbols": 1, "bars_written": 20}]

    monkeypatch.setattr(ingest_worker.ai, "run_ingest", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert ingest_worker.execute_ingest_job(_job()) == "RuntimeError: boom"


def test_close_mode_backtest_also_needs_preclose_bars(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.routers.backtests.require_runnable", lambda aid: _algorithm(execution_mode="close"))
    monkeypatch.setattr("api.coverage.coverage_gaps", lambda t, s, e, d: _GAPS if d == "preclose" else {})
    body = {"alpha_id": "a1", "fin_ts": {"ticker_list": ["AAPL"], "start_date": "2020-01-01", "end_date": "2026-01-01"}}
    r = client.post("/backtests", json=body)
    assert r.status_code == 409 and r.json()["detail"]["fields"]["dataset"] == "preclose"
