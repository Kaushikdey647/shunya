"""Model lab: catalog, experiment requests, and the worker path from a stored description to a report."""

from __future__ import annotations

from datetime import datetime, UTC
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import runner, worker
from api.backtest_windows import BACKTEST_TEST_START
from api.main import create_app
from api.repositories import experiments as repo
from api.services import model_lab
from shunya.data.fints import FinTs
from shunya.ml.spec import Experiment

JOB = "00000000-0000-0000-0000-00000000000"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The API with an in-memory experiment store."""
    rows: dict[str, dict[str, Any]] = {}
    jobs: list[dict[str, Any]] = []

    def create(experiment: Experiment, request: Any, models: list[Any]) -> str:
        uid = f"{JOB}{len(rows)}"
        rows[uid] = {"id": uid, "source_code": experiment.model_dump_json(), "created_at": datetime.now(UTC)}
        jobs.extend(
            {
                "id": f"{uid}-{i}", "alpha_id": uid, "status": "queued", "error_message": None, "result_summary": None,
                "started_at": None, "finished_at": None, "model": m.model_dump(mode="json"), "request": request,
            }
            for i, m in enumerate(models)
        )  # fmt: skip
        return uid

    monkeypatch.setattr("api.routers.backtests.require_coverage", lambda *_a, **_k: None)
    monkeypatch.setattr(repo, "create", create)
    monkeypatch.setattr(repo, "get", rows.get)
    monkeypatch.setattr(repo, "list_all", lambda: list(rows.values()))
    monkeypatch.setattr(repo, "trials", lambda ids: [j for j in jobs if j["alpha_id"] in ids])
    monkeypatch.setattr(repo, "remove", lambda uid: rows.pop(uid, None) is not None)
    out = TestClient(create_app())
    out.jobs = jobs  # type: ignore[attr-defined]
    return out


def test_catalog_lists_everything_and_its_defaults_can_be_sent_back(client: TestClient) -> None:
    c = client.get("/models/catalog").json()
    assert {n["kind"] for n in c["networks"]} == {"linear", "mlp", "gru", "attention"}
    assert {x["name"] for x in c["losses"] if x["portfolio"]} == {"sharpe", "utility", "downside"}
    assert all(n["description"] for n in c["networks"]) and len(c["features"]) > 20
    body = c["defaults"] | {"networks": [n["defaults"] for n in c["networks"]]}
    made = client.post("/models/experiments", json=body)
    assert made.status_code == 201, made.text
    assert len(made.json()["trials"]) == 8


def test_an_experiment_queues_the_grid_on_one_dataset(client: TestClient) -> None:
    body = {"name": "grid", "networks": [{"kind": "linear"}, {"kind": "mlp"}], "losses": ["ic", "sharpe"]}
    made = client.post("/models/experiments", json=body).json()
    assert [(t["network"], t["loss"]) for t in made["trials"]] == [
        ("Linear", "ic"), ("Linear", "sharpe"), ("MLP 32-16", "ic"), ("MLP 32-16", "sharpe"),
    ]  # fmt: skip
    assert made["chance_t"] == pytest.approx(2.4977, abs=1e-3)  # 5% over four models
    request = client.jobs[0]["request"]  # type: ignore[attr-defined]
    assert request.tier == "top500" and request.benchmark_ticker == "SPY" and request.fin_ts.attach_fundamentals
    assert str(request.report_start) == "2019-01-01" and not request.include_test_period_in_results
    assert client.get("/models/experiments").json()[0]["id"] == made["id"]
    assert client.delete(f"/models/experiments/{made['id']}").status_code == 204
    assert client.get(f"/models/experiments/{made['id']}").json()["detail"]["code"] == "EXPERIMENT_NOT_FOUND"


def test_impossible_settings_are_a_422(client: TestClient) -> None:
    assert client.post("/models/experiments", json={"name": "x", "losses": []}).status_code == 422


class _Prices:
    """Random prices from 2021 on."""

    def download(self, ticker_list: list[str], start: str, end: str, *, bar_index_policy: Any = None) -> pd.DataFrame:
        days = pd.bdate_range("2021-01-01", end, inclusive="left", name="Date")
        rng = np.random.default_rng(0)
        frames = {}
        for t in ticker_list:
            close = 50 * np.cumprod(1 + rng.normal(0.0003, 0.02, len(days)))
            frames[t] = pd.DataFrame(
                {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1e6}, index=days
            )
        return pd.concat(frames, axis=1)


def test_a_stored_model_trains_and_reports_without_seeing_the_test_period(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    tickers = [f"T{i:02d}" for i in range(12)]
    seen: list[str] = []

    def build(req: Any) -> FinTs:
        seen.append(req.end_date)
        return FinTs(req, _Prices())

    monkeypatch.setattr(runner, "build_fin_ts", build)
    monkeypatch.setattr(runner, "load_factors", lambda start, end: pd.DataFrame())
    experiment = Experiment.model_validate(
        {
            "name": "x", "networks": [{"kind": "linear"}], "losses": ["ic"],
            "dataset": {"features": ["return_5", "beta"], "horizon": 5, "first_test": "2023-06-01", "valid_days": 60},
            "training": {"epochs": 2, "seeds": 1},
        }
    )  # fmt: skip
    (model,) = experiment.models()
    request = model_lab.backtest_request(experiment).model_dump(mode="json")
    request |= {"tier": None, "fin_ts": request["fin_ts"] | {"ticker_list": tickers}}
    lines: list[str] = []
    result, summary = runner.run_backtest_from_payload(
        request, "", model.strategy_config(), model=model.model_dump(mode="json"), log=lines.append
    )
    assert set(seen) == {BACKTEST_TEST_START}
    report = result["training"]
    assert report["dataset"]["end"] < BACKTEST_TEST_START and [f["label"] for f in report["folds"]] == ["2023", "2024"]
    assert summary["parameters"] == 3 and summary["ic"] == report["ic"] and "sharpe_ratio" in summary
    assert any(line.startswith("2024") for line in lines)


@pytest.mark.parametrize(("snapshot", "limit"), [({"source_code": "s"}, 5.0), ({"model": {}}, 3600.0)])
def test_training_gets_more_time(monkeypatch: pytest.MonkeyPatch, snapshot: dict[str, Any], limit: float) -> None:
    monkeypatch.setattr(worker, "get_effective_tunables", lambda: SimpleNamespace(backtest_timeout_seconds=5.0))
    monkeypatch.setattr(worker, "get_settings", lambda: SimpleNamespace(training_timeout_seconds=3600.0))
    monkeypatch.setattr(worker.jobs_repo, "mark_job_succeeded", lambda *a: None)
    got: list[float] = []

    class _Process:
        def run(self, *_a: Any, timeout: float) -> Any:
            got.append(timeout)
            return None, None, {}, {}

    worker.run_job(_Process(), "j", {}, snapshot)  # type: ignore[arg-type]
    assert got == [limit]
