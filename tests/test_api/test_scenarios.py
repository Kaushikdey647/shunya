"""Scenario catalog, feasibility rules and suite creation (repositories mocked; no DB)."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import date

import pytest

from api import scenario_suites as svc
from api.repositories.scenario_suites import summarize
from api.schemas import AlphaOut
from api.schemas.scenarios import ScenarioResult, SuiteCreate
from shunya.data.scenarios import SCENARIOS, scenario
from shunya.enums import JobStatus, LiquidityTier
from shunya.errors import ShunyaError

ALPHA = {"source_code": "def alpha(ctx):\n    return ctx.close\n", "finstrat_config": {}}


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> dict:
    """100 members everywhere, full coverage; tests override entries."""
    state: dict = {"gaps": lambda dataset: {}, "members": [f"S{i}" for i in range(100)], "as_of": [], "inserted": None}
    monkeypatch.setattr(svc, "require_runnable", lambda aid: AlphaOut(id=aid, name="a", file="a.py", **state.get("alpha", ALPHA)))
    monkeypatch.setattr(svc, "connect", lambda: nullcontext(None))
    monkeypatch.setattr(svc, "last_closed_date", lambda: date(2026, 12, 30))

    def members(conn, as_of, tier, *, feed):
        state["as_of"].append(as_of)
        return state["members"][: tier.size]

    monkeypatch.setattr(svc, "tier_members", members)
    monkeypatch.setattr(
        svc, "missing_coverage", lambda conn, t, a, b, *, feed, dataset="daily": state["gaps"](dataset)
    )

    def insert(body, feasibility, jobs, snapshot):
        state["inserted"] = (feasibility, dict(jobs), snapshot)
        return "suite"

    monkeypatch.setattr(svc.repo, "insert_suite", insert)
    monkeypatch.setattr(svc.repo, "unfinished_suite", lambda body, snapshot: nullcontext(state.get("running")))
    monkeypatch.setattr(svc.repo, "get_suite", lambda sid: sid)
    return state


def _body(**kw) -> SuiteCreate:
    return SuiteCreate(alpha_id="00000000-0000-0000-0000-000000000001", tier=LiquidityTier.TOP100, **kw)


def test_catalog_is_unique_and_inside_the_alpaca_era() -> None:
    assert len({s.key for s in SCENARIOS}) == len(SCENARIOS)
    assert all(s.start >= date(2016, 1, 1) for s in SCENARIOS)
    covid = scenario("covid_crash_2020")
    assert (covid.start, covid.end) == (date(2019, 10, 16), date(2020, 8, 16))


def test_infeasible_scenarios_say_why(env: dict) -> None:
    out = {f.key: f for f in svc.check_suite(_body())}
    assert "Alpaca data starts" in out["brexit_2016"].reason
    assert "hold-out" in out["tariffs_2025"].reason
    assert out["covid_crash_2020"].feasible and out["covid_crash_2020"].members == 100
    assert {f.key: f for f in svc.check_suite(_body(include_test_period=True))}["tariffs_2025"].feasible
    assert {f.key: f for f in svc.check_suite(_body(warmup_days=0))}["brexit_2016"].feasible


def test_tiers_are_ranked_at_the_start_of_each_window(env: dict) -> None:
    svc.check_suite(_body())
    assert scenario("covid_crash_2020").start in env["as_of"]


def test_small_or_uncovered_universes_are_not_run(env: dict) -> None:
    env["gaps"] = lambda dataset: {"S1": []}
    f = {x.key: x for x in svc.check_suite(_body())}["svb_2023"]
    assert not f.feasible and f.missing_tickers == ["S1"] and f.missing_dataset == "daily"
    env["members"] = ["S1"]
    assert "only 1 of 100" in {x.key: x for x in svc.check_suite(_body())}["svb_2023"].reason
    with pytest.raises(ShunyaError, match="No scenario can run"):
        svc.create_suite(_body())


def test_close_mode_needs_preclose_bars(env: dict) -> None:
    env["alpha"] = {**ALPHA, "finstrat_config": {"execution_mode": "close"}}
    env["gaps"] = lambda dataset: {"S1": []} if dataset == "preclose" else {}
    f = {x.key: x for x in svc.check_suite(_body())}["svb_2023"]
    assert not f.feasible and f.missing_dataset == "preclose"


def test_suite_queues_one_job_per_feasible_scenario_with_the_frozen_alpha(env: dict) -> None:
    svc.create_suite(_body())
    feasibility, jobs, snapshot = env["inserted"]
    assert set(jobs) == {f.key for f in feasibility if f.feasible} and len(feasibility) == len(SCENARIOS)
    job = jobs["covid_crash_2020"]
    assert job.report_start == date(2019, 10, 16) and job.fin_ts.start_date == "2018-09-11"
    assert job.fin_ts.end_date == "2020-08-16" and job.benchmark_ticker == "SPY"
    assert snapshot == ALPHA


def test_a_retry_returns_the_suite_that_is_still_running(env: dict) -> None:
    env["running"] = "first"
    assert svc.create_suite(_body()) == "first"
    assert env["inserted"] is None and env["as_of"] == []


def test_summary_counts_only_finished_scenarios() -> None:
    def result(key: str, status: JobStatus | None, **metrics: float) -> ScenarioResult:
        return ScenarioResult(
            key=key, label=key, regime="bear", event=date(2020, 1, 1), start=date(2020, 1, 1), end=date(2020, 2, 1),
            data_start=date(2019, 1, 1), feasible=status is not None, status=status, metrics=metrics or None,
        )

    s = summarize(
        [
            result("a", JobStatus.SUCCEEDED, total_return_pct=4.0, max_drawdown_pct=5.0, excess_return_pct=1.0),
            result("b", JobStatus.SUCCEEDED, total_return_pct=-2.0, max_drawdown_pct=9.0, excess_return_pct=-1.0),
            result("c", JobStatus.QUEUED),
            result("d", None),
        ]
    )
    assert (s.finished, s.total, s.positive, s.beat_benchmark) == (2, 3, 1, 1)
    assert (s.median_return_pct, s.worst_return_pct, s.worst_drawdown_pct, s.median_sharpe) == (1.0, -2.0, 9.0, None)
