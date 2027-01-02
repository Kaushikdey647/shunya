"""Scenario suites: check which historical test cases an alpha can run on, then queue one backtest for each."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from sqlalchemy import Connection

from api.backtest_windows import BACKTEST_TEST_START
from api.repositories import alphas as alphas_repo
from api.services.algorithms import require_runnable
from api.repositories import scenario_suites as repo
from api.schemas import BacktestCreate
from api.schemas.scenarios import ScenarioFeasibility, SuiteCreate, SuiteOut
from shunya.data.market_data.settings import market_data_settings
from shunya.data.scenarios import SCENARIOS, Scenario
from shunya.data.timescale.alpaca_fetch import SIP_HISTORY_START
from shunya.data.timescale.alpaca_write import last_closed_date, missing_coverage
from shunya.data.timescale.liquidity import tier_members
from shunya.db.engine import connect
from shunya.enums import BarDataset, ExecutionMode
from shunya.errors import ErrorCode, ShunyaError
from shunya.schemas import FinTsRequest, finstrat_params


def _feasibility(conn: Connection, s: Scenario, body: SuiteCreate, mode: ExecutionMode) -> tuple[ScenarioFeasibility, list[str]]:
    """Whether ``s`` can run, why not, and its members at the start of the window."""
    data_start = s.start - timedelta(days=body.warmup_days)
    out = ScenarioFeasibility(
        key=s.key, label=s.label, regime=s.regime, event=s.event, start=s.start, end=s.end, data_start=data_start
    )
    holdout = date.fromisoformat(BACKTEST_TEST_START)
    if data_start < SIP_HISTORY_START:
        out.reason = f"needs history from {data_start}; Alpaca data starts {SIP_HISTORY_START}"
        return out, []
    if s.end > holdout and not body.include_test_period:
        out.reason = f"reaches into the hold-out period from {BACKTEST_TEST_START}"
        return out, []
    if s.end - timedelta(days=1) > last_closed_date():
        out.reason = "the window is not over yet"
        return out, []
    feed = market_data_settings().stored_feed
    members = tier_members(conn, s.start, body.tier, feed=feed)
    out.members = len(members)
    if len(members) < body.tier.size:
        out.reason = (
            f"only {len(members)} of {body.tier.size} companies have stored bars before {s.start}; run "
            f"`shunya-timescale ingest-bars --scope assets --top {2 * body.tier.size} --start 2016-01-01`"
        )
        return out, []
    gaps = missing_coverage(conn, [*members, body.benchmark_ticker], data_start, s.end - timedelta(days=1), feed=feed)
    dataset = BarDataset.DAILY
    if not gaps and mode is ExecutionMode.CLOSE:
        dataset = BarDataset.PRECLOSE
        gaps = missing_coverage(conn, members, data_start, s.end - timedelta(days=1), feed=feed, dataset=dataset)
    if gaps:
        out.missing_tickers = sorted(gaps)
        out.missing_dataset = dataset
        out.reason = f"{dataset} bars missing for {len(gaps)} symbols"
        return out, []
    out.feasible = True
    return out, members


def _job(s: ScenarioFeasibility, members: list[str], body: SuiteCreate) -> BacktestCreate:
    return BacktestCreate(
        alpha_id=body.alpha_id,
        fin_ts=FinTsRequest(
            ticker_list=members, start_date=s.data_start.isoformat(), end_date=s.end.isoformat(), market_data_provider="timescale"
        ),
        finbt=body.finbt,
        finstrat_override=body.finstrat_override,
        benchmark_ticker=body.benchmark_ticker,
        report_start=s.start,
        include_test_period_in_results=body.include_test_period,
    )


def _alpha(body: SuiteCreate) -> dict[str, Any]:
    return require_runnable(body.alpha_id).model_dump()


def check_suite(body: SuiteCreate) -> list[ScenarioFeasibility]:
    """Feasibility of every scenario, without running anything."""
    return [f for f, _ in _check(body, _alpha(body))]


def _check(body: SuiteCreate, alpha: dict[str, Any]) -> list[tuple[ScenarioFeasibility, list[str]]]:
    mode = finstrat_params(alpha["finstrat_config"], body.finstrat_override).execution_mode
    with connect() as conn:
        return [_feasibility(conn, s, body, mode) for s in SCENARIOS]


def create_suite(body: SuiteCreate) -> SuiteOut:
    """Store the suite and queue one backtest per feasible scenario, or return the same suite if it is still running."""
    alpha = _alpha(body)
    snapshot = alphas_repo.snapshot(alpha)
    with repo.unfinished_suite(body, snapshot) as suite_id:
        if suite_id is None:
            suite_id = _insert(body, alpha, snapshot)
    out = repo.get_suite(suite_id)
    assert out is not None
    return out


def _insert(body: SuiteCreate, alpha: dict[str, Any], snapshot: dict[str, Any]) -> str:
    checked = _check(body, alpha)
    jobs = [(f.key, _job(f, members, body)) for f, members in checked if f.feasible]
    if not jobs:
        raise ShunyaError(
            "No scenario can run with the stored data: " + "; ".join(sorted({f.reason or "" for f, _ in checked})),
            code=ErrorCode.DATA_INCOMPLETE,
            http_status=409,
        )
    return repo.insert_suite(body, [f for f, _ in checked], jobs, snapshot)
