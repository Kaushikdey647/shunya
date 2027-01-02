"""Scenario suites: feasibility check, creation and results."""

from __future__ import annotations


from fastapi import APIRouter, Query, status

from api.repositories import scenario_suites as repo
from api.scenario_suites import check_suite, create_suite
from api.schemas.scenarios import ScenarioFeasibility, SuiteCreate, SuiteOut
from shunya.errors import ErrorCode, ShunyaError

router = APIRouter(prefix="/scenario-suites", tags=["scenarios"])

_NOT_FOUND = "Scenario suite not found."


@router.post("/check", response_model=list[ScenarioFeasibility])
def check_scenarios(body: SuiteCreate) -> list[ScenarioFeasibility]:
    """Which scenarios the alpha can run on with the stored data."""
    return check_suite(body)


@router.post("", response_model=SuiteOut, status_code=status.HTTP_201_CREATED)
def create_scenario_suite(body: SuiteCreate) -> SuiteOut:
    """Queue one backtest per feasible scenario."""
    return create_suite(body)


@router.get("", response_model=list[SuiteOut])
def list_scenario_suites(alpha_id: str | None = None, limit: int = Query(default=20, ge=1, le=100)) -> list[SuiteOut]:
    """Newest suites first."""
    return repo.list_suites(alpha_id=alpha_id, limit=limit)


@router.get("/{suite_id}", response_model=SuiteOut)
def get_scenario_suite(suite_id: str) -> SuiteOut:
    """One suite with per-scenario results."""
    out = repo.get_suite(suite_id)
    if out is None:
        raise ShunyaError(_NOT_FOUND, code=ErrorCode.SCENARIO_SUITE_NOT_FOUND, http_status=404)
    return out


@router.delete("/{suite_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_scenario_suite(suite_id: str) -> None:
    """Delete a suite and its jobs."""
    if not repo.delete_suite(suite_id):
        raise ShunyaError(_NOT_FOUND, code=ErrorCode.SCENARIO_SUITE_NOT_FOUND, http_status=404)
