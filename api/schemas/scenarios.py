"""Scenario suite request / response models."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from shunya.enums import BarDataset, JobStatus, LiquidityTier
from shunya.schemas import FinBtConfig


class SuiteCreate(BaseModel):
    """Evaluate one alpha on every feasible scenario with a point-in-time liquidity tier."""

    model_config = ConfigDict(extra="forbid")
    alpha_id: str
    tier: LiquidityTier = LiquidityTier.TOP500
    warmup_days: int = Field(
        default=400, ge=0, le=1500, description="Calendar days of history loaded before each window for look-backs."
    )
    finbt: FinBtConfig = Field(default_factory=FinBtConfig)
    finstrat_override: dict[str, Any] | None = None
    benchmark_ticker: str = Field(default="SPY", min_length=1, max_length=32)
    include_test_period: bool = Field(default=False, description="Also run scenarios that reach into the hold-out period.")


class ScenarioFeasibility(BaseModel):
    """Whether one scenario can run on the stored data."""

    key: str
    label: str
    regime: str
    event: date
    start: date
    end: date = Field(description="Exclusive.")
    data_start: date
    feasible: bool = False
    reason: str | None = None
    members: int = 0
    missing_tickers: list[str] = Field(default_factory=list)
    missing_dataset: BarDataset | None = None


class ScenarioResult(ScenarioFeasibility):
    """Feasibility plus the outcome of the scenario's backtest job."""

    job_id: str | None = None
    status: JobStatus | None = None
    error_message: str | None = None
    metrics: dict[str, Any] | None = None


class SuiteSummary(BaseModel):
    """Aggregate of the finished scenarios."""

    finished: int
    total: int
    positive: int
    beat_benchmark: int
    median_return_pct: float | None = None
    worst_return_pct: float | None = None
    worst_drawdown_pct: float | None = None
    median_sharpe: float | None = None


class SuiteOut(BaseModel):
    """A scenario suite and its per-scenario results."""

    id: str
    alpha_id: str
    alpha_name: str | None = None
    tier: LiquidityTier
    config: dict[str, Any]
    created_at: datetime
    scenarios: list[ScenarioResult]
    summary: SuiteSummary
