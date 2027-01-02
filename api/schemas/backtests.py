"""Backtest job, log and result models."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from shunya.enums import JobStatus, LiquidityTier
from shunya.schemas import (
    FinBtConfig,
    FinTsRequest,
    finstrat_params,
)


class BacktestCreate(BaseModel):
    """POST body to queue a backtest (index, universe, or explicit tickers)."""
    model_config = ConfigDict(extra="forbid")

    alpha_id: str
    index_code: str | None = Field(default=None, max_length=64)
    universe_id: str | None = Field(default=None, max_length=64)
    tier: LiquidityTier | None = Field(
        default=None, description="Most traded companies of each month; the members are looked up when the job runs."
    )
    fin_ts: FinTsRequest
    finstrat_override: dict[str, Any] | None = Field(
        default=None, description="Partial FinStrat params layered over the alpha's stored config."
    )
    finbt: FinBtConfig = Field(default_factory=FinBtConfig)
    benchmark_ticker: str | None = Field(
        default=None,
        max_length=32,
        description="Explicit benchmark (e.g. SPY). Omitted: cap-weighted total return of the backtest's members.",
    )
    include_test_period_in_results: bool = Field(
        default=False,
        description="If false, stored metrics and series exclude the test window (2025-01-01 onward).",
    )
    report_start: date | None = Field(
        default=None, description="Stay in cash before this session; earlier bars only feed look-backs."
    )
    omit_index_members_missing_ohlcv: bool = Field(
        default=False,
        description=(
            "When index_code is set: drop constituents with no OHLCV in the backtest window instead "
            "of failing; benchmark_ticker (if set) must still have bars. Default false (strict full universe)."
        ),
    )
    omit_universe_members_missing_ohlcv: bool = Field(
        default=False,
        description=(
            "When universe_id is set: drop members with no OHLCV in the backtest window instead of "
            "failing; benchmark_ticker (if set) must still have bars."
        ),
    )

    @field_validator("universe_id", mode="before")
    @classmethod
    def _blank_universe_id_bt(cls, v: object) -> object:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return v

    @model_validator(mode="after")
    def _tickers_index_or_universe(self) -> Self:
        ic = (self.index_code or "").strip()
        uid = (self.universe_id or "").strip()
        if sum(map(bool, (ic, uid, self.tier))) > 1:
            raise ValueError("Set at most one of index_code, universe_id and tier.")
        if self.tier:
            if not (self.benchmark_ticker or "").strip():
                raise ValueError("benchmark_ticker is required with tier: its members change every month.")
            return self
        if ic:
            return self
        if uid:
            try:
                UUID(uid)
            except ValueError as exc:
                raise ValueError("universe_id must be a valid UUID.") from exc
            return self
        if not self.fin_ts.ticker_list:
            raise ValueError(
                "fin_ts.ticker_list must be non-empty when neither index_code nor universe_id is set"
            )
        return self

    @field_validator("finstrat_override")
    @classmethod
    def _override_is_valid(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        if v is not None:
            finstrat_params({}, v)
        return v


class BacktestJobOut(BaseModel):
    """Backtest job status row from Postgres."""
    id: str
    alpha_id: str
    alpha_name: str | None = None
    index_code: str | None = None
    universe_id: str | None = None
    include_test_period_in_results: bool = False
    status: JobStatus
    error_message: str | None = None
    error_code: str | None = None
    result_summary: dict[str, Any] | None = None
    suite_id: str | None = None
    scenario_key: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class BacktestLogLineOut(BaseModel):
    """Single timestamped line from a job log stream."""
    ts: str
    message: str


class BacktestJobsDeleteBatchRequest(BaseModel):
    """Job ids to remove. Non-UUID strings are ignored. At most 200 unique valid UUIDs (see API)."""

    ids: list[str] = Field(..., min_length=1)


class BacktestJobsDeleteBatchOut(BaseModel):
    """Count of backtest jobs removed in a batch delete."""
    deleted: int


class BacktestResultOut(BaseModel):
    """Succeeded job metrics plus equity and turnover series."""
    job_id: str
    metrics: dict[str, Any]
    equity_curve: list[dict[str, Any]]
    turnover_history: list[dict[str, Any]]
    benchmark: dict[str, Any] | None = None
