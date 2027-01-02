"""Algorithm models: what a file in the algorithms folder defines, and the AI review of its results."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from shunya.enums import LiquidityTier
from shunya.schemas import FinBtConfig

_SOURCE_MAX = 524_288  # 512 KiB, aligned with shunya.algorithm.inline_alpha


class AlgorithmBacktest(BaseModel):
    """The ``BACKTEST`` dict of an algorithm file. Set exactly one of ``index``, ``universe``, ``tickers`` and ``tier``."""
    model_config = ConfigDict(extra="forbid")

    index: str | None = Field(default=None, max_length=64, description="Index code, e.g. SP100.")
    universe: str | None = Field(default=None, max_length=128, description="Name of a saved universe.")
    tickers: list[str] = Field(default_factory=list)
    tier: LiquidityTier | None = Field(
        default=None, description="Most traded companies of each month, e.g. top200; free of survivorship bias."
    )
    benchmark: str | None = Field(
        default=None, max_length=32, description="Ticker, e.g. SPY. Default: cap-weighted return of the members."
    )
    include_test_period: bool = Field(default=False, description="Show results from 2025-01-01 onward too.")
    skip_missing: bool = Field(default=True, description="Drop index or universe members without bars.")
    finbt: FinBtConfig = Field(default_factory=FinBtConfig)

    @model_validator(mode="after")
    def _one_source_of_tickers(self) -> Self:
        if sum(map(bool, (self.index, self.universe, self.tickers, self.tier))) != 1:
            raise ValueError("set exactly one of index, universe, tickers and tier")
        if self.tier and not self.benchmark:
            raise ValueError("a tier needs a benchmark ticker, e.g. SPY: its members change every month")
        return self


class AlphaOut(BaseModel):
    """An algorithm file, or the stored copy of one that was removed (see ``error``)."""
    id: str | None = Field(description="Null when the file has never been valid.")
    name: str
    file: str
    description: str | None = None
    source_code: str
    finstrat_config: dict[str, Any] = Field(default_factory=dict)
    backtest: AlgorithmBacktest | None = None
    error: str | None = Field(default=None, description="Why it cannot run; null when it can.")
    warnings: list[str] = Field(default_factory=list)
    updated_at: datetime | None = None


class AlphaListOut(BaseModel):
    """Algorithms found in ``folder``."""
    folder: str
    algorithms: list[AlphaOut]


class AlphaAssistBacktestReviewRequest(BaseModel):
    """POST body to review backtest metrics against alpha source."""
    source_code: str = Field(..., max_length=_SOURCE_MAX)
    alpha_name: str | None = Field(default=None, max_length=128)
    alpha_description: str | None = Field(default=None, max_length=2048)
    metrics: dict[str, Any] = Field(default_factory=dict)
    result_summary: dict[str, Any] | None = None


class AlphaAssistBacktestReviewResponse(BaseModel):
    """Bullets of the AI review."""

    summary_points: list[str] = Field(default_factory=list)
    risk_points: list[str] = Field(default_factory=list)
