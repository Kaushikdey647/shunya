"""Download / ingest / coverage and data summary / dashboard models."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Optional, Self

from pydantic import BaseModel, Field, field_validator, model_validator

from shunya.enums import Feed, JobStatus
from shunya.schemas import (
    FinTsRequest,
)


MAX_DOWNLOAD_TICKERS = 2000


class DownloadCreate(BaseModel):
    """POST body to queue a bar download + ingest (dates inclusive, YYYY-MM-DD)."""
    tickers: list[str] = Field(min_length=1, max_length=MAX_DOWNLOAD_TICKERS)
    start: date
    end: date

    @field_validator("tickers")
    @classmethod
    def _normalize_tickers(cls, v: list[str]) -> list[str]:
        out = sorted({t.strip().upper() for t in v if t and t.strip()})
        if not out:
            raise ValueError("tickers must be non-empty")
        return out

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end < self.start:
            raise ValueError("end must be on or after start")
        return self


class IngestJobOut(BaseModel):
    """Download / ingest job with progress counters."""
    id: str
    status: JobStatus
    tickers: list[str]
    start: date
    end: date
    feed: Feed
    phase: str
    total_symbols: int
    done_symbols: int
    bars_written: int
    error_message: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None


class CoverageOut(BaseModel):
    """Stored-bar coverage of a ticker set over an inclusive date range."""
    complete: bool
    missing: dict[str, list[list[str]]] = Field(default_factory=dict)


class DataSummaryRequest(FinTsRequest):
    """Fin-ts window for NaN counts and per-ticker risk metrics."""
    columns: Optional[list[str]] = Field(
        default=None,
        description="Subset of numeric columns for NaN counts; default all numeric columns.",
    )

    @model_validator(mode="after")
    def _data_summary_requires_tickers(self) -> Self:
        if not self.ticker_list:
            raise ValueError("ticker_list must be non-empty for data summary requests")
        return self


class TickerNanRow(BaseModel):
    """Per-column NaN counts for one ticker in a data summary."""
    ticker: str
    nan_counts: dict[str, int]


class TickerRiskRow(BaseModel):
    """Return and risk metrics for one ticker in a summary or dashboard."""
    ticker: str
    return_pct: Optional[float]
    log_return_pct: Optional[float] = None
    risk_ann_pct: Optional[float]
    sharpe: Optional[float]
    sortino: Optional[float]


class DataSummaryResponse(BaseModel):
    """NaN counts, columns used, and per-ticker risk metrics for a data summary."""

    tickers: list[str]
    columns_used: list[str]
    nan_counts: list[TickerNanRow]
    per_ticker_metrics: list[TickerRiskRow]
    bar_unit: str
    bar_step: int
    periods_per_year: float


DashboardBucketGranularityLiteral = Literal["day", "week", "month"]
DashboardBucketParamLiteral = Literal["auto", "day", "week", "month"]


class DashboardBucketMeta(BaseModel):
    """Heatmap column index with inclusive start/end timestamps."""
    index: int
    start: str
    end: str


class TickerDashboardRow(BaseModel):
    """Per-ticker coverage and risk row for the data dashboard."""
    ticker: str
    first_ts: Optional[str] = None
    last_ts: Optional[str] = None
    raw_bar_count: int = 0
    completeness_pct: float = 0.0
    longest_run_buckets: int = 0
    coverage: list[int] = Field(default_factory=list)
    return_pct: Optional[float] = None
    log_return_pct: Optional[float] = None
    risk_ann_pct: Optional[float] = None
    sharpe: Optional[float] = None
    sortino: Optional[float] = None


class ClassificationLabelCount(BaseModel):
    """Sector or industry label count in dashboard aggregates."""
    label: str
    count: int


class DataDashboardResponse(BaseModel):
    """Timescale OHLCV coverage heatmap and aggregate risk metrics."""
    interval: str
    source: str
    bucket_granularity: DashboardBucketGranularityLiteral
    bucket_auto_subsampled: bool = False
    reference_start: str
    reference_end: str
    bucket_count: int
    ticker_count: int
    truncated: bool = False
    aggregate_mean_completeness_pct: float
    aggregate_median_completeness_pct: float
    completeness_histogram: list[int]
    buckets: list[DashboardBucketMeta]
    tickers: list[TickerDashboardRow]
    per_ticker_metrics: list[TickerRiskRow]
    bar_unit: str
    bar_step: int
    periods_per_year: float
    max_buckets: int = 200
    sector_counts: list[ClassificationLabelCount] = Field(default_factory=list)
    industry_counts: list[ClassificationLabelCount] = Field(default_factory=list)
