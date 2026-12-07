"""Pydantic request and response models for the HTTP API."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal, Optional, Self
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator

from api.alpha_validation import validate_import_ref
from shunya.schemas import (
    BarSpecModel,
    BarUnitLiteral,
    ConstraintsModeLiteral,
    DecayModeLiteral,
    FeatureModeLiteral,
    FinBtConfig,
    FinStratConfig,
    FinTsRequest,
    MarketDataProviderLiteral,
    NanPolicyLiteral,
    NeutralizationLiteral,
    SectorCapModeLiteral,
    TemporalModeLiteral,
    TradingAxisModeLiteral,
)

_SOURCE_MAX = 524_288  # 512 KiB, aligned with api.inline_alpha


class AlphaCreate(BaseModel):
    """POST body to persist a new alpha (import_ref and/or source_code required)."""
    name: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")
    description: Optional[str] = Field(default=None, max_length=2048)
    import_ref: Optional[str] = Field(default=None, max_length=256)
    source_code: Optional[str] = Field(default=None, max_length=_SOURCE_MAX)
    finstrat_config: FinStratConfig = Field(default_factory=FinStratConfig)
    default_universe_id: Optional[str] = Field(default=None, max_length=64)

    @field_validator("import_ref", "source_code", mode="before")
    @classmethod
    def _blank_to_none(cls, v: object) -> object:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return v

    @field_validator("default_universe_id", mode="before")
    @classmethod
    def _blank_universe_id(cls, v: object) -> object:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return v

    @model_validator(mode="after")
    def _ref_or_source(self) -> Self:
        if not (self.import_ref or self.source_code):
            raise ValueError("Provide import_ref and/or non-empty source_code (at least one).")
        if self.import_ref is not None:
            try:
                validate_import_ref(self.import_ref)
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
        return self


class AlphaPatch(BaseModel):
    """PATCH body with optional fields for an existing alpha."""
    name: Optional[str] = Field(default=None, min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")
    description: Optional[str] = Field(default=None, max_length=2048)
    import_ref: Optional[str] = Field(default=None, max_length=256)
    source_code: Optional[str] = Field(default=None, max_length=_SOURCE_MAX)
    finstrat_config: Optional[FinStratConfig] = None
    default_universe_id: Optional[str] = Field(default=None, max_length=64)

    @field_validator("import_ref", "source_code", mode="before")
    @classmethod
    def _blank_to_none(cls, v: object) -> object:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return v

    @field_validator("default_universe_id", mode="before")
    @classmethod
    def _blank_universe_id_patch(cls, v: object) -> object:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return v


class AlphaOut(BaseModel):
    """Stored alpha definition returned by alpha CRUD routes."""
    id: str
    name: str
    description: Optional[str]
    import_ref: Optional[str]
    source_code: Optional[str]
    finstrat_config: dict[str, Any]
    default_universe_id: Optional[str] = None
    created_at: datetime
    updated_at: datetime


# --- User-defined universes -------------------------------------------------


class UniverseCreate(BaseModel):
    """POST body to create a named user universe."""
    name: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9 _-]+$")
    description: Optional[str] = Field(default=None, max_length=2048)


class UniversePatch(BaseModel):
    """PATCH body for universe name or description."""
    name: Optional[str] = Field(default=None, min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9 _-]+$")
    description: Optional[str] = Field(default=None, max_length=2048)


class UniverseOut(BaseModel):
    """User universe metadata including member_count."""
    id: str
    name: str
    description: Optional[str]
    member_count: int = 0
    created_at: datetime
    updated_at: datetime


class UniverseMemberOut(BaseModel):
    """One universe member with optional sector/industry labels."""
    ticker: str
    long_name: Optional[str] = None
    sector_disp: Optional[str] = None
    industry_disp: Optional[str] = None


class UniverseMembersMutationOut(BaseModel):
    """Result of POST add or DELETE remove members."""

    changed: int
    member_count: int


class UniverseTickerListOut(BaseModel):
    """Flat ticker list for a universe constituents endpoint."""
    tickers: list[str]


class UniverseMembersAddRequest(BaseModel):
    """POST body listing tickers to add (deduped uppercase)."""
    tickers: list[str] = Field(..., min_length=1, max_length=500)

    @field_validator("tickers", mode="before")
    @classmethod
    def _norm_tickers(cls, v: object) -> object:
        if not isinstance(v, list):
            return v
        out: list[str] = []
        seen: set[str] = set()
        for raw in v:
            t = str(raw).strip().upper()
            if not t or t in seen:
                continue
            seen.add(t)
            out.append(t)
        return out


class UniverseMembersReplaceRequest(BaseModel):
    """PUT body replacing the full membership list."""
    tickers: list[str] = Field(default_factory=list, max_length=5000)

    @field_validator("tickers", mode="before")
    @classmethod
    def _norm_replace(cls, v: object) -> object:
        if not isinstance(v, list):
            return v
        out: list[str] = []
        seen: set[str] = set()
        for raw in v:
            t = str(raw).strip().upper()
            if not t or t in seen:
                continue
            seen.add(t)
            out.append(t)
        return out


class UniverseBreakdownSlice(BaseModel):
    """One sector or industry slice in a universe summary chart."""
    label: str
    count: int
    fraction: float = Field(..., description="Share of classified members (0..1).")


class UniverseSummaryOut(BaseModel):
    """Fundamental breakdown and coverage stats for a universe."""
    member_count: int
    classified_for_breakdown_count: int
    sector_breakdown: list[UniverseBreakdownSlice] = Field(default_factory=list)
    industry_breakdown: list[UniverseBreakdownSlice] = Field(default_factory=list)
    market_cap_coverage_count: int = 0
    median_market_cap: Optional[float] = None


class UniverseTickerWeight(BaseModel):
    """Ticker with portfolio weight in concentration analytics."""
    ticker: str
    weight: float


class UniverseConcentrationOut(BaseModel):
    """HHI and concentration ratios on market-cap weights (equal-weight fallback)."""

    hhi: float
    cr5: float
    cr10: float
    weight_mode: Literal["mcap", "equal"] = "mcap"
    mcap_weights_partial: bool = False
    top_holdings: list[UniverseTickerWeight] = Field(default_factory=list)


class UniverseXsVolPoint(BaseModel):
    """Cross-sectional volatility on one aligned date."""
    date: str
    xs_vol: float


class UniversePcaScorePoint(BaseModel):
    """PCA score on one aligned date."""
    date: str
    score: float


class UniverseTickerLoading(BaseModel):
    """Ticker loading on a principal component."""
    ticker: str
    loading: float


class UniversePcaLoadingsScatterPoint(BaseModel):
    """PC1/PC2 loading pair for scatter plots."""
    ticker: str
    pc1_loading: float
    pc2_loading: float


class UniverseReturnAnalyticsOut(BaseModel):
    """Panel analytics from aligned adjusted daily closes (``alpaca_bars_daily``); ``source`` is the feed."""

    universe_id: str
    period: str
    interval: str
    source: str
    start_date: str
    end_date_exclusive: str
    tickers: list[str]
    n_observations: int
    alignment: str = Field(
        default="inner_dates_all_tickers_have_finite_close",
        description="Rows kept only where every ticker has a valid close before returns.",
    )
    correlation_simple: list[list[float]]
    correlation_log: list[list[float]]
    cross_sectional_vol: list[UniverseXsVolPoint]
    pca_explained_variance_ratio: list[float]
    pca_pc1_loadings: list[UniverseTickerLoading]
    pca_pc2_loadings: list[UniverseTickerLoading] = Field(default_factory=list)
    pca_pc1_scores: list[UniversePcaScorePoint]
    pca_loadings_scatter: list[UniversePcaLoadingsScatterPoint] = Field(default_factory=list)
    concentration: UniverseConcentrationOut


class BacktestCreate(BaseModel):
    """POST body to queue a backtest (index, universe, or explicit tickers)."""
    alpha_id: str
    index_code: Optional[str] = Field(default=None, max_length=64)
    universe_id: Optional[str] = Field(default=None, max_length=64)
    fin_ts: FinTsRequest
    finstrat_override: Optional[FinStratConfig] = None
    finbt: FinBtConfig = Field(default_factory=FinBtConfig)
    benchmark_ticker: Optional[str] = Field(
        default=None,
        max_length=32,
        description="Explicit benchmark (e.g. SPY). Omitted: cap-weighted total return of the backtest's members.",
    )
    include_test_period_in_results: bool = Field(
        default=False,
        description="If false, stored metrics and series exclude the test window (2025-01-01 onward).",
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
        if ic and uid:
            raise ValueError("Set at most one of index_code and universe_id.")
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


class EquityIndexOut(BaseModel):
    """One equity index row from the Postgres index catalog."""
    code: str
    display_name: str
    member_count: int


class BacktestJobOut(BaseModel):
    """Backtest job status row from Postgres."""
    id: str
    alpha_id: str
    alpha_name: Optional[str] = None
    index_code: Optional[str] = None
    universe_id: Optional[str] = None
    include_test_period_in_results: bool = False
    status: Literal["queued", "running", "succeeded", "failed"]
    error_message: Optional[str] = None
    error_code: Optional[str] = None
    result_summary: Optional[dict[str, Any]] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None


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
    status: Literal["queued", "running", "succeeded", "failed"]
    tickers: list[str]
    start: date
    end: date
    feed: str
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
    benchmark: Optional[dict[str, Any]] = None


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


class InstrumentSearchQuote(BaseModel):
    """One quote hit from instrument search."""
    symbol: str
    shortname: Optional[str] = None
    longname: Optional[str] = None
    exchange: Optional[str] = None
    quote_type: Optional[str] = None


class InstrumentSearchNewsItem(BaseModel):
    """One news hit bundled with instrument search."""
    title: str
    link: Optional[str] = None
    publisher: Optional[str] = None


class InstrumentNavLink(BaseModel):
    """External navigation link from search results."""
    title: str
    url: str


class InstrumentSearchResponse(BaseModel):
    """Quotes, news, and nav links for a search query."""
    quotes: list[InstrumentSearchQuote]
    news: list[InstrumentSearchNewsItem]
    nav_links: list[InstrumentNavLink] = Field(default_factory=list)


class InstrumentTickerNewsItem(BaseModel):
    """Ticker-scoped news story (structured where available)."""

    title: str
    link: Optional[str] = None
    publisher: Optional[str] = None
    published_at: Optional[str] = None
    story_id: Optional[str] = None
    content_type: Optional[str] = None
    summary: Optional[str] = None
    description: Optional[str] = None
    provider_url: Optional[str] = None
    provider_source_id: Optional[str] = None
    canonical_site: Optional[str] = None
    canonical_region: Optional[str] = None
    canonical_lang: Optional[str] = None
    is_hosted: Optional[bool] = None
    thumbnail_url: Optional[str] = None
    editors_pick: Optional[bool] = None
    is_premium_news: Optional[bool] = None
    is_premium_free_news: Optional[bool] = None


class InstrumentTickerNewsResponse(BaseModel):
    """Ticker-scoped news list for the instrument news route."""
    symbol: str
    news: list[InstrumentTickerNewsItem]


class OhlcvBar(BaseModel):
    """Single OHLCV bar in an instrument or snapshot response."""
    time: str
    open: float
    high: float
    low: float
    close: float
    volume: Optional[float] = None

class OhlcvProvenance(BaseModel):
    """How OHLCV was resolved: storage read path vs upstream semantics (canonical client contract)."""

    read_path: Literal["timescale", "live_fetch"]
    upstream_source_id: str
    route_rule_id: Optional[str] = None
    attempted_sources: Optional[list[str]] = None
    partial_coverage: Optional[bool] = None


class InstrumentOhlcvResponse(BaseModel):
    """OHLCV series with Timescale / live-fetch provenance."""
    symbol: str
    interval: str
    period: str
    bars: list[OhlcvBar]
    provenance: Optional[OhlcvProvenance] = None

HealthComponentStatusLiteral = Literal["ok", "error", "skipped"]
OverallHealthStatusLiteral = Literal["ok", "degraded", "error"]


class HealthComponentModel(BaseModel):
    """Single dependency probe result for health checks."""
    status: HealthComponentStatusLiteral
    latency_ms: float = Field(ge=0.0)


class HealthResponseModel(BaseModel):
    """Aggregated API health across backend, Postgres, and Alpaca."""
    status: OverallHealthStatusLiteral
    backend: HealthComponentModel
    database: HealthComponentModel
    alpaca: HealthComponentModel


MoversKindLiteral = Literal["gainers", "losers", "active"]


class MarketSnapshotRow(BaseModel):
    """One symbol row in a batched market snapshot."""
    symbol: str
    last: Optional[float] = None
    pct_change_1d: Optional[float] = None
    volume: Optional[float] = None
    sparkline_close: list[float] = Field(default_factory=list)
    provenance: Optional[OhlcvProvenance] = None


class MarketSnapshotRequest(BaseModel):
    """POST body listing up to 32 symbols for snapshot OHLCV."""
    symbols: list[str] = Field(..., min_length=1, max_length=32)

    @model_validator(mode="after")
    def _non_empty_symbols(self) -> Self:
        if not self.symbols:
            raise ValueError("symbols must be non-empty")
        return self


class MarketSnapshotResponse(BaseModel):
    """Batched snapshot rows built from stored or live bars."""
    rows: list[MarketSnapshotRow]


class MarketMoverRow(BaseModel):
    """One screener mover row."""
    ticker: str
    price: Optional[float] = None
    pct_change: Optional[float] = None
    volume: Optional[float] = None


class MarketMoversResponse(BaseModel):
    """Gainers, losers, or active list from the market screener."""
    kind: MoversKindLiteral
    rows: list[MarketMoverRow]


class MarketHeadlineItem(BaseModel):
    """One market-wide headline."""
    title: str
    publisher: Optional[str] = None
    link: Optional[str] = None
    published_at: Optional[str] = None


class MarketHeadlinesResponse(BaseModel):
    """Headline list for the market overview."""
    headlines: list[MarketHeadlineItem]


# --- Alpha editor (lint / assist) ---


class AlphaLintBodyRequest(BaseModel):
    """POST body with alpha source to lint via pyright."""
    source_body: str = Field(..., max_length=_SOURCE_MAX)

    @field_validator("source_body", mode="before")
    @classmethod
    def _strip_body(cls, v: object) -> object:
        if isinstance(v, str):
            return v
        return v


class AlphaLintDiagnostic(BaseModel):
    """One pyright diagnostic on wrapped alpha source."""
    severity: str
    message: str
    startLineNumber: int
    startColumn: int
    endLineNumber: int
    endColumn: int


class AlphaLintBodyResponse(BaseModel):
    """Lint diagnostics for an alpha function body."""
    diagnostics: list[AlphaLintDiagnostic]


class AlphaAssistBodyRequest(BaseModel):
    """POST body for LLM assist on alpha source."""
    source_body: str = Field(..., max_length=_SOURCE_MAX)
    alpha_name: Optional[str] = Field(default=None, max_length=128)
    alpha_description: Optional[str] = Field(default=None, max_length=2048)


class AlphaAssistMarker(BaseModel):
    """Editor marker mirroring an assist issue range."""
    severity: str
    message: str
    startLineNumber: int
    startColumn: int
    endLineNumber: int
    endColumn: int


class AlphaAssistIssue(BaseModel):
    """Assist suggestion with optional corrected_body."""
    id: str
    severity: str
    message: str
    startLineNumber: int
    startColumn: int
    endLineNumber: int
    endColumn: int
    corrected_body: Optional[str] = None


class AlphaAssistBodyResponse(BaseModel):
    """``markers`` mirrors issue coordinates for older clients; prefer ``issues``."""

    issues: list[AlphaAssistIssue] = Field(default_factory=list)
    markers: list[AlphaAssistMarker] = Field(default_factory=list)


class AlphaAssistBacktestReviewRequest(BaseModel):
    """POST body to review backtest metrics against alpha source."""
    source_body: str = Field(..., max_length=_SOURCE_MAX)
    alpha_name: Optional[str] = Field(default=None, max_length=128)
    alpha_description: Optional[str] = Field(default=None, max_length=2048)
    metrics: dict[str, Any] = Field(default_factory=dict)
    result_summary: Optional[dict[str, Any]] = None

    @field_validator("source_body", mode="before")
    @classmethod
    def _strip_body(cls, v: object) -> object:
        return v if isinstance(v, str) else v


class AlphaAssistBacktestReviewResponse(BaseModel):
    """Structured bullets for UI; ``summary_markdown`` is kept for older clients."""

    summary_points: list[str] = Field(default_factory=list)
    risk_points: list[str] = Field(default_factory=list)
    summary_markdown: str = ""
    suggested_body: Optional[str] = None

# --- Trade desk: Alpaca account (equity-focused) --------------------------------

# --- Manual OMS order entry / blotter -----------------------------------------------
