"""Universe CRUD, membership and analytics models."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator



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
