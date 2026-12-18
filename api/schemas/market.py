"""Equity index, instrument search, OHLCV, health and market snapshot models."""

from __future__ import annotations

from typing import Literal, Optional, Self

from pydantic import BaseModel, Field, model_validator



class EquityIndexOut(BaseModel):
    """One equity index row from the Postgres index catalog."""
    code: str
    display_name: str
    member_count: int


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
