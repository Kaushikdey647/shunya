"""Pydantic models shared by the Shunya library and the HTTP API (`api`) (FinTS / FinStrat / FinBT)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from ..enums import BreachMode, DecayMode, NanPolicy, Neutralization, TemporalMode

BarUnitLiteral = Literal["SECONDS", "MINUTES", "HOURS", "DAYS", "WEEKS", "MONTHS", "YEARS"]
FeatureModeLiteral = Literal["full", "ohlcv_only"]
TradingAxisModeLiteral = Literal["observed", "canonical"]
MarketDataProviderLiteral = Literal["auto", "timescale", "alpaca", "best_effort"]



class BarSpecModel(BaseModel):
    """Pydantic bar cadence for FinTS HTTP and library requests."""
    unit: BarUnitLiteral = "DAYS"
    step: int = Field(default=1, ge=1)


class FinTsRequest(BaseModel):
    """Validated FinTS job payload shared by API and library callers."""
    schema_version: int = Field(default=1, ge=1, description="Bump when persisted FinTs job JSON shape changes.")
    start_date: str
    end_date: str
    ticker_list: list[str] = Field(default_factory=list)
    bar_spec: Optional[BarSpecModel] = None
    market_data_provider: MarketDataProviderLiteral = "auto"
    attach_fundamentals: bool = False
    attach_fundamentals_annual: bool = False
    feature_mode: FeatureModeLiteral = "full"
    require_history_bars: Optional[int] = Field(default=None, ge=1)
    trading_axis_mode: TradingAxisModeLiteral = "observed"
    strict_trading_grid: bool = False
    strict_provider_universe: bool = True
    strict_ohlcv: bool = True
    strict_empty: bool = True


class FinStratConfig(BaseModel):
    """FinStrat runtime parameters for signal decay and neutralization."""
    decay_mode: DecayMode = DecayMode.EMA
    decay: float = Field(default=0.0, ge=0.0, lt=1.0)
    decay_window: int = Field(default=1, ge=1)
    signal_delay: int = Field(default=0, ge=0)
    nan_policy: NanPolicy = NanPolicy.STRICT
    temporal_mode: TemporalMode = TemporalMode.BAR_STEP
    neutralization: Neutralization = Neutralization.MARKET

    @field_validator("neutralization", mode="before")
    @classmethod
    def _neutralization_legacy_group(cls, v: object) -> object:
        """Stored alphas may still have neutralization='group' (old FinStrat default path)."""
        if v == Neutralization.GROUP:
            return Neutralization.SECTOR
        return v

    truncation: float = Field(default=0.0, ge=0.0, lt=0.5)
    max_single_weight: Optional[float] = Field(default=None, gt=0.0, le=1.0)


class FinBtConfig(BaseModel):
    """FinBT backtest cash, costs, and portfolio constraint settings."""
    cash: float = Field(default=100_000.0, gt=0.0)
    commission: float = Field(default=0.0, ge=0.0)
    slippage_pct: float = Field(default=0.0, ge=0.0)
    group_column: Optional[str] = None
    sector_gross_cap_fraction: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    sector_cap_mode: BreachMode = BreachMode.RESCALE
    sector_group_column: str = "Sector"
    group_net_cap_fraction: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    turnover_budget_fraction: Optional[float] = Field(default=None, gt=0.0, le=2.0)
    adv_participation_fraction: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    constraints_mode: BreachMode = BreachMode.RESCALE
    validate_finite_targets: bool = True
