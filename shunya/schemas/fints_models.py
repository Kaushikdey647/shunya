"""Pydantic models shared by the Shunya library and the HTTP API (`api`) (FinTS / FinStrat / FinBT)."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator

from ..algorithm.backtest_config import ConstraintsConfig, CostModel
from ..data.fints_config import FinTsConfig
from ..enums import (
    BreachMode,
    DecayMode,
    MarketDataMode,
    NanPolicy,
    Neutralization,
    TemporalMode,
)



class FinTsRequest(FinTsConfig):
    """FinTS job payload: :class:`FinTsConfig` plus the API's provider choice and schema version."""
    schema_version: int = Field(default=1, ge=1, description="Bump when persisted FinTs job JSON shape changes.")
    market_data_provider: MarketDataMode = MarketDataMode.AUTO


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
    slippage_frac: float = Field(default=0.0, ge=0.0)
    group_column: Optional[str] = None
    sector_gross_cap_fraction: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    sector_cap_mode: BreachMode = BreachMode.RESCALE
    sector_group_column: str = "Sector"
    group_net_cap_fraction: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    turnover_budget_fraction: Optional[float] = Field(default=None, gt=0.0, le=2.0)
    adv_participation_fraction: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    constraints_mode: BreachMode = BreachMode.RESCALE
    validate_finite_targets: bool = True

    def costs(self) -> CostModel:
        """Cost fields as the :class:`CostModel` that :class:`FinBT` takes."""
        return CostModel(commission=self.commission, slippage_frac=self.slippage_frac)

    def constraints(self) -> ConstraintsConfig:
        """Constraint fields as the :class:`ConstraintsConfig` that :class:`FinBT` takes."""
        return ConstraintsConfig(
            sector_gross_cap_fraction=self.sector_gross_cap_fraction,
            sector_cap_mode=self.sector_cap_mode,
            sector_group_column=self.sector_group_column,
            group_net_cap_fraction=self.group_net_cap_fraction,
            turnover_budget_fraction=self.turnover_budget_fraction,
            adv_participation_fraction=self.adv_participation_fraction,
            constraints_mode=self.constraints_mode,
        )
