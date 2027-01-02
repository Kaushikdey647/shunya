"""Pydantic models shared by the Shunya library and the HTTP API (`api`) (FinTS / FinBT)."""

from __future__ import annotations


from pydantic import BaseModel, ConfigDict, Field

from ..algorithm.backtest_config import ALPACA_COST_MODEL, ConstraintsConfig, CostModel
from ..data.fints_config import FinTsConfig
from ..enums import MarketDataMode


class FinTsRequest(FinTsConfig):
    """FinTS job payload: :class:`FinTsConfig` plus the API's provider choice and schema version."""
    schema_version: int = Field(default=1, ge=1, description="Bump when persisted FinTs job JSON shape changes.")
    market_data_provider: MarketDataMode = MarketDataMode.AUTO


class FinBtConfig(BaseModel):
    """FinBT backtest cash, costs and portfolio constraints (HTTP ``finbt`` body)."""
    model_config = ConfigDict(extra="forbid")
    cash: float = Field(default=100_000.0, gt=0.0)
    whole_shares: bool = Field(
        default=False, description="Hold whole shares as live trading does; matters when cash is small."
    )
    costs: CostModel = ALPACA_COST_MODEL
    constraints: ConstraintsConfig = ConstraintsConfig()
    group_column: str | None = None
    validate_finite_targets: bool = True
