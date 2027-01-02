"""Validated load settings for :class:`~shunya.data.fints.FinTs`."""

from __future__ import annotations

from typing import Annotated, Any

import pandas as pd
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from ..enums import ExecutionMode, FeatureMode, TradingAxisMode
from ..time.types import DateRange


def _iso_date(v: Any) -> Any:
    return v if isinstance(v, str) else pd.Timestamp(v).date().isoformat()


SessionDate = Annotated[str, BeforeValidator(_iso_date)]
"""ISO session date; ``date`` / ``datetime`` / ``pd.Timestamp`` inputs are converted."""


class FinTsConfig(BaseModel):
    """
    What :class:`~shunya.data.fints.FinTs` loads and how strictly it validates it.

    **Strict loading (defaults on):** ``strict_provider_universe`` fails if any requested ticker
    is missing from the provider frame; ``strict_ohlcv`` fails on partially non-finite or
    invalid OHLCV rows (not on gap rows); ``strict_empty`` fails on an empty download when
    symbols were requested.

    **Execution mode:** ``close`` loads bars as of the pre-close cutoff plus the closing-auction fill
    prices; ``open`` loads full daily bars. It must match the strategy's ``execution_mode``.

    **Features:** ``feature_mode='full'`` adds rolling indicators (needs **≥200** bars per
    series for ``SMA_200`` unless ``require_history_bars`` is set lower); ``'ohlcv_only'``
    keeps OHLCV + VWAP only.

    **Fundamentals:** ``attach_fundamentals`` adds quarterly ``fundamental_fields`` (default
    set when ``None``); ``attach_fundamentals_annual`` also adds the annual values as
    ``*_Annual`` columns.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    start_date: SessionDate
    end_date: SessionDate
    ticker_list: list[str] = Field(default_factory=list)
    execution_mode: ExecutionMode = ExecutionMode.OPEN
    attach_fundamentals: bool = False
    attach_fundamentals_annual: bool = False
    fundamental_fields: list[str] | None = None
    feature_mode: FeatureMode = FeatureMode.FULL
    require_history_bars: int | None = Field(default=None, ge=1)
    trading_axis_mode: TradingAxisMode = TradingAxisMode.OBSERVED
    strict_trading_grid: bool = False
    strict_provider_universe: bool = True
    strict_ohlcv: bool = True
    strict_empty: bool = True

    @model_validator(mode="after")
    def _start_not_after_end(self) -> FinTsConfig:
        DateRange.of(self.start_date, self.end_date)
        return self
