"""Backtest execution port — swap the simulator behind this API."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from shunya.algorithm.finstrat import FinStrat
from shunya.data.fints import FinTs
from shunya.schemas.fints_models import FinBtConfig


@runtime_checkable
class BacktestEngine(Protocol):
    """Runs a :class:`FinStrat` on a panel and returns :meth:`FinBTResults.to_dict` output."""

    def run_backtest(
        self,
        fin_strat: FinStrat,
        fin_ts: FinTs,
        *,
        config: FinBtConfig,
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Any]:
        """Execute one backtest; keys include ``metrics``, ``equity_curve``, ``turnover_history``, etc.

        No orders are placed before ``start``. ``end`` (exclusive) limits what is reported, not what is simulated.
        """
        ...
