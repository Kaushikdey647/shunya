"""Default :class:`~shunya.ports.backtest_engine.BacktestEngine`: the in-house JAX :class:`FinBT`."""

from __future__ import annotations

from typing import Any

from shunya.algorithm.finbt import FinBT
from shunya.algorithm.finstrat import FinStrat
from shunya.data.fints import finTs
from shunya.schemas.fints_models import FinBtConfig


class FinBTBacktestEngine:
    """Adapter running :class:`FinBT` (current production path)."""

    def run_backtest(
        self,
        fin_strat: FinStrat,
        fin_ts: finTs,
        *,
        config: FinBtConfig,
    ) -> dict[str, Any]:
        """Run :class:`FinBT` and return :meth:`FinBTResults.to_dict`."""
        if fin_strat.fin_ts is not fin_ts:
            raise ValueError("fin_strat must be built on the same fin_ts instance")
        return FinBT(
            fin_strat,
            cash=config.cash,
            costs=config.costs(),
            constraints=config.constraints(),
            group_column=config.group_column,
            validate_finite_targets=config.validate_finite_targets,
        ).run().to_dict()
