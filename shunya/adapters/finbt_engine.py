"""Default :class:`~shunya.ports.backtest_engine.BacktestEngine`: the in-house JAX :class:`FinBT`."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from shunya.algorithm.finbt import FinBT
from shunya.algorithm.finstrat import FinStrat
from shunya.data.fints import FinTs
from shunya.schemas.fints_models import FinBtConfig


class FinBTBacktestEngine:
    """Adapter running :class:`FinBT` (current production path)."""

    def run_backtest(
        self,
        fin_strat: FinStrat,
        fin_ts: FinTs,
        *,
        config: FinBtConfig,
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Any]:
        """Run :class:`FinBT`; :meth:`FinBTResults.to_dict` plus ``cost_sensitivity``."""
        if fin_strat.fin_ts is not fin_ts:
            raise ValueError("fin_strat must be built on the same fin_ts instance")
        bt = FinBT(
            fin_strat,
            cash=config.cash,
            costs=config.costs,
            constraints=config.constraints,
            group_column=config.group_column,
            validate_finite_targets=config.validate_finite_targets,
            start=start,
            whole_shares=config.whole_shares,
        )
        out = bt.run().to_dict(end=end)
        out["cost_sensitivity"] = [asdict(r) for r in bt.cost_sensitivity(end=end)]
        return out
