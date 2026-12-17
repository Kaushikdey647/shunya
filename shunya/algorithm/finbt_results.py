"""FinBTResults: metrics, tables and plots for one :meth:`FinBT.run`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..data.timeframes import BarSpec
from .backtest_analytics import (
    build_turnover_pct_history,
    compute_ff_single_factor,
    compute_return_quantiles,
    compute_tearsheet_summary,
)
from .equity_metrics import cagr_pct_from_equity_df, win_rate_pct_from_equity_returns

if TYPE_CHECKING:
    from .finbt import _FinBTStrategy


class FinBTResults:
    """
    Output of one :meth:`~shunya.algorithm.finbt.FinBT.run`.

    Holds the raw per-bar records captured by the backtrader strategy (equity, targets,
    turnover, exposures, fills, analyzer dicts) and derives metrics from them on demand.
    Pass this object around instead of the backtrader run; it does not reference cerebro.

    By default every view is trimmed to start at the first rebalance bar (bars before it
    only carry warm-up cash). Pass ``include_pre_execution=True`` to keep them.
    Sharpe and per-bar return labels assume ``bar_spec`` (daily bars ≈ trading-day figures).
    """

    def __init__(
        self,
        *,
        equity_curve: List[Tuple[pd.Timestamp, float]],
        target_history: List[Tuple[pd.Timestamp, Dict[str, float]]],
        turnover_history: List[Tuple[pd.Timestamp, float]],
        group_exposure_history: List[Tuple[pd.Timestamp, Dict[str, Dict[str, float]]]],
        exposure_history: List[Tuple[pd.Timestamp, float, float, float]],
        trade_events: List[Dict[str, Any]],
        returns_analysis: Dict[str, Any],
        drawdown_analysis: Dict[str, Any],
        sharpe_analysis: Dict[str, Any],
        bar_spec: BarSpec,
        cash: float,
    ) -> None:
        self.raw_equity_curve = list(equity_curve)
        self.raw_target_history = list(target_history)
        self.raw_turnover_history = list(turnover_history)
        self.raw_group_exposure_history = list(group_exposure_history)
        self.raw_exposure_history = list(exposure_history)
        self.raw_trade_events = list(trade_events)
        self.returns_analysis = returns_analysis
        self.drawdown_analysis = drawdown_analysis
        self.sharpe_analysis = sharpe_analysis
        self.bar_spec = bar_spec
        self.cash = float(cash)
        # FF factor fetch is not free; the views are immutable once built.
        self._cache: Dict[bool, Dict[str, Any]] = {}

    @classmethod
    def from_strategy(cls, strat: _FinBTStrategy, *, bar_spec: BarSpec, cash: float) -> FinBTResults:
        """Snapshot a finished :class:`_FinBTStrategy` and its analyzers."""
        return cls(
            equity_curve=strat.equity_curve,
            target_history=strat.target_history,
            turnover_history=strat.turnover_history,
            group_exposure_history=strat.group_exposure_history,
            exposure_history=strat.exposure_history,
            trade_events=strat.trade_events,
            returns_analysis=dict(strat.analyzers.returns.get_analysis()),
            drawdown_analysis=dict(strat.analyzers.drawdown.get_analysis()),
            sharpe_analysis=dict(strat.analyzers.sharpe.get_analysis()),
            bar_spec=bar_spec,
            cash=cash,
        )

    @property
    def execution_start(self) -> Optional[pd.Timestamp]:
        """Timestamp of the first rebalance, or ``None`` if the strategy never traded."""
        return pd.Timestamp(self.raw_target_history[0][0]) if self.raw_target_history else None

    @property
    def metrics(self) -> Dict[str, Any]:
        """Headline metrics, trimmed to :attr:`execution_start`."""
        return self.to_dict()["metrics"]

    @property
    def equity_curve(self) -> pd.DataFrame:
        """``Equity`` / ``Peak`` / ``DrawdownPct`` frame, trimmed to :attr:`execution_start`."""
        return self.to_dict()["equity_curve"]

    def to_dict(self, *, include_pre_execution: bool = False) -> Dict[str, Any]:
        """
        All derived views as a dict: ``metrics``, ``equity_curve``, ``equity_curve_full``,
        analyzer dicts, ``turnover_history``, ``turnover_pct_history``, ``target_history``,
        ``group_exposure_history``, ``exposure_history``, ``trade_events``,
        ``return_quantiles``, ``tearsheet_summary`` and ``ff_single_factor``.

        Returns a shallow copy; the frames inside are shared with later calls.
        """
        key = bool(include_pre_execution)
        if key not in self._cache:
            self._cache[key] = self._build(include_pre_execution=key)
        return dict(self._cache[key])

    def plot(self, *, include_pre_execution: bool = False, show: bool = True) -> Any:
        """Equity, drawdown and a metrics panel as one matplotlib figure (returned)."""
        import matplotlib.pyplot as plt

        out = self.to_dict(include_pre_execution=include_pre_execution)
        equity = out["equity_curve"]
        metrics = out["metrics"]

        fig, axes = plt.subplots(3, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [2, 1, 1]})
        ax_eq, ax_dd, ax_tbl = axes

        equity["Equity"].plot(ax=ax_eq, color="C0", linewidth=1.2)
        ax_eq.set_title("Portfolio equity")
        ax_eq.set_ylabel("Value")
        ax_eq.grid(True, alpha=0.3)

        equity["DrawdownPct"].plot(ax=ax_dd, color="C3", linewidth=1.0)
        ax_dd.set_title("Drawdown (%)")
        ax_dd.set_ylabel("%")
        ax_dd.grid(True, alpha=0.3)

        ax_tbl.axis("off")
        lines = [
            f"End equity: {metrics['end_value']:,.2f}",
            f"Total return: {metrics['total_return_pct']:.2f}%",
            f"Avg return per bar: {metrics['avg_daily_return_pct']:.4f}%",
            f"Max drawdown: {metrics['max_drawdown_pct']:.2f}%",
            f"Sharpe (annualized): {metrics['sharpe_ratio']}",
            f"Bar spec: {metrics['bar_unit']} x{metrics['bar_step']}",
            f"Avg turnover: {metrics['avg_turnover_pct']:.2f}%",
            f"Top-name gross share: {metrics['top_name_gross_share_pct']:.2f}%",
        ]
        if metrics["execution_start"] is not None:
            lines.append(f"Execution start: {metrics['execution_start']}")
        ax_tbl.text(0.02, 0.95, "\n".join(lines), transform=ax_tbl.transAxes, va="top", family="monospace")

        plt.tight_layout()
        if show:
            plt.show()
        return fig

    def _periods_per_year(self) -> float:
        bar = self.bar_spec
        if bar.unit.name == "SECONDS":
            return (252.0 * 6.5 * 60.0 * 60.0) / max(1.0, float(bar.step))
        if bar.unit.name == "MINUTES":
            return (252.0 * 6.5 * 60.0) / max(1.0, float(bar.step))
        if bar.unit.name == "HOURS":
            return (252.0 * 6.5) / max(1.0, float(bar.step))
        if bar.unit.name == "DAYS":
            return 252.0 / max(1.0, float(bar.step))
        if bar.unit.name == "WEEKS":
            return 52.0 / max(1.0, float(bar.step))
        if bar.unit.name == "MONTHS":
            return 12.0 / max(1.0, float(bar.step))
        return 1.0 / max(1.0, float(bar.step))

    def _build(self, *, include_pre_execution: bool) -> Dict[str, Any]:
        equity_full = pd.DataFrame(self.raw_equity_curve, columns=["Date", "Equity"]).set_index("Date")
        execution_start = self.execution_start
        if not include_pre_execution and execution_start is not None:
            equity = equity_full.loc[equity_full.index >= execution_start].copy()
            if equity.empty:
                equity = equity_full.copy()
                execution_start = None
        else:
            equity = equity_full.copy()
        equity["Peak"] = equity["Equity"].cummax()
        equity["DrawdownPct"] = (equity["Equity"] / equity["Peak"] - 1.0) * 100.0
        trim = not include_pre_execution and execution_start is not None

        def _kept(dt: Any) -> bool:
            return not trim or pd.Timestamp(dt) >= execution_start

        ret_a = self.returns_analysis
        dd_a = self.drawdown_analysis
        sh_a = self.sharpe_analysis

        bar = self.bar_spec
        eq_ret = equity["Equity"].pct_change().dropna()
        start_val = float(equity["Equity"].iloc[0]) if len(equity) else self.cash
        end_val = float(equity["Equity"].iloc[-1]) if len(equity) else self.cash
        total_return_pct = ((end_val / start_val - 1.0) * 100.0) if start_val > 0 else 0.0
        avg_bar_return_pct = float(eq_ret.mean() * 100.0) if len(eq_ret) else 0.0
        max_drawdown_pct = float(abs(equity["DrawdownPct"].min())) if len(equity) else 0.0
        in_dd = (equity["DrawdownPct"] < 0).astype(int) if len(equity) else pd.Series(dtype=int)
        max_dd_len = 0
        run = 0
        for v in in_dd.to_numpy(dtype=int):
            if v:
                run += 1
                if run > max_dd_len:
                    max_dd_len = run
            else:
                run = 0
        periods_per_year = self._periods_per_year()
        if len(eq_ret) > 1 and float(eq_ret.std(ddof=1)) > 0:
            sharpe_trimmed = float(
                np.sqrt(periods_per_year) * (eq_ret.mean() / eq_ret.std(ddof=1))
            )
        else:
            sharpe_trimmed = None
        metrics: Dict[str, Any] = {
            "start_value": start_val,
            "end_value": end_val,
            "total_return_pct": total_return_pct,
            "avg_daily_return_pct": avg_bar_return_pct,
            "max_drawdown_pct": max_drawdown_pct,
            "max_drawdown_len": int(max_dd_len),
            "sharpe_ratio": sharpe_trimmed,
            "cagr_pct": cagr_pct_from_equity_df(equity),
            "win_rate_pct": win_rate_pct_from_equity_returns(eq_ret),
            "execution_start": str(execution_start) if execution_start is not None else None,
            "trimmed_pre_execution": trim,
            "bar_unit": str(bar.unit),
            "bar_step": int(bar.step),
            "analyzer_total_return_pct": (ret_a.get("rtot", 0.0) or 0.0) * 100.0,
            "analyzer_avg_return_pct": (ret_a.get("ravg", 0.0) or 0.0) * 100.0,
            "analyzer_max_drawdown_pct": (dd_a.get("max", {}).get("drawdown", None) or 0.0),
            "analyzer_sharpe_ratio": sh_a.get("sharperatio", None),
        }

        turnover_df = pd.DataFrame(
            self.raw_turnover_history,
            columns=["Date", "TurnoverUSD"],
        ).set_index("Date") if self.raw_turnover_history else pd.DataFrame(columns=["TurnoverUSD"])
        if trim and not turnover_df.empty:
            turnover_df = turnover_df.loc[turnover_df.index >= execution_start].copy()
        if not turnover_df.empty and not equity.empty:
            aligned = turnover_df.join(equity[["Equity"]], how="left").ffill()
            turnover_pct = aligned["TurnoverUSD"] / aligned["Equity"].replace(0, np.nan)
            metrics["avg_turnover_pct"] = float(turnover_pct.mean(skipna=True) * 100.0)
            metrics["max_turnover_pct"] = float(turnover_pct.max(skipna=True) * 100.0)
            metrics["rebalance_count"] = int(len(turnover_df))
        else:
            metrics["avg_turnover_pct"] = 0.0
            metrics["max_turnover_pct"] = 0.0
            metrics["rebalance_count"] = 0

        if self.raw_target_history:
            latest_targets = self.raw_target_history[-1][1]
            gross = sum(abs(v) for v in latest_targets.values())
            top = max((abs(v) for v in latest_targets.values()), default=0.0)
            metrics["top_name_gross_share_pct"] = float((top / gross) * 100.0) if gross > 0 else 0.0
        else:
            metrics["top_name_gross_share_pct"] = 0.0

        if self.raw_group_exposure_history:
            _, ge = self.raw_group_exposure_history[-1]
            gross_map = ge.get("gross_by_group", {})
            net_map = ge.get("net_by_group", {})
            total_g = sum(float(v) for v in gross_map.values())
            max_group_gross = max((float(v) for v in gross_map.values()), default=0.0)
            max_group_net_abs = max((abs(float(v)) for v in net_map.values()), default=0.0)
            metrics["max_group_gross_share_pct"] = (
                float((max_group_gross / total_g) * 100.0) if total_g > 0 else 0.0
            )
            metrics["max_group_net_share_pct"] = (
                float((max_group_net_abs / total_g) * 100.0) if total_g > 0 else 0.0
            )
        else:
            metrics["max_group_gross_share_pct"] = 0.0
            metrics["max_group_net_share_pct"] = 0.0

        target_history = [(dt, tg) for dt, tg in self.raw_target_history if _kept(dt)]
        group_history = [(dt, ge) for dt, ge in self.raw_group_exposure_history if _kept(dt)]
        exposure_rows = [row for row in self.raw_exposure_history if _kept(row[0])]
        exposure_df = (
            pd.DataFrame(
                exposure_rows,
                columns=["Date", "GrossLeverage", "LongExposure", "ShortExposure"],
            ).set_index("Date")
            if exposure_rows
            else pd.DataFrame(columns=["GrossLeverage", "LongExposure", "ShortExposure"])
        )

        trade_out: List[Dict[str, Any]] = [
            {
                "ts": pd.Timestamp(ev["ts"]),
                "ticker": ev.get("ticker", ""),
                "side": ev.get("side", ""),
                "size": ev.get("size"),
                "price": ev.get("price"),
                "value": ev.get("value"),
            }
            for ev in self.raw_trade_events
            if _kept(ev["ts"])
        ]

        return {
            "metrics": metrics,
            "equity_curve": equity,
            "equity_curve_full": equity_full,
            "returns_analysis": ret_a,
            "drawdown_analysis": dd_a,
            "sharpe_analysis": sh_a,
            "turnover_history": turnover_df,
            "turnover_pct_history": build_turnover_pct_history(turnover_df, equity),
            "target_history": target_history,
            "group_exposure_history": group_history,
            "exposure_history": exposure_df,
            "trade_events": trade_out,
            "return_quantiles": compute_return_quantiles(eq_ret),
            "tearsheet_summary": compute_tearsheet_summary(
                equity,
                periods_per_year=float(periods_per_year),
                max_drawdown_len=int(metrics["max_drawdown_len"]),
            ),
            "ff_single_factor": compute_ff_single_factor(equity),
        }
