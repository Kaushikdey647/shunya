"""FinBTResults: metrics, tables and plots for one :meth:`FinBT.run`."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..enums import OrderSide

from .backtest_analytics import (
    build_turnover_pct_history,
    compute_ff_single_factor,
    compute_return_quantiles,
    compute_tearsheet_summary,
)
from .equity_metrics import (
    TRADING_DAYS_PER_YEAR,
    cagr_pct_from_equity_df,
    win_rate_pct_from_equity_returns,
)


@dataclass(frozen=True)
class TradeEvent:
    """One simulated fill (``size`` in shares, ``value`` = ``size * price`` in USD).

    ``delisted``: not a market fill; the name has no later bar, so the position closed at its last close.
    """

    ts: pd.Timestamp
    ticker: str
    side: OrderSide
    size: float
    price: float
    value: float
    delisted: bool = False


@dataclass(frozen=True)
class BacktestMetrics:
    """Headline metrics of one run; ``FinBTResults.to_dict()["metrics"]`` is its ``asdict``."""

    start_value: float
    end_value: float
    total_return_pct: float
    avg_daily_return_pct: float
    max_drawdown_pct: float
    max_drawdown_len: int
    sharpe_ratio: float | None
    cagr_pct: float | None
    win_rate_pct: float
    execution_start: str | None
    trimmed_pre_execution: bool
    avg_turnover_pct: float
    max_turnover_pct: float
    rebalance_count: int
    top_name_gross_share_pct: float
    max_group_gross_share_pct: float
    max_group_net_share_pct: float
    bar_unit: str = "DAYS"
    bar_step: int = 1


def _longest_run(mask: np.ndarray) -> int:
    """Length of the longest run of ``True`` in ``mask``."""
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def _sharpe(eq_ret: pd.Series) -> float | None:
    """Annualized Sharpe of per-bar returns, ``None`` when undefined."""
    if len(eq_ret) > 1 and float(eq_ret.std(ddof=1)) > 0:
        return float(np.sqrt(TRADING_DAYS_PER_YEAR) * (eq_ret.mean() / eq_ret.std(ddof=1)))
    return None


def _turnover_stats(turnover: pd.DataFrame, equity: pd.DataFrame) -> tuple[float, float, int]:
    """(avg %, max %, rebalance count) of turnover relative to equity."""
    if turnover.empty or equity.empty:
        return 0.0, 0.0, 0
    aligned = turnover.join(equity[["Equity"]], how="left").ffill()
    pct = aligned["TurnoverUSD"] / aligned["Equity"].replace(0, np.nan)
    return float(pct.mean(skipna=True) * 100.0), float(pct.max(skipna=True) * 100.0), int(len(turnover))


def _share_pct(part: float, whole: float) -> float:
    return float(part / whole * 100.0) if whole > 0 else 0.0


def _top_name_share_pct(targets: dict[str, float]) -> float:
    """Largest single-name share of gross in ``targets``."""
    return _share_pct(max(map(abs, targets.values()), default=0.0), sum(map(abs, targets.values())))


def _group_shares_pct(ge: dict[str, dict[str, float]]) -> tuple[float, float]:
    """(largest group gross share, largest group |net| share) of total gross."""
    gross = [float(v) for v in ge.get("gross_by_group", {}).values()]
    net = [abs(float(v)) for v in ge.get("net_by_group", {}).values()]
    total = sum(gross)
    return _share_pct(max(gross, default=0.0), total), _share_pct(max(net, default=0.0), total)


class FinBTResults:
    """
    Output of one :meth:`~shunya.algorithm.finbt.FinBT.run`.

    Holds the raw per-bar records of the simulation (equity, targets, turnover, exposures,
    fills) and derives metrics from them on demand.

    By default every view is trimmed to start at the first rebalance bar (bars before it
    only carry warm-up cash). Pass ``include_pre_execution=True`` to keep them.
    Sharpe annualizes daily bars with :data:`~.equity_metrics.TRADING_DAYS_PER_YEAR`.
    """

    def __init__(  # noqa: PLR0913 — history bags for FinBTResults
        self,
        *,
        equity_curve: list[tuple[pd.Timestamp, float]],
        target_history: list[tuple[pd.Timestamp, dict[str, float]]],
        turnover_history: list[tuple[pd.Timestamp, float]],
        group_exposure_history: list[tuple[pd.Timestamp, dict[str, dict[str, float]]]],
        exposure_history: list[tuple[pd.Timestamp, float, float, float]],
        trade_events: list[TradeEvent],
        cash: float,
    ) -> None:
        self.raw_equity_curve = list(equity_curve)
        self.raw_target_history = list(target_history)
        self.raw_turnover_history = list(turnover_history)
        self.raw_group_exposure_history = list(group_exposure_history)
        self.raw_exposure_history = list(exposure_history)
        self.raw_trade_events = list(trade_events)
        self.cash = float(cash)
        # FF factor fetch is not free; the views are immutable once built.
        self._cache: dict[bool, tuple[BacktestMetrics, dict[str, Any]]] = {}

    @property
    def execution_start(self) -> pd.Timestamp | None:
        """Timestamp of the first rebalance, or ``None`` if the strategy never traded."""
        return pd.Timestamp(self.raw_target_history[0][0]) if self.raw_target_history else None

    @property
    def metrics(self) -> BacktestMetrics:
        """Headline metrics, trimmed to :attr:`execution_start`."""
        return self._views(False)[0]

    @property
    def equity_curve(self) -> pd.DataFrame:
        """``Equity`` / ``Peak`` / ``DrawdownPct`` frame, trimmed to :attr:`execution_start`."""
        return self.to_dict()["equity_curve"]

    def to_dict(self, *, include_pre_execution: bool = False) -> dict[str, Any]:
        """
        All derived views as a dict: ``metrics``, ``equity_curve``, ``equity_curve_full``,
        ``turnover_history``, ``turnover_pct_history``, ``target_history``,
        ``group_exposure_history``, ``exposure_history``, ``trade_events``,
        ``return_quantiles``, ``tearsheet_summary`` and ``ff_single_factor``.

        ``metrics`` is ``asdict(BacktestMetrics)`` and ``trade_events`` a list of
        ``asdict(TradeEvent)``. Returns a shallow copy; the frames inside are shared with later calls.
        """
        metrics, views = self._views(bool(include_pre_execution))
        return {"metrics": asdict(metrics), **views}

    def _views(self, include_pre_execution: bool) -> tuple[BacktestMetrics, dict[str, Any]]:
        if include_pre_execution not in self._cache:
            self._cache[include_pre_execution] = self._build(include_pre_execution=include_pre_execution)
        return self._cache[include_pre_execution]

    def _build(self, *, include_pre_execution: bool) -> tuple[BacktestMetrics, dict[str, Any]]:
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

        eq_ret = equity["Equity"].pct_change().dropna()
        start_val = float(equity["Equity"].iloc[0]) if len(equity) else self.cash
        end_val = float(equity["Equity"].iloc[-1]) if len(equity) else self.cash

        turnover_df = pd.DataFrame(
            [row for row in self.raw_turnover_history if _kept(row[0])],
            columns=["Date", "TurnoverUSD"],
        ).set_index("Date")
        avg_to, max_to, n_reb = _turnover_stats(turnover_df, equity)
        group_gross, group_net = (
            _group_shares_pct(self.raw_group_exposure_history[-1][1])
            if self.raw_group_exposure_history
            else (0.0, 0.0)
        )
        max_dd_len = _longest_run((equity["DrawdownPct"] < 0).to_numpy())
        metrics = BacktestMetrics(
            start_value=start_val,
            end_value=end_val,
            total_return_pct=((end_val / start_val - 1.0) * 100.0) if start_val > 0 else 0.0,
            avg_daily_return_pct=float(eq_ret.mean() * 100.0) if len(eq_ret) else 0.0,
            max_drawdown_pct=float(abs(equity["DrawdownPct"].min())) if len(equity) else 0.0,
            max_drawdown_len=max_dd_len,
            sharpe_ratio=_sharpe(eq_ret),
            cagr_pct=cagr_pct_from_equity_df(equity),
            win_rate_pct=win_rate_pct_from_equity_returns(eq_ret),
            execution_start=str(execution_start) if execution_start is not None else None,
            trimmed_pre_execution=trim,
            avg_turnover_pct=avg_to,
            max_turnover_pct=max_to,
            rebalance_count=n_reb,
            top_name_gross_share_pct=(
                _top_name_share_pct(self.raw_target_history[-1][1]) if self.raw_target_history else 0.0
            ),
            max_group_gross_share_pct=group_gross,
            max_group_net_share_pct=group_net,
        )

        exposure_df = pd.DataFrame(
            [row for row in self.raw_exposure_history if _kept(row[0])],
            columns=["Date", "GrossLeverage", "LongExposure", "ShortExposure"],
        ).set_index("Date")
        return metrics, {
            "equity_curve": equity,
            "equity_curve_full": equity_full,
            "turnover_history": turnover_df,
            "turnover_pct_history": build_turnover_pct_history(turnover_df, equity),
            "target_history": [(dt, tg) for dt, tg in self.raw_target_history if _kept(dt)],
            "group_exposure_history": [(dt, ge) for dt, ge in self.raw_group_exposure_history if _kept(dt)],
            "exposure_history": exposure_df,
            "trade_events": [asdict(ev) for ev in self.raw_trade_events if _kept(ev.ts)],
            "return_quantiles": compute_return_quantiles(eq_ret),
            "tearsheet_summary": compute_tearsheet_summary(
                equity,
                periods_per_year=float(TRADING_DAYS_PER_YEAR),
                max_drawdown_len=max_dd_len,
            ),
            "ff_single_factor": compute_ff_single_factor(equity),
        }
