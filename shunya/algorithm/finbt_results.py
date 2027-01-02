"""FinBTResults: metrics, tables and plots for one :meth:`FinBT.run`."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..enums import OrderSide

from .backtest_analytics import (
    build_turnover_pct_history,
    compute_return_quantiles,
    compute_tearsheet_summary,
    compute_yearly_returns,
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
class CostScenario:
    """Headline numbers with the estimated costs scaled by ``multiplier``."""

    multiplier: float
    total_return_pct: float
    cagr_pct: float | None
    sharpe_ratio: float | None
    max_drawdown_pct: float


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
    trade_count: int
    top_name_gross_share_pct: float
    max_group_gross_share_pct: float
    max_group_net_share_pct: float
    bar_unit: str = "DAYS"
    bar_step: int = 1


@dataclass(frozen=True)
class _Reported:
    """The bars one report keeps, with their headline metrics."""

    metrics: BacktestMetrics
    equity: pd.DataFrame
    equity_full: pd.DataFrame
    returns: pd.Series
    turnover: pd.DataFrame
    targets: list[tuple[pd.Timestamp, dict[str, float]]]
    groups: list[tuple[pd.Timestamp, dict[str, dict[str, float]]]]
    exposures: list[tuple[pd.Timestamp, float, float, float]]
    trades: list[TradeEvent]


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

    By default every view is trimmed to start at the first rebalance bar with a non-zero target (bars
    before it only carry warm-up cash). Pass ``include_pre_execution=True`` to keep them, and ``end``
    (exclusive) to report only the bars before a date, e.g. to keep a test period out of the results.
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
        self._cache: dict[tuple[bool, pd.Timestamp | None], _Reported] = {}
        self._view_cache: dict[tuple[bool, pd.Timestamp | None], dict[str, Any]] = {}

    @property
    def execution_start(self) -> pd.Timestamp | None:
        """First rebalance with a non-zero target, or ``None`` if the strategy never traded.

        Rebalances while the alpha is still warming up target nothing; counting them would add flat days
        to every metric.
        """
        return next((pd.Timestamp(dt) for dt, tg in self.raw_target_history if any(tg.values())), None)

    @property
    def metrics(self) -> BacktestMetrics:
        """Headline metrics, trimmed to :attr:`execution_start`."""
        return self.metrics_until(None)

    def metrics_until(self, end: Any) -> BacktestMetrics:
        """Headline metrics of the bars before ``end`` (all bars when ``None``)."""
        return self._reported(False, None if end is None else pd.Timestamp(end)).metrics

    @property
    def equity_curve(self) -> pd.DataFrame:
        """``Equity`` / ``Peak`` / ``DrawdownPct`` frame, trimmed to :attr:`execution_start`."""
        return self.to_dict()["equity_curve"]

    def to_dict(self, *, include_pre_execution: bool = False, end: Any = None) -> dict[str, Any]:
        """
        All derived views as a dict: ``metrics``, ``equity_curve``, ``equity_curve_full``,
        ``turnover_history``, ``turnover_pct_history``, ``target_history``,
        ``group_exposure_history``, ``exposure_history``, ``trade_events``,
        ``return_quantiles``, ``tearsheet_summary`` and ``yearly_returns``.

        ``metrics`` is ``asdict(BacktestMetrics)`` and ``trade_events`` a list of
        ``asdict(TradeEvent)``. Returns a shallow copy; the frames inside are shared with later calls.
        """
        metrics, views = self._views(bool(include_pre_execution), None if end is None else pd.Timestamp(end))
        return {"metrics": asdict(metrics), **views}

    def _views(
        self, include_pre_execution: bool, end: pd.Timestamp | None
    ) -> tuple[BacktestMetrics, dict[str, Any]]:
        key = (include_pre_execution, end)
        if key not in self._view_cache:
            self._view_cache[key] = self._build_views(self._reported(include_pre_execution, end))
        return self._reported(include_pre_execution, end).metrics, self._view_cache[key]

    def _reported(self, include_pre_execution: bool, end: pd.Timestamp | None) -> _Reported:
        key = (include_pre_execution, end)
        if key not in self._cache:
            self._cache[key] = self._report(include_pre_execution=include_pre_execution, end=end)
        return self._cache[key]

    def _report(self, *, include_pre_execution: bool, end: pd.Timestamp | None) -> _Reported:
        """The kept bars and their metrics, without the tables that only :meth:`to_dict` needs."""
        equity_full = pd.DataFrame(self.raw_equity_curve, columns=["Date", "Equity"]).set_index("Date")
        if end is not None:
            equity_full = equity_full.loc[equity_full.index < end]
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

        def _kept(ts: pd.Timestamp) -> bool:
            return (not trim or ts >= execution_start) and (end is None or ts < end)

        targets = [row for row in self.raw_target_history if _kept(row[0])]
        groups = [row for row in self.raw_group_exposure_history if _kept(row[0])]
        trades = [ev for ev in self.raw_trade_events if _kept(ev.ts)]

        eq_ret = equity["Equity"].pct_change().dropna()
        start_val = float(equity["Equity"].iloc[0]) if len(equity) else self.cash
        end_val = float(equity["Equity"].iloc[-1]) if len(equity) else self.cash

        turnover_df = pd.DataFrame(
            [row for row in self.raw_turnover_history if _kept(row[0])],
            columns=["Date", "TurnoverUSD"],
        ).set_index("Date")
        avg_to, max_to, n_reb = _turnover_stats(turnover_df, equity)
        group_gross, group_net = (
            _group_shares_pct(groups[-1][1])
            if groups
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
            trade_count=len(trades),
            top_name_gross_share_pct=_top_name_share_pct(targets[-1][1]) if targets else 0.0,
            max_group_gross_share_pct=group_gross,
            max_group_net_share_pct=group_net,
        )

        exposures = [row for row in self.raw_exposure_history if _kept(row[0])]
        return _Reported(metrics, equity, equity_full, eq_ret, turnover_df, targets, groups, exposures, trades)

    @staticmethod
    def _build_views(r: _Reported) -> dict[str, Any]:
        exposure_df = pd.DataFrame(
            r.exposures, columns=["Date", "GrossLeverage", "LongExposure", "ShortExposure"]
        ).set_index("Date")
        return {
            "equity_curve": r.equity,
            "equity_curve_full": r.equity_full,
            "turnover_history": r.turnover,
            "turnover_pct_history": build_turnover_pct_history(r.turnover, r.equity),
            "target_history": r.targets,
            "group_exposure_history": r.groups,
            "exposure_history": exposure_df,
            # Flat fields only: ``asdict`` would deep-copy every value of every fill.
            "trade_events": [dict(vars(ev)) for ev in r.trades],
            "return_quantiles": compute_return_quantiles(r.returns),
            "tearsheet_summary": compute_tearsheet_summary(
                r.equity,
                periods_per_year=float(TRADING_DAYS_PER_YEAR),
                max_drawdown_len=r.metrics.max_drawdown_len,
            ),
            "yearly_returns": compute_yearly_returns(r.equity),
        }
