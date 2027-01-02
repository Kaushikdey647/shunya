"""FinBT: daily backtests of a :class:`~shunya.algorithm.finstrat.FinStrat` on its own panel."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..data.panel_tensors import FILL_COLUMNS, require_group_labels
from ..enums import BreachMode, ExecutionMode, Neutralization, OrderSide
from .backtest_config import (
    DEFAULT_CONSTRAINTS,
    DEFAULT_COST_MODEL,
    ConstraintsConfig,
    CostModel,
)
from .finbt_results import CostScenario, FinBTResults, TradeEvent
from .finstrat import FinStrat, SignalPanel
from .lot_sizing import WholeShareSizer
from .regulatory_fees import fee_schedule
from .simulator import CloseFills, SimOutput, simulate

_BREACH_NAMES = ("Group gross cap", "Group net cap", "Turnover budget", "ADV cap")


def _resolve_group_column(
    neutralization: Neutralization,
    df: pd.DataFrame,
    group_column: str | None,
    constraints: ConstraintsConfig,
) -> str | None:
    """Validate neutralization / constraint group columns; return the resolved group column."""
    resolved = group_column
    if neutralization is Neutralization.GROUP:
        resolved = resolved or "Sector"
        if resolved not in df.columns:
            raise KeyError(
                f"group_column {resolved!r} not found in fin_ts.df. "
                "Expected one of {'Sector', 'Industry'} "
                "or a custom column added per (Ticker, Date)."
            )
    elif neutralization is Neutralization.SECTOR and "Sector" not in df.columns:
        raise KeyError(
            "neutralization='sector' requires a 'Sector' column on fin_ts.df "
            "(e.g. attach classifications or equivalent)."
        )
    elif neutralization is Neutralization.INDUSTRY and "Industry" not in df.columns:
        raise KeyError(
            "neutralization='industry' requires an 'Industry' column on fin_ts.df "
            "(e.g. attach classifications or equivalent)."
        )
    if constraints.group_gross_cap_fraction is not None and constraints.group_column not in df.columns:
        raise KeyError(f"group_column {constraints.group_column!r} not found in fin_ts.df")
    return resolved


class FinBT:
    """
    Backtests a :class:`FinStrat` on its ``fin_ts`` panel with the jitted simulator in
    :mod:`shunya.algorithm.simulator`.

    Requires multi-ticker ``fin_ts.df`` with ``(Ticker, Date)`` MultiIndex. Names may list late,
    miss sessions or delist (see :mod:`~shunya.algorithm.simulator` for the rules). :meth:`run` computes the strategy's whole-panel
    :meth:`FinStrat.weights`, then simulates. In ``open`` mode dollar targets are sized on bar ``t``'s
    close equity and fill as fractional shares at bar ``t + 1``'s open; in ``close`` mode they are sized
    on the pre-close bar and fill at the same session's official close. It returns a
    :class:`~shunya.algorithm.finbt_results.FinBTResults`; the last one is also kept on
    :attr:`results`.

    If ``fin_strat.params.neutralization == 'group'``, pass ``group_column`` naming a column present
    on ``fin_ts.df`` for each ``(Ticker, Date)`` row (default ``Sector``). For ``'sector'`` /
    ``'industry'``, the panel must include ``Sector`` / ``Industry`` respectively.

    ``costs`` (:class:`CostModel`) sets commission, slippage, impact and regulatory fees. A common
    conservative slippage for liquid, active strategies is ``0.0002`` (2 bps per trade);
    fast markets or larger notionals may warrant ``0.0005`` (5 bps) or higher.
    ``constraints`` (:class:`ConstraintsConfig`) sets the post-signal portfolio caps.
    ``whole_shares`` holds whole shares chosen like the live runner does, so a small ``cash`` shows what a book of
    that size can really hold.
    ``start`` keeps the book in cash until that session; earlier bars only feed look-backs.
    """

    def __init__(  # noqa: PLR0913 — cash + two configs + optional group/validate knobs
        self,
        fin_strat: FinStrat,
        *,
        cash: float = 100_000.0,
        costs: CostModel = DEFAULT_COST_MODEL,
        constraints: ConstraintsConfig = DEFAULT_CONSTRAINTS,
        group_column: str | None = None,
        validate_finite_targets: bool = True,
        start: Any = None,
        whole_shares: bool = False,
    ) -> None:
        fin_ts = fin_strat.fin_ts
        df = fin_ts.df
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("fin_ts.df is empty")
        if not isinstance(df.index, pd.MultiIndex):
            raise ValueError("FinBT requires multi-ticker FinTs with MultiIndex (Ticker, Date).")
        if tuple(df.index.names) != ("Ticker", "Date"):
            raise ValueError(f"Expected index names ('Ticker', 'Date'), got {tuple(df.index.names)!r}")

        self._strat = fin_strat
        self._ts = fin_ts
        self._cash = float(cash)
        self._costs = costs
        self._constraints = constraints
        self._group_column = _resolve_group_column(
            fin_strat.params.neutralization, df, group_column, constraints
        )
        self._validate_finite_targets = bool(validate_finite_targets)
        self._start = None if start is None else pd.Timestamp(start)
        self._whole_shares = bool(whole_shares)
        self._sizer: WholeShareSizer | None = None
        self._results: FinBTResults | None = None
        self._groups: tuple[np.ndarray, np.ndarray, tuple[str, ...]] | None = None
        self._inputs: tuple[tuple[pd.DatetimeIndex, np.ndarray, list[int], list[str]], SignalPanel] | None = None

    _OHLCV = ("Open", "High", "Low", "Close", "Volume")

    def _sim_grid(self) -> tuple[pd.DatetimeIndex, np.ndarray, list[int], list[str]]:
        """
        Simulation calendar and tickers as rows / columns of the panel tensor bundle.

        The calendar is every panel date on which at least one ticker has a finite bar. A ticker
        with no bar at all raises.
        """
        ts = self._ts
        df = ts.df
        miss = [c for c in self._OHLCV if c not in df.columns]
        if miss:
            raise KeyError(f"fin_ts.df missing columns {miss}")
        bundle = ts.get_or_build_context_ohlcv_tensor_bundle()
        if bundle is None:
            raise ValueError("FinBT requires multi-ticker FinTs with MultiIndex (Ticker, Date).")
        present = set(df.index.get_level_values("Ticker").unique())
        tickers = [t for t in ts.ticker_list if t in present]
        if len(tickers) < 2:
            raise ValueError("Need at least two tickers with OHLCV rows for FinBT.")
        cols = [bundle.ticker_order.index(t) for t in tickers]

        has_bar = np.logical_and.reduce(
            [np.isfinite(a[:, cols]) for a in (bundle.open, bundle.high, bundle.low, bundle.close, bundle.volume)]
        )
        empty = [t for t, ok in zip(tickers, has_bar.any(axis=0), strict=True) if not ok]
        if empty:
            raise ValueError(f"FinBT: no OHLCV bars for {empty[:10]}; drop them from the universe.")
        rows = np.flatnonzero(has_bar.any(axis=1))
        return bundle.calendar[rows], rows, cols, tickers

    @property
    def results(self) -> FinBTResults:
        """Results of the last :meth:`run`."""
        if self._results is None:
            raise RuntimeError("Call run() before reading results.")
        return self._results

    def run(self) -> FinBTResults:
        """Compute the strategy's weights, simulate the book, and return :class:`FinBTResults`."""
        self._results = self._simulate(self._costs)
        return self._results

    def cost_sensitivity(
        self, multipliers: tuple[float, ...] = (0.0, 1.0, 1.5, 2.0, 5.0), *, end: Any = None
    ) -> list[CostScenario]:
        """Rerun the same signals with the estimated costs scaled by each multiplier (bars before ``end``).

        With ``whole_shares`` every row makes the trades of the last :meth:`run`.
        An edge that disappears at 1.5-2x the assumed costs is unlikely to survive live trading.
        """
        rows = []
        for m in multipliers:
            base = self._results if m == 1.0 else None
            r = (base or self._simulate(self._costs.scaled(m))).metrics_until(end)
            rows.append(CostScenario(m, r.total_return_pct, r.cagr_pct, r.sharpe_ratio, r.max_drawdown_pct))
        return rows

    def _simulate(self, costs: CostModel) -> FinBTResults:
        """One simulation; the grid and weights are computed once and shared by :meth:`cost_sensitivity`."""
        if self._inputs is None:
            self._inputs = (self._sim_grid(), self._strat.weights(group_column=self._group_column))
        (sim_dates, rows, cols, tickers), sig = self._inputs
        pick = np.ix_(rows, cols)
        bundle = self._ts.get_or_build_context_ohlcv_tensor_bundle()
        assert bundle is not None
        ohlcv = {
            "Open": bundle.open[pick],
            "High": bundle.high[pick],
            "Low": bundle.low[pick],
            "Close": bundle.close[pick],
            "Volume": bundle.volume[pick],
        }
        active = sig.tradable[pick]
        fills = None
        if self._strat.params.execution_mode is ExecutionMode.CLOSE:
            fills = CloseFills(*(bundle.fills[c][pick] for c in FILL_COLUMNS))

        group_col = self._constraints.group_column
        codes, known, labels = self._labels(group_col, rows, cols)
        if self._constraints.group_caps_on:
            if codes is None:
                raise KeyError(f"group_column {group_col!r} not found in fin_ts.df")
            require_group_labels(active & ~known, tickers, sim_dates)

        raw_ratio = bundle.raw_close[pick] / ohlcv["Close"]
        sizer = None
        if self._whole_shares:
            replay = self._sizer is not None and costs is not self._costs
            if not replay:
                self._sizer = WholeShareSizer(ohlcv["Close"], raw_ratio)
            assert self._sizer is not None
            sizer = self._sizer.replay if replay else self._sizer.fit
        out = simulate(
            open_=ohlcv["Open"],
            high=ohlcv["High"],
            low=ohlcv["Low"],
            close=ohlcv["Close"],
            volume=ohlcv["Volume"],
            weights=sig.weights[pick],
            active=active,
            rebalance=sig.rebalance[rows] if self._start is None else sig.rebalance[rows] & (sim_dates >= self._start),
            codes=codes if codes is not None else np.zeros(active.shape, dtype=np.int32),
            num_groups=len(labels),
            cash=self._cash,
            costs=costs,
            constraints=self._constraints,
            close_fills=fills,
            fees=fee_schedule(sim_dates) if costs.regulatory_fees else None,
            raw_ratio=raw_ratio,
            nights=np.diff(sim_dates, prepend=sim_dates[:1]) / np.timedelta64(1, "D"),
            sizer=sizer,
        )
        self._raise_on_breach(out.breaches, sim_dates)
        reb = out.rebalance.astype(bool)
        targets = out.targets.astype(float)
        if self._validate_finite_targets:
            bad = reb[:, None] & ~np.isfinite(targets)
            if bad.any():
                t, j = map(int, np.argwhere(bad)[0])
                raise ValueError(f"non-finite portfolio target for {tickers[j]!r}: {targets[t, j]!r}")

        return self._build_results(sim_dates, tickers, out, reb, targets, active, codes, known, labels)

    def _labels(
        self, column: str, rows: np.ndarray, cols: list[int]
    ) -> tuple[np.ndarray | None, np.ndarray | None, tuple[str, ...]]:
        if not column or column not in self._ts.df.columns:
            return None, None, ("",)
        if self._groups is None:
            codes, known, labels = self._strat.group_codes(column)
            pick = np.ix_(rows, cols)
            self._groups = codes[pick], known[pick], labels
        return self._groups

    def _raise_on_breach(self, breaches: np.ndarray, dates: pd.DatetimeIndex) -> None:
        for k, mode in enumerate(self._constraints.breach_modes):
            hit = np.flatnonzero(breaches[:, k])
            if mode is BreachMode.RAISE and len(hit):
                raise ValueError(f"{_BREACH_NAMES[k]} breached at {dates[hit[0]]}")

    def _build_results(  # noqa: PLR0913 — simulator outputs unpacked into result histories
        self,
        dates: pd.DatetimeIndex,
        tickers: list[str],
        out: SimOutput,
        reb: np.ndarray,
        targets: np.ndarray,
        active: np.ndarray,
        codes: np.ndarray | None,
        known: np.ndarray | None,
        labels: tuple[str, ...],
    ) -> FinBTResults:
        equity = out.equity.astype(float)
        stamps = [pd.Timestamp(d) for d in dates]
        target_history: list[tuple[pd.Timestamp, dict[str, float]]] = []
        turnover_history: list[tuple[pd.Timestamp, float]] = []
        exposure_history: list[tuple[pd.Timestamp, float, float, float]] = []
        group_history: list[tuple[pd.Timestamp, dict[str, dict[str, float]]]] = []
        prev: np.ndarray | None = None
        for t in np.flatnonzero(reb):
            row = targets[t]
            cap = equity[t]
            target_history.append((stamps[t], dict(zip(tickers, row.tolist(), strict=True))))
            exposure_history.append(
                (
                    stamps[t],
                    float(np.abs(row).sum() / cap),
                    float(np.clip(row, 0, None).sum() / cap),
                    float(np.clip(-row, 0, None).sum() / cap),
                )
            )
            if prev is not None:
                turnover_history.append((stamps[t], float(np.abs(row - prev).sum())))
            prev = row
            if codes is not None and known is not None:
                act = active[t]
                if act.any() and known[t][act].all():
                    held = codes[t][act]
                    gross = np.bincount(held, np.abs(row[act]), len(labels)).tolist()
                    net = np.bincount(held, row[act], len(labels)).tolist()
                    used = list(dict.fromkeys(held.tolist()))
                    group_history.append(
                        (
                            stamps[t],
                            {
                                "gross_by_group": {labels[g]: gross[g] for g in used},
                                "net_by_group": {labels[g]: net[g] for g in used},
                            },
                        )
                    )

        at = np.nonzero(out.fill_size)
        fills = zip(
            *(a.tolist() for a in at),
            *(a[at].astype(float).tolist() for a in (out.fill_size, out.fill_price)),
            out.delisted[at].astype(bool).tolist(),
            strict=True,
        )
        trade_events = [
            TradeEvent(
                ts=stamps[t],
                ticker=tickers[j],
                side=OrderSide.BUY if size > 0 else OrderSide.SELL,
                size=abs(size),
                price=price,
                value=abs(size) * price,
                delisted=delisted,
            )
            for t, j, size, price, delisted in fills
        ]
        return FinBTResults(
            equity_curve=list(zip(stamps, equity.tolist(), strict=True)),
            target_history=target_history,
            turnover_history=turnover_history,
            group_exposure_history=group_history,
            exposure_history=exposure_history,
            trade_events=trade_events,
            cash=self._cash,
        )
