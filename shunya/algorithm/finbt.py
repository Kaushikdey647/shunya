"""FinBT: daily backtests of a :class:`~shunya.algorithm.finstrat.FinStrat` on its own panel."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .finbt_results import FinBTResults
from .finstrat import FinStrat
from .simulator import Constraints, simulate

_BREACH_NAMES = ("Group gross cap", "Group net cap", "Turnover budget", "ADV cap")


class FinBT:
    """
    Backtests a :class:`FinStrat` on its ``fin_ts`` panel with the jitted simulator in
    :mod:`shunya.algorithm.simulator`.

    Requires multi-ticker ``fin_ts.df`` with ``(Ticker, Date)`` MultiIndex and finite OHLCV
    for every ticker on the common calendar. :meth:`run` computes the strategy's whole-panel
    :meth:`FinStrat.weights`, then simulates: dollar targets are sized on bar ``t``'s close
    equity and fill as fractional shares at bar ``t + 1``'s open. It returns a
    :class:`~shunya.algorithm.finbt_results.FinBTResults`; the last one is also kept on
    :attr:`results`.

    If ``fin_strat.neutralization == 'group'``, pass ``group_column`` naming a column present
    on ``fin_ts.df`` for each ``(Ticker, Date)`` row (default ``Sector``). For ``'sector'`` /
    ``'industry'``, the panel must include ``Sector`` / ``Industry`` respectively.

    ``commission`` is a fraction of traded value; ``slippage_pct`` is an adverse percent move
    on the open fill (capped at the bar's high / low). A common conservative choice for
    liquid, active strategies is ``0.0002`` (2 bps per trade); fast markets or larger
    notionals may warrant ``0.0005`` (5 bps) or higher.
    """

    def __init__(
        self,
        fin_strat: FinStrat,
        *,
        cash: float = 100_000.0,
        commission: float = 0.0,
        slippage_pct: float = 0.0,
        group_column: Optional[str] = None,
        sector_gross_cap_fraction: Optional[float] = None,
        sector_cap_mode: str = "rescale",
        sector_group_column: str = "Sector",
        group_net_cap_fraction: Optional[float] = None,
        turnover_budget_fraction: Optional[float] = None,
        adv_participation_fraction: Optional[float] = None,
        constraints_mode: str = "rescale",
        validate_finite_targets: bool = True,
    ) -> None:
        fin_ts = fin_strat.fin_ts
        df = fin_ts.df
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("fin_ts.df is empty")
        if not isinstance(df.index, pd.MultiIndex):
            raise ValueError("FinBT requires multi-ticker finTs with MultiIndex (Ticker, Date).")
        if tuple(df.index.names) != ("Ticker", "Date"):
            raise ValueError(f"Expected index names ('Ticker', 'Date'), got {tuple(df.index.names)!r}")

        self._strat = fin_strat
        self._ts = fin_ts
        self._cash = float(cash)
        self._commission = float(commission)
        self._slippage_pct = float(slippage_pct)
        if self._slippage_pct < 0:
            raise ValueError("slippage_pct must be non-negative")
        self._group_column = group_column
        n = fin_strat.neutralization
        if n == "group":
            if not self._group_column:
                self._group_column = "Sector"
            if self._group_column not in df.columns:
                raise KeyError(
                    f"group_column {self._group_column!r} not found in fin_ts.df. "
                    "Expected one of {'Sector', 'Industry'} "
                    "or a custom column added per (Ticker, Date)."
                )
        elif n == "sector":
            if "Sector" not in df.columns:
                raise KeyError(
                    "neutralization='sector' requires a 'Sector' column on fin_ts.df "
                    "(e.g. attach classifications or equivalent)."
                )
        elif n == "industry":
            if "Industry" not in df.columns:
                raise KeyError(
                    "neutralization='industry' requires an 'Industry' column on fin_ts.df "
                    "(e.g. attach classifications or equivalent)."
                )
        self._sector_gross_cap_fraction = sector_gross_cap_fraction
        self._sector_cap_mode = str(sector_cap_mode)
        self._sector_group_column = str(sector_group_column)
        self._group_net_cap_fraction = group_net_cap_fraction
        self._turnover_budget_fraction = turnover_budget_fraction
        self._adv_participation_fraction = adv_participation_fraction
        self._constraints_mode = str(constraints_mode)
        if self._sector_gross_cap_fraction is not None:
            if not (0.0 < float(self._sector_gross_cap_fraction) <= 1.0):
                raise ValueError("sector_gross_cap_fraction must be in (0, 1]")
            if self._sector_cap_mode not in ("rescale", "raise"):
                raise ValueError("sector_cap_mode must be 'rescale' or 'raise'")
            if self._sector_group_column not in df.columns:
                raise KeyError(
                    f"sector_group_column {self._sector_group_column!r} not found in fin_ts.df"
                )
        if self._group_net_cap_fraction is not None and not (0.0 < float(self._group_net_cap_fraction) <= 1.0):
            raise ValueError("group_net_cap_fraction must be in (0, 1]")
        if self._turnover_budget_fraction is not None and not (0.0 < float(self._turnover_budget_fraction) <= 2.0):
            raise ValueError("turnover_budget_fraction must be in (0, 2]")
        if self._adv_participation_fraction is not None and not (0.0 < float(self._adv_participation_fraction) <= 1.0):
            raise ValueError("adv_participation_fraction must be in (0, 1]")
        if self._constraints_mode not in ("rescale", "raise"):
            raise ValueError("constraints_mode must be 'rescale' or 'raise'")
        self._validate_finite_targets = bool(validate_finite_targets)
        self._results: Optional[FinBTResults] = None

    _OHLCV = ("Open", "High", "Low", "Close", "Volume")

    def _sim_grid(self) -> Tuple[pd.DatetimeIndex, np.ndarray, List[int], List[str]]:
        """
        Simulation calendar and tickers as rows / columns of the panel tensor bundle.

        The calendar is ``fin_ts``'s aligned calendar, else the dates on which every ticker
        has a row. Every ticker must have finite OHLCV on it.
        """
        ts = self._ts
        df = ts.df
        miss = [c for c in self._OHLCV if c not in df.columns]
        if miss:
            raise KeyError(f"fin_ts.df missing columns {miss}")
        bundle = ts.get_or_build_context_ohlcv_tensor_bundle()
        if bundle is None:
            raise ValueError("FinBT requires multi-ticker finTs with MultiIndex (Ticker, Date).")
        present = set(df.index.get_level_values("Ticker").unique())
        tickers = [t for t in ts.ticker_list if t in present]
        if len(tickers) < 2:
            raise ValueError("Need at least two tickers with OHLCV rows for FinBT.")
        cols = [bundle.ticker_order.index(t) for t in tickers]

        cal = ts._aligned_calendar
        if cal is not None and len(cal):
            common = pd.DatetimeIndex(cal)
        else:
            has_row = pd.Series(True, index=df.index).unstack("Ticker").reindex(columns=tickers)
            has_row.index = pd.DatetimeIndex(has_row.index).normalize()
            common = pd.DatetimeIndex(has_row.index[has_row.notna().all(axis=1)]).unique().sort_values()
        if len(common) == 0:
            raise ValueError("Empty common OHLCV calendar; align tickers or widen dates.")
        rows = bundle.calendar.get_indexer(common)
        finite = np.ones((len(common), len(cols)), dtype=bool)
        for arr in (bundle.open, bundle.high, bundle.low, bundle.close, bundle.volume):
            picked = arr[np.where(rows >= 0, rows, 0)][:, cols]
            finite &= np.isfinite(picked) & (rows >= 0)[:, None]
        if not finite.all():
            j = int(np.argwhere(~finite)[0][1])
            raise ValueError(
                f"FinBT: missing OHLCV for {tickers[j]!r} on common calendar; "
                "run finTs.align_universe(...) on required columns first."
            )
        return common, rows, cols, tickers

    @property
    def results(self) -> FinBTResults:
        """Results of the last :meth:`run`."""
        if self._results is None:
            raise RuntimeError("Call run() before reading results.")
        return self._results

    def run(self) -> FinBTResults:
        """Compute the strategy's weights, simulate the book, and return :class:`FinBTResults`."""
        sim_dates, rows, cols, tickers = self._sim_grid()
        sig = self._strat.weights(group_column=self._group_column)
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

        group_col = self._sector_group_column
        codes, known, labels = self._labels(group_col, rows, cols)
        caps_on = self._sector_gross_cap_fraction is not None or self._group_net_cap_fraction is not None
        if caps_on:
            if codes is None:
                raise KeyError(f"sector_group_column {group_col!r} not found in fin_ts.df")
            missing = active & ~known
            if missing.any():
                t, j = map(int, np.argwhere(missing)[0])
                raise ValueError(f"Missing group label for {tickers[j]!r} at {sim_dates[t]}")

        out = simulate(
            open_=ohlcv["Open"],
            high=ohlcv["High"],
            low=ohlcv["Low"],
            close=ohlcv["Close"],
            volume=ohlcv["Volume"],
            weights=sig.weights[pick],
            active=active,
            rebalance=sig.rebalance[rows],
            codes=codes if codes is not None else np.zeros(active.shape, dtype=np.int32),
            num_groups=len(labels),
            cash=self._cash,
            commission=self._commission,
            slippage=self._slippage_pct,
            constraints=Constraints(
                group_gross_cap=self._sector_gross_cap_fraction,
                group_net_cap=self._group_net_cap_fraction,
                turnover_budget=self._turnover_budget_fraction,
                adv_participation=self._adv_participation_fraction,
            ),
        )
        self._raise_on_breach(out["breaches"], sim_dates)
        reb = out["rebalance"].astype(bool)
        targets = out["targets"].astype(float)
        if self._validate_finite_targets:
            bad = reb[:, None] & ~np.isfinite(targets)
            if bad.any():
                t, j = map(int, np.argwhere(bad)[0])
                raise ValueError(f"non-finite portfolio target for {tickers[j]!r}: {targets[t, j]!r}")

        self._results = self._build_results(
            sim_dates, tickers, out, reb, targets, active, codes, known, labels
        )
        return self._results

    def _labels(
        self, column: str, rows: np.ndarray, cols: List[int]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Tuple[str, ...]]:
        if not column or column not in self._ts.df.columns:
            return None, None, ("",)
        codes, known, labels = self._strat.group_codes(column)
        pick = np.ix_(rows, cols)
        return codes[pick], known[pick], labels

    def _raise_on_breach(self, breaches: np.ndarray, dates: pd.DatetimeIndex) -> None:
        modes = (
            self._sector_cap_mode,
            self._constraints_mode,
            self._constraints_mode,
            self._constraints_mode,
        )
        for k, mode in enumerate(modes):
            hit = np.flatnonzero(breaches[:, k])
            if mode == "raise" and len(hit):
                raise ValueError(f"{_BREACH_NAMES[k]} breached at {dates[hit[0]]}")

    def _build_results(
        self,
        dates: pd.DatetimeIndex,
        tickers: List[str],
        out: Dict[str, np.ndarray],
        reb: np.ndarray,
        targets: np.ndarray,
        active: np.ndarray,
        codes: Optional[np.ndarray],
        known: Optional[np.ndarray],
        labels: Tuple[str, ...],
    ) -> FinBTResults:
        equity = out["equity"].astype(float)
        stamps = [pd.Timestamp(d) for d in dates]
        target_history: List[Tuple[pd.Timestamp, Dict[str, float]]] = []
        turnover_history: List[Tuple[pd.Timestamp, float]] = []
        exposure_history: List[Tuple[pd.Timestamp, float, float, float]] = []
        group_history: List[Tuple[pd.Timestamp, Dict[str, Dict[str, float]]]] = []
        prev: Optional[np.ndarray] = None
        for t in np.flatnonzero(reb):
            row = targets[t]
            cap = equity[t]
            target_history.append((stamps[t], dict(zip(tickers, row.tolist()))))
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
                    gross: Dict[str, float] = {}
                    net: Dict[str, float] = {}
                    for j in np.flatnonzero(act):
                        g = labels[codes[t, j]]
                        gross[g] = gross.get(g, 0.0) + abs(float(row[j]))
                        net[g] = net.get(g, 0.0) + float(row[j])
                    group_history.append((stamps[t], {"gross_by_group": gross, "net_by_group": net}))

        size, price = out["fill_size"], out["fill_price"]
        trade_events: List[Dict[str, Any]] = [
            {
                "ts": stamps[t],
                "ticker": tickers[j],
                "side": "buy" if size[t, j] > 0 else "sell",
                "size": float(abs(size[t, j])),
                "price": float(price[t, j]),
                "value": float(abs(size[t, j]) * price[t, j]),
            }
            for t, j in zip(*np.nonzero(size))
        ]
        return FinBTResults(
            equity_curve=list(zip(stamps, equity.tolist())),
            target_history=target_history,
            turnover_history=turnover_history,
            group_exposure_history=group_history,
            exposure_history=exposure_history,
            trade_events=trade_events,
            bar_spec=self._ts.bar_spec,
            cash=self._cash,
        )
