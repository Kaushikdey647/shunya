"""FinBT: Backtrader cerebro wrapper around :class:`~shunya.algorithm.finstrat.FinStrat`."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import backtrader as bt
import jax.numpy as jnp
import numpy as np
import pandas as pd

from ..data.fints import finTs
from .finbt_results import FinBTResults
from .finstrat import FinStrat
from .targets import (
    apply_group_gross_cap,
    apply_group_net_cap,
    cap_deltas_by_adv,
    enforce_turnover_budget,
)


class _FinBTStrategy(bt.Strategy):
    """Rebalance each bar to :meth:`FinStrat.pass_` notionals (per data feed / ticker)."""

    params = (
        ("fin_strat", None),
        ("ticker_order", []),
        ("group_column", None),
        ("sector_gross_cap_fraction", None),
        ("sector_cap_mode", "rescale"),
        ("sector_group_column", "Sector"),
        ("group_net_cap_fraction", None),
        ("turnover_budget_fraction", None),
        ("adv_participation_fraction", None),
        ("constraints_mode", "rescale"),
        ("validate_finite_targets", True),
    )

    def __init__(self) -> None:
        self._ticker_to_data: dict[str, bt.LineRoot] = {}
        for d in self.datas:
            name = d._name
            if name:
                self._ticker_to_data[name] = d
        self.equity_curve: List[Tuple[pd.Timestamp, float]] = []
        self.target_history: List[Tuple[pd.Timestamp, Dict[str, float]]] = []
        self.turnover_history: List[Tuple[pd.Timestamp, float]] = []
        self.group_exposure_history: List[Tuple[pd.Timestamp, Dict[str, Dict[str, float]]]] = []
        self.exposure_history: List[Tuple[pd.Timestamp, float, float, float]] = []
        self.trade_events: List[Dict[str, Any]] = []
        self._prev_targets: Dict[str, float] = {}
        self._prev_exec_dt: Optional[pd.Timestamp] = None

    def _current_dt(self) -> pd.Timestamp:
        return pd.Timestamp(bt.num2date(self.datas[0].datetime[0]))

    def notify_order(self, order: Any) -> None:
        """Record completed Backtrader fills into ``trade_events``."""
        if order.status != order.Completed:
            return
        ex = order.executed
        if ex.size == 0:
            return
        name = getattr(order.data, "_name", None) or ""
        dt_raw = getattr(ex, "dt", None)
        if dt_raw is not None:
            dt = pd.Timestamp(bt.num2date(dt_raw))
        else:
            dt = self._current_dt()
        side = "buy" if order.isbuy() else "sell"
        self.trade_events.append(
            {
                "ts": dt,
                "ticker": str(name),
                "side": side,
                "size": float(abs(ex.size)),
                "price": float(ex.price) if ex.price else None,
                "value": float(abs(ex.value)) if ex.value else None,
            }
        )

    def next(self) -> None:
        """Rebalance each bar via ``FinStrat.pass_`` and ``order_target_value``."""
        dt = self._current_dt()
        fs: FinStrat = self.p.fin_strat
        ts = fs._ts
        try:
            self.equity_curve.append((dt, float(self.broker.getvalue())))
            try:
                names = fs.tickers_at(dt)
            except ValueError:
                return
            if not names:
                return
            capital = float(self.broker.getvalue())
            if capital <= 0:
                return
            pass_kw: dict = {"tickers": names}
            if fs.neutralization == "group":
                col = self.p.group_column
                if not col:
                    raise ValueError(
                        "FinStrat uses neutralization='group'; pass group_column= to FinBT(…)"
                    )
                pass_kw["group_ids"] = fs.group_labels_at(dt, names, col)
            raw = fs.pass_(None, capital, execution_date=dt, **pass_kw)
            targets = np.asarray(jnp.asarray(raw), dtype=float)
            name_to_target = {n: float(targets[i]) for i, n in enumerate(names)}
            if self.p.sector_gross_cap_fraction is not None:
                gcol = self.p.sector_group_column
                group_ids = fs.group_labels_at(dt, names, gcol)
                group_map = {n: str(group_ids[i]) for i, n in enumerate(names)}
                name_to_target, _breached = apply_group_gross_cap(
                    name_to_target,
                    group_map,
                    max_group_gross_fraction=float(self.p.sector_gross_cap_fraction),
                    on_breach=self.p.sector_cap_mode,
                )
            if self.p.group_net_cap_fraction is not None:
                gcol = self.p.sector_group_column
                group_ids = fs.group_labels_at(dt, names, gcol)
                group_map = {n: str(group_ids[i]) for i, n in enumerate(names)}
                name_to_target, _breached_net = apply_group_net_cap(
                    name_to_target,
                    group_map,
                    max_group_net_fraction=float(self.p.group_net_cap_fraction),
                    on_breach=self.p.constraints_mode,
                )
            if self.p.turnover_budget_fraction is not None and self._prev_targets:
                name_to_target, _obs_turn, _limit_turn = enforce_turnover_budget(
                    name_to_target,
                    self._prev_targets,
                    max_turnover_fraction=float(self.p.turnover_budget_fraction),
                    on_breach=self.p.constraints_mode,
                )
            if self.p.adv_participation_fraction is not None and self._prev_targets:
                raw_deltas = {
                    n: float(name_to_target.get(n, 0.0) - self._prev_targets.get(n, 0.0))
                    for n in names
                }
                adv_usd = {}
                df = fs._ts.df
                for n in names:
                    key = (n, dt)
                    if key not in df.index:
                        continue
                    row = df.loc[key]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[-1]
                    close = float(row.get("Close", np.nan))
                    vol = float(row.get("Volume", np.nan))
                    if np.isfinite(close) and np.isfinite(vol) and close > 0 and vol >= 0:
                        adv_usd[n] = close * vol
                capped_deltas, _breached_adv = cap_deltas_by_adv(
                    raw_deltas,
                    adv_usd,
                    max_adv_fraction=float(self.p.adv_participation_fraction),
                    on_breach=self.p.constraints_mode,
                )
                for n in names:
                    base = float(self._prev_targets.get(n, 0.0))
                    name_to_target[n] = base + float(capped_deltas.get(n, 0.0))

            full_targets = {t: float(name_to_target.get(t, 0.0)) for t in self.p.ticker_order}
            if self.p.validate_finite_targets:
                for t, v in full_targets.items():
                    if not np.isfinite(v):
                        raise ValueError(f"non-finite portfolio target for {t!r}: {v!r}")
            self.target_history.append((dt, full_targets))
            gross_n = sum(abs(v) for v in full_targets.values())
            long_n = sum(max(v, 0.0) for v in full_targets.values())
            short_n = sum(max(-v, 0.0) for v in full_targets.values())
            gl = gross_n / capital if capital > 0 else 0.0
            le = long_n / capital if capital > 0 else 0.0
            se = short_n / capital if capital > 0 else 0.0
            self.exposure_history.append((dt, float(gl), float(le), float(se)))
            if self._prev_targets:
                turnover = sum(
                    abs(full_targets.get(t, 0.0) - self._prev_targets.get(t, 0.0))
                    for t in self.p.ticker_order
                )
                self.turnover_history.append((dt, float(turnover)))
            self._prev_targets = dict(full_targets)

            if self.p.sector_group_column:
                try:
                    gcol = self.p.sector_group_column
                    gids = fs.group_labels_at(dt, names, gcol)
                    gross_by_group: Dict[str, float] = {}
                    net_by_group: Dict[str, float] = {}
                    for i, n in enumerate(names):
                        g = str(gids[i])
                        v = float(name_to_target.get(n, 0.0))
                        gross_by_group[g] = gross_by_group.get(g, 0.0) + abs(v)
                        net_by_group[g] = net_by_group.get(g, 0.0) + v
                    self.group_exposure_history.append(
                        (dt, {"gross_by_group": gross_by_group, "net_by_group": net_by_group})
                    )
                except Exception:
                    pass

            for t in self.p.ticker_order:
                d = self._ticker_to_data.get(t)
                if d is None:
                    continue
                tv = name_to_target.get(t, 0.0)
                self.order_target_value(data=d, target=tv)
        finally:
            self._prev_exec_dt = dt


class FinBT:
    """
    Backtests a :class:`FinStrat` on the same :class:`finTs` panel using backtrader.

    Requires multi-ticker ``fin_ts.df`` with ``(Ticker, Date)`` MultiIndex. Construct
    :class:`FinStrat` with the **same** ``fin_ts`` instance.
    :meth:`run` returns a :class:`~shunya.algorithm.finbt_results.FinBTResults`; the last
    one is also kept on :attr:`results`.

    :meth:`run` resets :meth:`FinStrat.reset_pipeline_state` so BRAIN-style **decay**
    (temporal EMA) starts clean. If ``fin_strat.neutralization == 'group'``,
    pass ``group_column`` naming a column present on ``fin_ts.df`` for each
    ``(Ticker, Date)`` row. For ``'sector'`` / ``'industry'``, the panel must
    include ``Sector`` / ``Industry`` respectively (no ``group_column`` needed).

    ``commission`` is passed to backtrader's broker as the commission rate; set
    ``slippage_pct`` to a positive fraction for adverse percent slippage on
    executions. A common conservative choice for liquid, active strategies is
    ``0.0002`` (2 bps per trade); fast markets or larger notionals may warrant
    ``0.0005`` (5 bps) or higher.
    """

    def __init__(
        self,
        fin_strat: FinStrat,
        fin_ts: finTs,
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
        if fin_strat._ts is not fin_ts:
            raise ValueError("fin_strat must be built with the same fin_ts instance (identity).")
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

    @staticmethod
    def _ohlcv_frames(fin_ts: finTs) -> Dict[str, pd.DataFrame]:
        df = fin_ts.df
        need = ["Open", "High", "Low", "Close", "Volume"]
        raw: Dict[str, pd.DataFrame] = {}
        for t in fin_ts.ticker_list:
            if t not in df.index.get_level_values(0):
                continue
            sub = df.xs(t, level="Ticker").copy()
            miss = [c for c in need if c not in sub.columns]
            if miss:
                raise KeyError(f"Ticker {t!r} missing columns {miss}")
            ohlc = sub[need].sort_index()
            ohlc.index = pd.to_datetime(ohlc.index)
            ohlc = ohlc[~ohlc.index.duplicated(keep="last")]
            raw[t] = ohlc
        if len(raw) < 2:
            raise ValueError("Need at least two tickers with OHLCV rows for FinBT.")

        cal = fin_ts._aligned_calendar
        if cal is not None and len(cal):
            common = cal
        else:
            idx_sets = [
                set(pd.DatetimeIndex(f.index).normalize()) for f in raw.values()
            ]
            common = pd.DatetimeIndex(sorted(set.intersection(*idx_sets)))
        if len(common) == 0:
            raise ValueError("Empty common OHLCV calendar; align tickers or widen dates.")

        out: Dict[str, pd.DataFrame] = {}
        for t, ohlc in raw.items():
            aligned = ohlc.reindex(common)
            if aligned[need].isna().any().any():
                raise ValueError(
                    f"FinBT: missing OHLCV for {t!r} on common calendar; "
                    "run finTs.align_universe(...) on required columns first."
                )
            out[t] = aligned
        return out

    @property
    def results(self) -> FinBTResults:
        """Results of the last :meth:`run`."""
        if self._results is None:
            raise RuntimeError("Call run() before reading results.")
        return self._results

    def run(self, **cerebro_kw: Any) -> FinBTResults:
        """Build cerebro, attach data feeds, run the backtest, and return its :class:`FinBTResults`."""
        self._strat.reset_pipeline_state()
        frames = self._ohlcv_frames(self._ts)
        tickers = [t for t in self._ts.ticker_list if t in frames]

        cerebro = bt.Cerebro(**cerebro_kw)
        cerebro.broker.setcash(self._cash)
        cerebro.broker.setcommission(commission=self._commission)
        if self._slippage_pct > 0:
            cerebro.broker.set_slippage_perc(
                perc=self._slippage_pct,
                slip_open=True,
                slip_limit=True,
                slip_match=True,
                slip_out=False,
            )

        for t in tickers:
            data = bt.feeds.PandasData(dataname=frames[t], name=t)
            cerebro.adddata(data, name=t)

        cerebro.addstrategy(
            _FinBTStrategy,
            fin_strat=self._strat,
            ticker_order=tickers,
            group_column=self._group_column,
            sector_gross_cap_fraction=self._sector_gross_cap_fraction,
            sector_cap_mode=self._sector_cap_mode,
            sector_group_column=self._sector_group_column,
            group_net_cap_fraction=self._group_net_cap_fraction,
            turnover_budget_fraction=self._turnover_budget_fraction,
            adv_participation_fraction=self._adv_participation_fraction,
            constraints_mode=self._constraints_mode,
            validate_finite_targets=self._validate_finite_targets,
        )
        cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
        cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe", riskfreerate=0.0, annualize=True)

        strat: _FinBTStrategy = cerebro.run()[0]
        self._results = FinBTResults.from_strategy(strat, bar_spec=self._ts.bar_spec, cash=self._cash)
        return self._results
