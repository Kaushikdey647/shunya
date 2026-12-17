"""FinStrat: BRAIN-style alpha pipeline (decay, truncate, neutralize, scale) on finTs panels."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, List, Literal, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from ..data.fints import ContextOhlcvTensorBundle, finTs
from ..data.timeframes import normalize_bar_timestamp
from ..utils import indicators
from . import cross_section
from .alpha_context import AlphaContext, AlphaSeries
from shunya.adapters.jax_cross_section_ops import JaxCrossSectionOps
from shunya.ports.cross_section_ops import CrossSectionOps

Neutralization = Literal["none", "market", "group", "sector", "industry"]
DecayMode = Literal["ema", "linear"]
NanPolicy = Literal["strict", "zero_fill"]
TemporalMode = Literal["bar_step", "elapsed_trading_time"]
STANDARD_GROUP_COLUMNS: Tuple[str, ...] = ("Sector", "Industry")


@jax.jit
def _jit_scale_gross(s: jnp.ndarray, capital: jnp.ndarray) -> jnp.ndarray:
    """Scale scores to dollar notionals with gross ``sum(|w|) == capital``."""
    cap = jnp.asarray(capital, dtype=s.dtype)
    g = jnp.sum(jnp.abs(s))
    return jnp.where(g > 0, s / g * cap, jnp.zeros_like(s))


@jax.jit
def _jit_clip_rescale_gross(
    notionals: jnp.ndarray, capital: jnp.ndarray, lim: jnp.ndarray
) -> jnp.ndarray:
    """Clip each leg to ±``lim`` then rescale gross to ``capital``."""
    clipped = jnp.clip(notionals, -lim, lim)
    cap = jnp.asarray(capital, dtype=notionals.dtype)
    g = jnp.sum(jnp.abs(clipped))
    return jnp.where(g > 0, clipped / g * cap, jnp.zeros_like(clipped))


@dataclass(frozen=True)
class SignalPanel:
    """
    Output of :meth:`FinStrat.weights`: one row per execution bar of the panel calendar.

    ``weights`` rows sum to gross 1 on rebalance bars (0 for names outside the bar's
    universe and on non-rebalance bars). ``tradable[t]`` is the universe used at bar
    ``t`` (finite OHLCV on its signal bar); ``rebalance[t]`` is False where no name was
    tradable (warm-up rows before ``signal_delay``, empty universes).
    """

    dates: pd.DatetimeIndex
    tickers: Tuple[str, ...]
    weights: np.ndarray
    tradable: np.ndarray
    rebalance: np.ndarray


@partial(
    jax.jit,
    static_argnames=("decay_mode", "decay_window", "truncation", "neutralization", "num_groups"),
)
def _post_alpha_pipeline(
    raw: jnp.ndarray,
    active: jnp.ndarray,
    gaps: jnp.ndarray,
    codes: jnp.ndarray,
    decay: jnp.ndarray,
    max_weight: jnp.ndarray,
    *,
    decay_mode: str,
    decay_window: int,
    truncation: float,
    neutralization: str,
    num_groups: int,
) -> jnp.ndarray:
    """
    Decay → truncate → neutralize → gross-1 scaling → per-name cap over a ``(T, n)`` panel.

    ``active[t]`` marks the names traded at bar ``t``; decay state only advances there,
    as it did when the pipeline ran bar by bar. ``max_weight <= 0`` disables the cap.
    """
    n = raw.shape[1]

    if decay_mode == "ema":

        def ema_step(state, row):
            prev, has = state
            x, act, g = row
            d_eff = decay ** g.astype(jnp.float32)
            sm = jnp.where(has, (1.0 - d_eff) * x + d_eff * prev, x)
            return (jnp.where(act, sm, prev), has | act), sm

        init = (jnp.zeros(n, jnp.float32), jnp.zeros(n, bool))
        _, s = jax.lax.scan(ema_step, init, (raw, active, gaps))
        s = jnp.where(decay > 0.0, s, raw)
    elif decay_window > 1:
        pos_w = jnp.arange(1, decay_window + 1, dtype=jnp.float32)[:, None]

        def lin_step(state, row):
            buf, cnt = state
            x, act, g = row
            pushes = jnp.minimum(g, decay_window)
            pushed = jax.lax.fori_loop(
                0, pushes, lambda _, b: jnp.concatenate([b[1:], x[None, :]], axis=0), buf
            )
            new_cnt = jnp.minimum(cnt + g, decay_window)
            valid = jnp.arange(decay_window)[:, None] >= (decay_window - new_cnt)[None, :]
            w = jnp.where(valid, pos_w, 0.0)
            out = jnp.sum(w * pushed, axis=0) / jnp.sum(w, axis=0)
            return (jnp.where(act, pushed, buf), jnp.where(act, new_cnt, cnt)), out

        init = (jnp.zeros((decay_window, n), jnp.float32), jnp.zeros(n, jnp.int32))
        _, s = jax.lax.scan(lin_step, init, (raw, active, gaps))
    else:
        s = raw

    nan = jnp.float32(jnp.nan)
    s = jnp.where(active, s, nan)
    if truncation > 0.0:
        s = jnp.where(active, cross_section.winsorize(s, truncation), nan)
    if neutralization == "market":
        s = jnp.where(active, cross_section.neutralize_market(s), nan)
    elif neutralization in ("group", "sector", "industry"):
        s = jnp.where(active, cross_section.neutralize_group_codes(s, codes, num_groups), nan)
    w = cross_section.scale(s)
    clipped = jnp.clip(w, -max_weight, max_weight)
    g = jnp.sum(jnp.abs(clipped), axis=-1, keepdims=True)
    capped = jnp.where(g > 0, clipped / jnp.where(g > 0, g, 1.0), 0.0)
    w = jnp.where(max_weight > 0, capped, w)
    return jnp.where(active, w, 0.0)


class FinStrat:
    """
    WorldQuant BRAIN-style pipeline: raw alpha from a context-based ``algorithm``,
    then optional temporal **decay**, **truncation** (winsorize), **neutralization**,
    and dollar scaling to book size.

    Typical BRAIN order: decay (smooth alpha through time) → truncate tails →
    neutralize → scale gross notional to ``capital``. Truncation, neutralization
    (except label encoding for groups), and gross scaling use JAX JIT via
    :mod:`shunya.algorithm.cross_section` (default) or a pluggable
    :class:`~shunya.ports.cross_section_ops.CrossSectionOps` implementation.
    """

    def __init__(
        self,
        fin_ts: finTs,
        algorithm: Callable[[AlphaContext], Union[AlphaSeries, jnp.ndarray]],
        *,
        decay_mode: DecayMode = "ema",
        decay: float = 0.0,
        decay_window: int = 1,
        signal_delay: int = 0,
        nan_policy: NanPolicy = "strict",
        temporal_mode: TemporalMode = "bar_step",
        neutralization: Neutralization = "market",
        truncation: float = 0.0,
        max_single_weight: Optional[float] = None,
        jit_algorithm: bool = False,
        panel_columns: Optional[Sequence[str]] = None,
        cross_section_ops: Optional[CrossSectionOps] = None,
    ) -> None:
        """
        Args:
            fin_ts: Multi-ticker panel source.
            algorithm: ``f(ctx) -> (n_stocks,)`` scores where ``ctx`` is
                :class:`~shunya.algorithm.alpha_context.AlphaContext`.
            decay_mode: ``\"ema\"`` or ``\"linear`` (BRAIN integer window).
            decay: EMA coefficient in ``[0, 1)`` when ``decay_mode=\"ema\"``.
            decay_window: BRAIN linear window ``n \\ge 1`` when ``decay_mode=\"linear\"``.
            signal_delay: Signal lag in **bars** on the panel calendar (``1`` = prior bar;
                for daily panels, typically the prior trading day).
            nan_policy: ``strict`` or ``zero_fill`` for non-finite raw scores.
            neutralization: ``\"market\"`` (cross-sectional demean), ``\"none\"``,
                ``\"sector\"`` / ``\"industry\"`` (demean within ``Sector`` / ``Industry``),
                or ``\"group\"`` (demean within caller-supplied ``group_ids``).
            truncation: Symmetric winsor fraction in ``[0, 0.5)``.
            max_single_weight: Optional per-name gross cap as fraction of ``capital``.
            jit_algorithm: Deprecated for context-based API; must be ``False``.
            panel_columns: Optional column subset for :meth:`panel_at`.
            cross_section_ops: Pluggable winsorize / neutralization backend (default JAX).
        """
        if decay_mode not in ("ema", "linear"):
            raise ValueError(f"decay_mode must be 'ema' or 'linear', got {decay_mode!r}")
        if decay_mode == "ema":
            if not (0.0 <= decay < 1.0):
                raise ValueError(f"decay must be in [0, 1) for ema mode, got {decay}")
        else:
            if decay_window < 1:
                raise ValueError(f"decay_window must be >= 1 for linear mode, got {decay_window}")
        if signal_delay < 0:
            raise ValueError(f"signal_delay must be non-negative, got {signal_delay}")
        if nan_policy not in ("strict", "zero_fill"):
            raise ValueError(f"nan_policy must be 'strict' or 'zero_fill', got {nan_policy!r}")
        if temporal_mode not in ("bar_step", "elapsed_trading_time"):
            raise ValueError(
                f"temporal_mode must be 'bar_step' or 'elapsed_trading_time', got {temporal_mode!r}"
            )
        if neutralization not in ("none", "market", "group", "sector", "industry"):
            raise ValueError(
                "neutralization must be 'none', 'market', 'group', 'sector', or 'industry', "
                f"got {neutralization!r}"
            )
        if truncation < 0 or truncation >= 0.5:
            raise ValueError(f"truncation must be in [0, 0.5), got {truncation}")
        if max_single_weight is not None and not (0.0 < max_single_weight <= 1.0):
            raise ValueError(f"max_single_weight must be in (0, 1], got {max_single_weight}")
        if not callable(algorithm):
            raise TypeError("algorithm must be callable and accept AlphaContext")
        if jit_algorithm:
            raise ValueError(
                "jit_algorithm is not supported in context-based alpha mode; "
                "JAX processing is managed internally by FinStrat."
            )

        self._ts = fin_ts
        self._algorithm = algorithm
        self._decay_mode: DecayMode = decay_mode
        self._decay = float(decay)
        self._decay_window = int(decay_window)
        self._signal_delay = int(signal_delay)
        self._nan_policy: NanPolicy = nan_policy
        self._temporal_mode: TemporalMode = temporal_mode
        self._neutralization = neutralization
        self._truncation = float(truncation)
        self._max_single_weight = max_single_weight
        self._ema_prev: dict[str, float] = {}
        self._linear_hist: dict[str, deque[float]] = {}
        self._last_decay_timestamp: Optional[pd.Timestamp] = None
        self._panel_columns: Optional[Tuple[str, ...]] = (
            tuple(panel_columns) if panel_columns is not None else None
        )
        if self._panel_columns is not None and not self._panel_columns:
            raise ValueError("panel_columns must be non-empty when provided")

        self._cs_ops: CrossSectionOps = cross_section_ops or JaxCrossSectionOps()

    @property
    def fin_ts(self) -> finTs:
        """Panel the strategy reads (and :class:`~shunya.algorithm.finbt.FinBT` simulates on)."""
        return self._ts

    @property
    def decay(self) -> float:
        """EMA or linear decay strength (0 disables temporal smoothing)."""
        return self._decay

    @property
    def decay_mode(self) -> DecayMode:
        """``ema`` or ``linear`` temporal decay mode."""
        return self._decay_mode

    @property
    def decay_window(self) -> int:
        """Lookback length when ``decay_mode`` is ``linear``."""
        return self._decay_window

    @property
    def signal_delay(self) -> int:
        """Panel bars to lag before reading features at execution time."""
        return self._signal_delay

    @property
    def neutralization(self) -> Neutralization:
        """Cross-section neutralization applied after truncation."""
        return self._neutralization

    @property
    def temporal_mode(self) -> TemporalMode:
        """Whether decay advances per bar step or elapsed trading time."""
        return self._temporal_mode

    @property
    def truncation(self) -> float:
        """Winsor tail fraction (0 skips truncation)."""
        return self._truncation

    def reset_pipeline_state(self) -> None:
        """Clear temporal decay state (call before a new backtest or walk-forward run)."""
        self._ema_prev.clear()
        self._linear_hist.clear()
        self._last_decay_timestamp = None

    def panel_date_for_execution(self, execution_date: Union[str, pd.Timestamp]) -> pd.Timestamp:
        """
        Map backtest **execution** bar time to the timestamp used to load the feature panel
        (after applying :attr:`signal_delay`).
        """
        if self._signal_delay <= 0:
            return normalize_bar_timestamp(execution_date, self._ts.bar_spec)
        return self._ts.execution_lag_calendar_date(
            execution_date,
            lag=self._signal_delay,
            forbid_cross_session=False,
        )

    def panel_at(
        self,
        date: Union[str, pd.Timestamp],
        *,
        live: bool = True,
        pasteurize: bool = False,
    ) -> Tuple[jnp.ndarray, List[str]]:
        """
        Cross-section for **execution** date ``date``: rows follow ``fin_ts.ticker_list``
        order. If :attr:`signal_delay` is positive, features load from
        :meth:`panel_date_for_execution`.

        By default keeps only tickers with **no NaN** in the feature block.
        If ``pasteurize`` is True (BRAIN-style pasteurization), impute column NaNs with
        the cross-sectional mean for that date (then still skip rows that are all-NaN).

        Returns ``(panel, tickers)``. Column order is ``STRATEGY_FEATURES_LIVE`` or
        ``STRATEGY_FEATURES`` when ``live`` matches, unless ``panel_columns`` was set on
        :class:`FinStrat` (then that tuple defines ``feat_cols``).
        """
        dt = self.panel_date_for_execution(date)
        df = self._ts.df
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("finTs dataframe is empty")
        if not isinstance(df.index, pd.MultiIndex):
            raise ValueError(
                "panel_at requires multi-ticker finTs data with MultiIndex (Ticker, Date)"
            )
        if tuple(df.index.names) != ("Ticker", "Date"):
            raise ValueError(
                f"Expected index names ('Ticker', 'Date'), got {tuple(df.index.names)!r}"
            )

        use_live = live
        if self._panel_columns is not None:
            feat_cols = list(self._panel_columns)
        else:
            feat_cols = list(
                indicators.STRATEGY_FEATURES_LIVE
                if use_live
                else indicators.STRATEGY_FEATURES
            )
        missing = [c for c in feat_cols if c not in df.columns]
        if missing:
            raise KeyError(f"Dataframe missing feature columns: {missing}")

        raw_rows: List[pd.Series] = []
        tickers_for_row: List[str] = []
        for t in self._ts.ticker_list:
            key = (t, dt)
            if key not in df.index:
                continue
            row = df.loc[key, feat_cols]
            if isinstance(row, pd.DataFrame):
                continue
            raw_rows.append(row)
            tickers_for_row.append(t)

        if not raw_rows:
            raise ValueError(
                f"No feature rows for date {dt!s} (check ticker_list and index)"
            )

        if pasteurize:
            block = pd.DataFrame([r.astype(float) for r in raw_rows], columns=feat_cols)
            means = block.mean(axis=0, skipna=True)
            block = block.fillna(means)
            rows = [jnp.asarray(block.iloc[i].to_numpy(dtype=float), dtype=jnp.float32) for i in range(len(block))]
            tickers_out = tickers_for_row
        else:
            rows = []
            tickers_out = []
            for t, row in zip(tickers_for_row, raw_rows, strict=True):
                if row.isna().any():
                    continue
                rows.append(
                    jnp.asarray(row.to_numpy(dtype=float), dtype=jnp.float32)
                )
                tickers_out.append(t)

        if not rows:
            raise ValueError(
                f"No complete feature rows for date {dt!s} (check ticker_list and NaNs)"
            )
        panel = jnp.stack(rows, axis=0)
        return panel, tickers_out

    def group_labels_at(
        self,
        date: Union[str, pd.Timestamp],
        tickers: Sequence[str],
        column: str,
    ) -> jnp.ndarray:
        """
        Read ``column`` from ``fin_ts.df`` at ``(ticker, panel_date)`` for each ticker,
        using :meth:`panel_date_for_execution` when ``signal_delay > 0``.

        Labels may be strings or ints; used with ``neutralization='group'``, or
        internally for ``'sector'`` / ``'industry'`` (``Sector`` / ``Industry`` columns).
        """
        dt = self.panel_date_for_execution(date)
        df = self._ts.df
        if not isinstance(column, str) or not column.strip():
            raise ValueError("group column must be a non-empty string")
        if not isinstance(df, pd.DataFrame) or column not in df.columns:
            raise KeyError(
                f"Column {column!r} not in fin_ts dataframe. "
                f"Common classification columns: {STANDARD_GROUP_COLUMNS!r}"
            )
        out: List[object] = []
        for t in tickers:
            key = (t, dt)
            if key not in df.index:
                raise KeyError(f"No row for ({t!r}, {dt})")
            v = df.loc[key, column]
            if isinstance(v, pd.Series):
                raise ValueError(f"Duplicate index rows for ({t!r}, {dt})")
            if pd.isna(v):
                raise ValueError(f"Missing group label for {t!r} at {dt}")
            out.append(v)
        return np.asarray(out)

    def tickers_at(self, date: Union[str, pd.Timestamp]) -> List[str]:
        """
        Tickers with finite OHLCV at the panel date used for ``date`` execution.
        """
        dt = self.panel_date_for_execution(date)
        df = self._ts.df
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("finTs dataframe is empty")
        if not isinstance(df.index, pd.MultiIndex):
            raise ValueError(
                "tickers_at requires multi-ticker finTs data with MultiIndex (Ticker, Date)"
            )
        needed = ("Open", "High", "Low", "Close", "Volume")
        miss = [c for c in needed if c not in df.columns]
        if miss:
            raise KeyError(f"Dataframe missing required OHLCV columns: {miss}")
        bundle = self._ts.get_or_build_context_ohlcv_tensor_bundle()
        if bundle is not None:
            try:
                pos = bundle.position_of(dt)
            except ValueError:
                return []
            row_ok = np.logical_and.reduce(
                [
                    np.isfinite(bundle.open[pos, :]),
                    np.isfinite(bundle.high[pos, :]),
                    np.isfinite(bundle.low[pos, :]),
                    np.isfinite(bundle.close[pos, :]),
                    np.isfinite(bundle.volume[pos, :]),
                ]
            )
            return [bundle.ticker_order[j] for j in range(len(bundle.ticker_order)) if bool(row_ok[j])]
        out: List[str] = []
        for t in self._ts.ticker_list:
            key = (t, dt)
            if key not in df.index:
                continue
            row = df.loc[key, list(needed)]
            if isinstance(row, pd.DataFrame):
                continue
            vals = row.to_numpy(dtype=float)
            if np.isfinite(vals).all():
                out.append(t)
        return out

    def _context_at_from_tensor_bundle(
        self,
        bundle: ContextOhlcvTensorBundle,
        execution_date: Union[str, pd.Timestamp],
        *,
        tickers: Sequence[str],
    ) -> AlphaContext:
        dt = self.panel_date_for_execution(execution_date)
        pos = bundle.position_of(dt)
        sl = slice(0, pos + 1)
        ticker_to_j = {t: j for j, t in enumerate(bundle.ticker_order)}
        try:
            cols = [ticker_to_j[str(t)] for t in tickers]
        except KeyError as exc:
            raise KeyError(f"ticker missing from panel tensor columns: {exc!s}") from exc

        def _take(arr: np.ndarray) -> jnp.ndarray:
            return jnp.asarray(arr[sl][:, cols], dtype=jnp.float32)

        return AlphaContext(
            open=_take(bundle.open),
            high=_take(bundle.high),
            low=_take(bundle.low),
            close=_take(bundle.close),
            volume=_take(bundle.volume),
            vwap=_take(bundle.vwap),
            trade_count=_take(bundle.trade_count),
            features={name: _take(arr) for name, arr in bundle.extras.items()},
        )

    def context_at(
        self,
        execution_date: Union[str, pd.Timestamp],
        *,
        tickers: Sequence[str],
    ) -> AlphaContext:
        """
        Build :class:`AlphaContext` with OHLCV history up to execution timestamp.
        """
        if not tickers:
            raise ValueError("tickers must be non-empty")
        bundle = self._ts.get_or_build_context_ohlcv_tensor_bundle()
        if bundle is not None:
            return self._context_at_from_tensor_bundle(bundle, execution_date, tickers=tickers)

        dt = self.panel_date_for_execution(execution_date)
        cal = self._ts.get_trading_calendar(mode="observed").sort_values()
        pos = int(cal.searchsorted(dt, side="left"))
        if pos >= len(cal) or cal[pos] != dt:
            raise ValueError(f"panel date {dt!s} is not on trading calendar")
        hist = cal[: pos + 1]
        if len(hist) == 0:
            raise ValueError("empty historical calendar for context")

        df = self._ts.df
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("finTs dataframe is empty")
        if not isinstance(df.index, pd.MultiIndex):
            raise ValueError("context_at requires MultiIndex (Ticker, Date) data")

        spec = {
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
            "vwap": "VWAP",
            "trade_count": "TradeCount",
        }
        optional = ("VWAP", "TradeCount")  # NaN when the provider does not report them
        extra_cols = list(getattr(self._ts, "fundamental_feature_columns", tuple()))
        for col in spec.values():
            if col not in df.columns and col not in optional:
                raise KeyError(f"Dataframe missing required column {col!r}")
        for col in extra_cols:
            if col not in df.columns:
                raise KeyError(f"Dataframe missing context feature column {col!r}")

        tensors: dict[str, List[np.ndarray]] = {k: [] for k in spec}
        extra_tensors: dict[str, List[np.ndarray]] = {col: [] for col in extra_cols}
        for t in tickers:
            if t not in df.index.get_level_values("Ticker"):
                raise KeyError(f"ticker {t!r} missing from panel index")
            sub = df.xs(t, level="Ticker").sort_index()
            block = sub.reindex(hist)
            for key, col in spec.items():
                tensors[key].append(
                    pd.to_numeric(block[col], errors="coerce").to_numpy(dtype=float)
                    if col in block.columns
                    else np.full(len(hist), np.nan)
                )
            for col in extra_cols:
                extra_tensors[col].append(
                    pd.to_numeric(block[col], errors="coerce").to_numpy(dtype=float)
                )

        out: dict[str, jnp.ndarray] = {}
        for key, cols in tensors.items():
            mat = np.column_stack(cols) if cols else np.empty((len(hist), 0), dtype=float)
            out[key] = jnp.asarray(mat, dtype=jnp.float32)
        extra_out: dict[str, jnp.ndarray] = {}
        for key, cols in extra_tensors.items():
            mat = np.column_stack(cols) if cols else np.empty((len(hist), 0), dtype=float)
            extra_out[key] = jnp.asarray(mat, dtype=jnp.float32)
        return AlphaContext(
            open=out["open"],
            high=out["high"],
            low=out["low"],
            close=out["close"],
            volume=out["volume"],
            vwap=out["vwap"],
            trade_count=out["trade_count"],
            features=extra_out,
        )

    def scores_at(
        self,
        execution_date: Union[str, pd.Timestamp],
        *,
        tickers: Sequence[str],
    ) -> jnp.ndarray:
        """
        Execute the context-based alpha and return cross-sectional raw scores.
        """
        ctx = self.context_at(execution_date, tickers=tickers)
        return self.scores_from_context(ctx)

    def scores_from_context(self, ctx: AlphaContext) -> jnp.ndarray:
        """Execute the alpha on an already materialized :class:`AlphaContext`."""
        # The context ends at the execution bar, so its last row is that bar's scores.
        return self._run_alpha(ctx)[-1, :]

    def scores(self, indicators: jnp.ndarray) -> jnp.ndarray:
        """Removed API; raises ``NotImplementedError`` directing callers to ``scores_at``."""
        raise NotImplementedError(
            "scores(indicators) was removed. Use context-based alpha authoring and "
            "call scores_at(execution_date=..., tickers=...)."
        )

    def _apply_ema_decay(
        self, raw: jnp.ndarray, tickers: Sequence[str], *, gap_steps: int = 1
    ) -> jnp.ndarray:
        d = self._decay
        if d <= 0.0:
            return raw
        if len(tickers) != int(raw.shape[0]):
            raise ValueError("tickers length must match number of rows in scores")
        out_list: List[float] = []
        raw_np = [float(x) for x in jnp.asarray(raw).reshape(-1)]
        g = max(1, int(gap_steps))
        d_eff = float(d) ** float(g)
        for name, rv in zip(tickers, raw_np, strict=True):
            prev = self._ema_prev.get(name)
            if prev is None:
                sm = rv
            else:
                sm = (1.0 - d_eff) * rv + d_eff * prev
            self._ema_prev[name] = sm
            out_list.append(sm)
        return jnp.asarray(out_list, dtype=jnp.float32)

    def _apply_linear_decay(
        self, raw: jnp.ndarray, tickers: Sequence[str], *, gap_steps: int = 1
    ) -> jnp.ndarray:
        """
        BRAIN linear decay: weights ``n, n-1, ...`` on the last ``k`` raw scores
        (oldest ``n-k+1``, newest ``n``).
        """
        nwin = self._decay_window
        if nwin <= 1:
            return raw
        if len(tickers) != int(raw.shape[0]):
            raise ValueError("tickers length must match number of rows in scores")
        raw_np = [float(x) for x in jnp.asarray(raw).reshape(-1)]
        out_list: List[float] = []
        g = max(1, int(gap_steps))
        for name, rv in zip(tickers, raw_np, strict=True):
            hist = self._linear_hist.setdefault(name, deque(maxlen=nwin))
            for _ in range(g):
                hist.append(rv)
            k = len(hist)
            vals = list(hist)
            weights = [nwin - k + 1 + i for i in range(k)]
            den = float(sum(weights))
            num = sum(v * w for v, w in zip(vals, weights, strict=True))
            out_list.append(num / den)
        return jnp.asarray(out_list, dtype=jnp.float32)

    @staticmethod
    def _scale_gross(s: jnp.ndarray, capital: jnp.ndarray) -> jnp.ndarray:
        cap = jnp.asarray(capital, dtype=s.dtype)
        return _jit_scale_gross(jnp.asarray(s, dtype=jnp.float32), cap)

    def _apply_max_weight_rescale(
        self, notionals: jnp.ndarray, capital: jnp.ndarray
    ) -> jnp.ndarray:
        m = self._max_single_weight
        if m is None:
            return notionals
        cap_f = float(jnp.asarray(capital))
        lim = jnp.array(float(m) * cap_f, dtype=notionals.dtype)
        return _jit_clip_rescale_gross(
            notionals, jnp.asarray(capital, dtype=notionals.dtype), lim
        )

    def process_raw_scores(
        self,
        raw_scores: Union[jnp.ndarray, np.ndarray, Sequence[float]],
        capital: Union[float, jnp.ndarray],
        *,
        tickers: Sequence[str],
        execution_date: Union[str, pd.Timestamp],
        group_ids: Optional[Union[jnp.ndarray, Sequence[object]]] = None,
    ) -> jnp.ndarray:
        """
        Apply the post-alpha pipeline to precomputed raw cross-sectional scores.

        This is the reusable seam for callers that already materialize an
        :class:`AlphaContext` (for example custom panel engines or research tools).
        """
        raw = jnp.asarray(raw_scores, dtype=jnp.float32)
        if raw.ndim == 2:
            raw = raw[-1, :]
        if raw.ndim != 1:
            raise ValueError(
                f"raw_scores must be a 1D cross-section (or 2D history), got shape {raw.shape}"
            )
        if int(raw.shape[0]) != len(tickers):
            raise ValueError("tickers length must match number of raw scores")

        if self._nan_policy == "strict":
            if not bool(jnp.all(jnp.isfinite(raw))):
                raise ValueError("non-finite raw scores with nan_policy='strict'")
        elif self._nan_policy == "zero_fill":
            raw = jnp.where(jnp.isfinite(raw), raw, 0.0)

        needs_ema = self._decay_mode == "ema" and self._decay > 0.0
        needs_linear = self._decay_mode == "linear" and self._decay_window > 1
        if needs_ema or needs_linear:
            gap_steps = 1
            if self._temporal_mode == "elapsed_trading_time":
                if execution_date is None:
                    raise ValueError(
                        "execution_date is required when temporal_mode='elapsed_trading_time'"
                    )
                exec_ts = normalize_bar_timestamp(execution_date, self._ts.bar_spec)
                if self._last_decay_timestamp is not None:
                    bars, _seconds = self._ts.trading_distance(
                        self._last_decay_timestamp, exec_ts, mode="canonical"
                    )
                    gap_steps = max(1, int(abs(bars)))
                self._last_decay_timestamp = exec_ts
            else:
                if execution_date is not None:
                    self._last_decay_timestamp = normalize_bar_timestamp(
                        execution_date, self._ts.bar_spec
                    )
            if self._decay_mode == "ema":
                s = self._apply_ema_decay(raw, tickers, gap_steps=gap_steps)
            else:
                s = self._apply_linear_decay(raw, tickers, gap_steps=gap_steps)
        else:
            s = raw

        if self._truncation > 0.0:
            s = self._cs_ops.winsorize(s, self._truncation)

        if self._neutralization == "market":
            s = self._cs_ops.neutralize_market(s)
        elif self._neutralization in ("group", "sector", "industry"):
            if self._neutralization == "group":
                if group_ids is None:
                    raise ValueError("group_ids is required when neutralization='group'")
                gid = np.asarray(group_ids)
            else:
                col = "Sector" if self._neutralization == "sector" else "Industry"
                gid = np.asarray(self.group_labels_at(execution_date, tickers, col))
            if gid.shape[0] != s.shape[0]:
                raise ValueError("group_ids must have same length as scores")
            s = self._cs_ops.neutralize_groups(s, gid)
        # else: none

        cap = jnp.asarray(capital, dtype=s.dtype)
        notionals = self._scale_gross(s, cap)
        return self._apply_max_weight_rescale(notionals, cap)

    def pass_(
        self,
        daily_indicators: Optional[jnp.ndarray],
        capital: Union[float, jnp.ndarray],
        *,
        tickers: Optional[Sequence[str]] = None,
        group_ids: Optional[Union[jnp.ndarray, Sequence[object]]] = None,
        execution_date: Optional[Union[str, pd.Timestamp]] = None,
    ) -> jnp.ndarray:
        """
        Run the pipeline and return dollar notionals whose gross sum equals ``capital``
        when dispersion is non-zero (after neutralization), unless caps zero everyone
        out.

        Args:
            daily_indicators: Legacy panel argument (must be ``None`` in context mode).
            capital: Target gross booksize.
            tickers: Ticker strings, same order as panel rows. **Required** if
                temporal decay is enabled, and for context-based alpha execution.
            group_ids: Same length as rows; required only if
                ``neutralization == 'group'`` (ignored for ``'sector'`` / ``'industry'``).
        """
        if daily_indicators is not None:
            raise ValueError(
                "pass_(daily_indicators=...) was removed. Pass None and provide "
                "execution_date + tickers for context-based alpha execution."
            )
        if tickers is None:
            raise ValueError("tickers is required for context-based alpha execution")
        if execution_date is None:
            raise ValueError("execution_date is required for context-based alpha execution")
        raw = self.scores_at(execution_date, tickers=tickers)
        return self.process_raw_scores(
            raw,
            capital,
            tickers=tickers,
            execution_date=execution_date,
            group_ids=group_ids,
        )

    def panel_context(self) -> AlphaContext:
        """:class:`AlphaContext` over the whole panel calendar (one row per bar)."""
        bundle = self._ts.get_or_build_context_ohlcv_tensor_bundle()
        if bundle is None:
            raise ValueError("finTs panel must be a non-empty (Ticker, Date) MultiIndex frame")
        return AlphaContext(
            open=bundle.open,
            high=bundle.high,
            low=bundle.low,
            close=bundle.close,
            volume=bundle.volume,
            vwap=bundle.vwap,
            trade_count=bundle.trade_count,
            features=dict(bundle.extras),
        )

    def group_codes(self, column: str) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
        """
        Labels of ``column`` per execution bar, as read on each bar's signal bar (``signal_delay``
        rows earlier), shaped like :meth:`weights`: ``(codes, known, labels)`` where ``codes``
        are dense ints into ``labels`` and ``known`` is False where the label is missing.
        """
        df = self._ts.df
        if column not in df.columns:
            raise KeyError(
                f"Column {column!r} not in fin_ts dataframe. "
                f"Common classification columns: {STANDARD_GROUP_COLUMNS!r}"
            )
        bundle = self._ts.get_or_build_context_ohlcv_tensor_bundle()
        if bundle is None:
            raise ValueError("finTs panel must be a non-empty (Ticker, Date) MultiIndex frame")
        wide = df[column].unstack("Ticker").reindex(index=bundle.calendar, columns=list(bundle.ticker_order))
        known = wide.notna().to_numpy()
        uniq, inv = np.unique(wide.where(wide.notna(), "").astype(str).to_numpy(), return_inverse=True)
        codes = inv.reshape(known.shape).astype(np.int32)
        src, has_src = self._signal_rows(len(bundle.calendar))
        return codes[src], known[src] & has_src[:, None], tuple(str(u) for u in uniq)

    def _signal_rows(self, t_len: int) -> Tuple[np.ndarray, np.ndarray]:
        """Signal-bar row for each execution row (``t - signal_delay``) and whether it exists."""
        d = self._signal_delay
        if d > 0 and self._ts.trading_axis_mode != "observed":
            raise ValueError("signal_delay requires the observed trading axis")
        rows = np.arange(t_len) - d
        has_src = rows >= 0
        return np.where(has_src, rows, 0), has_src

    def weights(self, *, group_column: Optional[str] = None) -> SignalPanel:
        """
        Run the alpha **once** over the whole panel and the post-alpha pipeline over
        every bar: returns gross-1 target weights per execution bar.

        Bar ``t`` uses the alpha's row ``t - signal_delay`` and trades the names with
        finite OHLCV on that row. ``group_column`` names the label column for
        ``neutralization='group'``.
        """
        ctx = self.panel_context()
        bundle = self._ts.get_or_build_context_ohlcv_tensor_bundle()
        assert bundle is not None
        cal = bundle.calendar
        tickers = bundle.ticker_order
        raw = jnp.asarray(self._run_alpha(ctx))
        finite = np.logical_and.reduce(
            [np.isfinite(a) for a in (bundle.open, bundle.high, bundle.low, bundle.close, bundle.volume)]
        )

        t_len, n = finite.shape
        src, has_src = self._signal_rows(t_len)
        raw_exec = np.where(has_src[:, None], np.asarray(raw)[src], np.nan).astype(np.float32)
        tradable = finite[src] & has_src[:, None]

        codes = np.zeros((t_len, n), dtype=np.int32)
        num_groups = 1
        if self._neutralization in ("group", "sector", "industry"):
            col = {"sector": "Sector", "industry": "Industry"}.get(self._neutralization, group_column)
            if not col:
                raise ValueError("group_column is required when neutralization='group'")
            codes, known, labels = self.group_codes(col)
            num_groups = max(len(labels), 1)
            missing = tradable & ~known
            if missing.any():
                t, j = map(int, np.argwhere(missing)[0])
                raise ValueError(f"Missing group label for {tickers[j]!r} at {cal[src[t]]}")

        if self._nan_policy == "strict":
            bad = tradable & ~np.isfinite(raw_exec)
            if bad.any():
                t = int(np.argwhere(bad)[0][0])
                raise ValueError(
                    f"non-finite raw scores with nan_policy='strict' at {cal[t]}"
                )
        else:
            raw_exec = np.where(np.isfinite(raw_exec), raw_exec, 0.0).astype(np.float32)

        rebalance = tradable.any(axis=1)
        gaps = self._decay_gaps(cal, rebalance)
        mw = float(self._max_single_weight) if self._max_single_weight is not None else 0.0
        w = _post_alpha_pipeline(
            jnp.asarray(raw_exec),
            jnp.asarray(tradable),
            jnp.asarray(gaps),
            jnp.asarray(codes),
            jnp.float32(self._decay),
            jnp.float32(mw),
            decay_mode=self._decay_mode,
            decay_window=self._decay_window,
            truncation=self._truncation,
            neutralization=self._neutralization,
            num_groups=num_groups,
        )
        return SignalPanel(
            dates=cal,
            tickers=tuple(tickers),
            weights=np.asarray(w, dtype=float),
            tradable=tradable,
            rebalance=rebalance,
        )

    def _run_alpha(self, ctx: AlphaContext) -> jnp.ndarray:
        try:
            raw: Any = self._algorithm(ctx)
        except TypeError as exc:
            raise TypeError(
                "alpha callable must accept a single AlphaContext argument: "
                "def alpha(ctx) -> scores"
            ) from exc
        panel = jnp.asarray(raw.data if isinstance(raw, AlphaSeries) else raw, dtype=jnp.float32)
        if panel.shape != ctx.close.shape:
            raise ValueError(
                f"alpha must return a (time, n_tickers) panel shaped {ctx.close.shape}, got "
                f"{panel.shape}; see api/alpha_dsl_reference.md (alphas keep the full history)"
            )
        return panel

    def _decay_gaps(self, cal: pd.DatetimeIndex, rebalance: np.ndarray) -> np.ndarray:
        """Bars since the previous rebalance, for decay (1 unless ``elapsed_trading_time``)."""
        gaps = np.ones(len(cal), dtype=np.int32)
        if self._temporal_mode != "elapsed_trading_time":
            return gaps
        last: Optional[pd.Timestamp] = None
        for t in np.flatnonzero(rebalance):
            ts = normalize_bar_timestamp(cal[t], self._ts.bar_spec)
            if last is not None:
                bars, _ = self._ts.trading_distance(last, ts, mode="canonical")
                gaps[t] = max(1, int(abs(bars)))
            last = ts
        return gaps

