"""FinStrat: BRAIN-style alpha pipeline (decay, truncate, neutralize, scale) on finTs panels."""

from __future__ import annotations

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
from . import cross_section
from .alpha_context import AlphaContext, AlphaSeries

Neutralization = Literal["none", "market", "group", "sector", "industry"]
DecayMode = Literal["ema", "linear"]
NanPolicy = Literal["strict", "zero_fill"]
TemporalMode = Literal["bar_step", "elapsed_trading_time"]
STANDARD_GROUP_COLUMNS: Tuple[str, ...] = ("Sector", "Industry")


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
    and gross-1 scaling, over the whole panel at once (:meth:`weights`).

    Typical BRAIN order: decay (smooth alpha through time) → truncate tails →
    neutralize → scale gross. The alpha runs once on a full-panel
    :class:`~shunya.algorithm.alpha_context.AlphaContext`; the rest is one jitted function.
    The strategy holds no per-run state, so one instance can serve any number of runs.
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
    ) -> None:
        """
        Args:
            fin_ts: Multi-ticker panel source.
            algorithm: ``f(ctx) -> (time, n_stocks)`` scores where ``ctx`` is the
                whole-panel :class:`~shunya.algorithm.alpha_context.AlphaContext`.
            decay_mode: ``\"ema\"`` or ``\"linear`` (BRAIN integer window).
            decay: EMA coefficient in ``[0, 1)`` when ``decay_mode=\"ema\"``.
            decay_window: BRAIN linear window ``n \\ge 1`` when ``decay_mode=\"linear\"``.
            signal_delay: Signal lag in **bars** on the panel calendar (``1`` = prior bar;
                for daily panels, typically the prior trading day).
            nan_policy: ``strict`` or ``zero_fill`` for non-finite raw scores.
            neutralization: ``\"market\"`` (cross-sectional demean), ``\"none\"``,
                ``\"sector\"`` / ``\"industry\"`` (demean within ``Sector`` / ``Industry``),
                or ``\"group\"`` (demean within the ``group_column`` passed to :meth:`weights`).
            truncation: Symmetric winsor fraction in ``[0, 0.5)``.
            max_single_weight: Optional per-name gross cap as fraction of gross.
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

    def _bundle(self) -> ContextOhlcvTensorBundle:
        bundle = self._ts.get_or_build_context_ohlcv_tensor_bundle()
        if bundle is None:
            raise ValueError("finTs panel must be a non-empty (Ticker, Date) MultiIndex frame")
        return bundle

    def _columns(self, tickers: Optional[Sequence[str]]) -> List[int]:
        """Bundle columns for ``tickers`` in panel order (all columns when ``None``)."""
        order = self._bundle().ticker_order
        if tickers is None:
            return list(range(len(order)))
        wanted = set(tickers)
        return [j for j, t in enumerate(order) if t in wanted]

    def panel_context(self, tickers: Optional[Sequence[str]] = None) -> AlphaContext:
        """:class:`AlphaContext` over the whole panel calendar (one row per bar), optionally for a ticker subset."""
        bundle = self._bundle()
        cols = self._columns(tickers)
        if not cols:
            raise ValueError("no panel tickers selected")
        return AlphaContext(
            open=bundle.open[:, cols],
            high=bundle.high[:, cols],
            low=bundle.low[:, cols],
            close=bundle.close[:, cols],
            volume=bundle.volume[:, cols],
            vwap=bundle.vwap[:, cols],
            trade_count=bundle.trade_count[:, cols],
            features={k: v[:, cols] for k, v in bundle.extras.items()},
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
        bundle = self._bundle()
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

    def weights(
        self,
        *,
        group_column: Optional[str] = None,
        tickers: Optional[Sequence[str]] = None,
    ) -> SignalPanel:
        """
        Run the alpha **once** over the whole panel and the post-alpha pipeline over
        every bar: returns gross-1 target weights per execution bar.

        Bar ``t`` uses the alpha's row ``t - signal_delay`` and trades the names with
        finite OHLCV on that row. ``group_column`` names the label column for
        ``neutralization='group'``. ``tickers`` restricts the universe (the alpha and every
        cross-section see only those columns), e.g. one live sleeve on a shared panel.
        """
        ctx = self.panel_context(tickers)
        bundle = self._bundle()
        cal = bundle.calendar
        cols = self._columns(tickers)
        tickers = tuple(bundle.ticker_order[j] for j in cols)
        raw = jnp.asarray(self._run_alpha(ctx))
        finite = np.logical_and.reduce(
            [np.isfinite(a[:, cols]) for a in (bundle.open, bundle.high, bundle.low, bundle.close, bundle.volume)]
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
            codes, known = codes[:, cols], known[:, cols]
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

