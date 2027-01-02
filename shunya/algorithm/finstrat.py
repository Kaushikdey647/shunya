"""FinStrat: BRAIN-style alpha pipeline (decay, truncate, neutralize, scale) on FinTs panels."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from pydantic import ConfigDict

from ..time.types import to_session_date
from ..enums import DecayMode, ExecutionMode, Exposure, NanPolicy, Neutralization, TemporalMode, TradingAxisMode
from ..data.fints import ContextOhlcvTensorBundle, FinTs
from ..data.panel_tensors import require_group_labels
from . import cross_section
from .alpha_context import AlphaContext, AlphaSeries

STANDARD_GROUP_COLUMNS: tuple[str, ...] = ("Sector", "Industry")


@dataclass(frozen=True)
class SignalPanel:
    """
    Output of :meth:`FinStrat.weights`: one row per execution bar of the panel calendar.

    ``weights`` rows sum to gross 1 on rebalance bars, or less with ``exposure='signal'`` (0 for names outside the bar's
    universe and on non-rebalance bars). ``tradable[t]`` is the universe used at bar
    ``t`` (finite OHLCV on its signal bar); ``rebalance[t]`` is False where no name was
    tradable (warm-up rows before ``signal_delay``, empty universes).
    """

    dates: pd.DatetimeIndex
    tickers: tuple[str, ...]
    weights: np.ndarray
    tradable: np.ndarray
    rebalance: np.ndarray


@partial(
    jax.jit,
    static_argnames=("decay_mode", "decay_window", "truncation", "neutralization", "num_groups", "long_only", "exposure"),
)
def _post_alpha_pipeline(  # noqa: PLR0913 — jitted panel pipeline; decay/max_weight traced
    raw: jnp.ndarray,
    active: jnp.ndarray,
    gaps: jnp.ndarray,
    codes: jnp.ndarray,
    decay: jnp.ndarray,
    max_weight: jnp.ndarray,
    *,
    decay_mode: DecayMode,
    decay_window: int,
    truncation: float,
    neutralization: Neutralization,
    num_groups: int,
    long_only: bool,
    exposure: Exposure,
) -> jnp.ndarray:
    """
    Decay → truncate → neutralize → drop shorts (``long_only``) → gross-1 scaling → per-name cap
    over a ``(T, n)`` panel. ``exposure=signal`` only scales down to gross 1, and a cap leaves the rest in cash.

    ``active[t]`` marks the names traded at bar ``t``; decay state only advances there,
    as it did when the pipeline ran bar by bar. ``max_weight <= 0`` disables the cap.

    Compile-time keys (one XLA compile per distinct combination): ``decay_mode``, ``decay_window``,
    ``truncation``, ``neutralization`` (``StrEnum``, hashable), ``num_groups``, ``long_only`` and ``exposure``. ``decay`` and
    ``max_weight`` are traced, so sweeping them does not recompile.
    """
    n = raw.shape[1]

    if decay_mode is DecayMode.EMA:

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
    if neutralization is Neutralization.MARKET:
        s = jnp.where(active, cross_section.neutralize_market(s), nan)
    elif neutralization.is_grouped:
        s = jnp.where(active, cross_section.neutralize_group_codes(s, codes, num_groups), nan)
    if long_only:
        s = jnp.maximum(s, 0.0)  # NaN (inactive) stays NaN
    if exposure is Exposure.SIGNAL:
        w = jnp.where(jnp.isfinite(s), s, 0.0)
        w = w / jnp.maximum(jnp.sum(jnp.abs(w), axis=-1, keepdims=True), 1.0)
        w = jnp.where(max_weight > 0, jnp.clip(w, -max_weight, max_weight), w)
        return jnp.where(active, w, 0.0)
    w = cross_section.scale(s)
    clipped = jnp.clip(w, -max_weight, max_weight)
    g = jnp.sum(jnp.abs(clipped), axis=-1, keepdims=True)
    capped = jnp.where(g > 0, clipped / jnp.where(g > 0, g, 1.0), 0.0)
    w = jnp.where(max_weight > 0, capped, w)
    return jnp.where(active, w, 0.0)


@partial(jax.jit, static_argnames=("window",))
def _scale_to_volatility(w: jnp.ndarray, returns: jnp.ndarray, target: jnp.ndarray, *, window: int) -> jnp.ndarray:
    """Shrink each row so the portfolio's yearly volatility is at most ``target``.

    The estimate is what today's weights would have returned on each of the last ``window`` days. That equals
    ``w' C w`` with the sample covariance ``C`` of all names, so names that move together count as one big risk.
    Rows without ``window`` days of history hold nothing.
    """
    clean = jnp.where(jnp.isfinite(returns), returns, 0.0)

    def add(k, acc):
        total, squares = acc
        past = jnp.sum(w * jnp.roll(clean, k, axis=0), axis=-1)
        return total + past, squares + past**2

    zeros = jnp.zeros(w.shape[0], jnp.float32)
    total, squares = jax.lax.fori_loop(0, window, add, (zeros, zeros))
    variance = jnp.maximum(squares - total**2 / window, 0.0) / (window - 1)
    shrink = jnp.minimum(1.0, target / jnp.maximum(jnp.sqrt(variance * 252.0), 1e-6))
    # Row 0 has no return, so a full window ends at row ``window`` at the earliest.
    return jnp.where(jnp.arange(w.shape[0]) >= window, shrink, 0.0)[:, None] * w


@dataclass(frozen=True)
class FinStratParams:
    """Validated, immutable post-alpha settings of a :class:`FinStrat`.

    Also the HTTP schema for ``finstrat_config`` (Pydantic validates it through ``__post_init__``).

    - ``decay_mode`` / ``decay`` / ``decay_window``: ``ema`` with coefficient in ``[0, 1)``,
      or ``linear`` (BRAIN integer window ``>= 1``).
    - ``signal_delay``: lag in bars on the panel calendar (``1`` = prior bar).
    - ``nan_policy``: ``strict`` raises on non-finite raw scores; ``zero_fill`` gives
      those names no position that day, and the cross-section leaves them out.
    - ``neutralization``: ``market`` (demean), ``none``, ``sector`` / ``industry``, or ``group``
      (demean within the ``group_column`` passed to :meth:`FinStrat.weights`).
    - ``truncation``: symmetric winsor fraction in ``[0, 0.5)``.
    - ``max_single_weight``: optional per-name cap as a fraction of gross.
    - ``execution_mode``: ``open`` (full bar of T, fill at T+1's open) or ``close`` (pre-close bar of T, fill
      at T's close). The panel must be loaded in the same mode.
    - ``long_only``: ``True`` is buy only: negative scores are dropped after neutralization. ``False`` shorts
      them, in backtests and live. Deploying needs the setting spelled out.
    - ``target_volatility``: optional limit for the portfolio's yearly volatility (``0.15`` is 15%), from the joint
      movement of all held names over ``volatility_days``. Above it every position shrinks and the rest is cash.
    - ``exposure``: ``full`` rescales every day to gross 1. ``signal`` reads the scores as portfolio fractions: a
      gross below 1 leaves the rest in cash, a gross above 1 is scaled down to 1.
    """

    __pydantic_config__: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    decay_mode: DecayMode = DecayMode.EMA
    decay: float = 0.0
    decay_window: int = 1
    signal_delay: int = 0
    nan_policy: NanPolicy = NanPolicy.STRICT
    temporal_mode: TemporalMode = TemporalMode.BAR_STEP
    neutralization: Neutralization = Neutralization.MARKET
    truncation: float = 0.0
    max_single_weight: float | None = None
    execution_mode: ExecutionMode = ExecutionMode.OPEN
    long_only: bool = False
    exposure: Exposure = Exposure.FULL
    target_volatility: float | None = None
    volatility_days: int = 63

    def __post_init__(self) -> None:
        set_ = partial(object.__setattr__, self)
        set_("decay_mode", DecayMode(self.decay_mode))
        set_("nan_policy", NanPolicy(self.nan_policy))
        set_("temporal_mode", TemporalMode(self.temporal_mode))
        set_("neutralization", Neutralization(self.neutralization))
        set_("execution_mode", ExecutionMode(self.execution_mode))
        set_("exposure", Exposure(self.exposure))
        set_("volatility_days", int(self.volatility_days))
        if self.target_volatility is not None and not (0.0 < self.target_volatility <= 2.0):
            raise ValueError(f"target_volatility must be in (0, 2], got {self.target_volatility}")
        if self.volatility_days < 10:
            raise ValueError(f"volatility_days must be at least 10, got {self.volatility_days}")
        set_("decay", float(self.decay))
        set_("decay_window", int(self.decay_window))
        set_("signal_delay", int(self.signal_delay))
        set_("truncation", float(self.truncation))
        if self.decay_mode is DecayMode.EMA and not (0.0 <= self.decay < 1.0):
            raise ValueError(f"decay must be in [0, 1) for ema mode, got {self.decay}")
        if self.decay_mode is not DecayMode.EMA and self.decay_window < 1:
            raise ValueError(f"decay_window must be >= 1 for linear mode, got {self.decay_window}")
        if self.signal_delay < 0:
            raise ValueError(f"signal_delay must be non-negative, got {self.signal_delay}")
        if not (0.0 <= self.truncation < 0.5):
            raise ValueError(f"truncation must be in [0, 0.5), got {self.truncation}")
        if self.max_single_weight is not None and not (0.0 < self.max_single_weight <= 1.0):
            raise ValueError(f"max_single_weight must be in (0, 1], got {self.max_single_weight}")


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
        fin_ts: FinTs,
        algorithm: Callable[[AlphaContext], AlphaSeries | jnp.ndarray],
        params: FinStratParams = FinStratParams(),
        *,
        members: pd.DataFrame | None = None,
    ) -> None:
        """
        Args:
            fin_ts: Multi-ticker panel source.
            algorithm: ``f(ctx) -> (time, n_stocks)`` scores where ``ctx`` is the
                whole-panel :class:`~shunya.algorithm.alpha_context.AlphaContext`.
            params: Post-alpha settings (decay, delay, NaN policy, neutralization,
                truncation, per-name cap); see :class:`FinStratParams`.
            members: Universe that changes over time: a boolean frame of tickers by date, each row valid until the
                next one. Names outside it have no score and no position that day. Default: every name, always.
        """
        if not callable(algorithm):
            raise TypeError("algorithm must be callable and accept AlphaContext")
        if fin_ts.execution_mode is not params.execution_mode:
            raise ValueError(
                f"strategy execution_mode={params.execution_mode.value!r} needs a panel loaded in that mode, "
                f"got {fin_ts.execution_mode.value!r}"
            )
        self._ts = fin_ts
        self._algorithm = algorithm
        self.params = params
        self._members = members

    @property
    def fin_ts(self) -> FinTs:
        """Panel the strategy reads (and :class:`~shunya.algorithm.finbt.FinBT` simulates on)."""
        return self._ts

    def _bundle(self) -> ContextOhlcvTensorBundle:
        bundle = self._ts.get_or_build_context_ohlcv_tensor_bundle()
        if bundle is None:
            raise ValueError("FinTs panel must be a non-empty (Ticker, Date) MultiIndex frame")
        return bundle

    def _columns(self, tickers: Sequence[str] | None) -> list[int]:
        """Bundle columns for ``tickers`` in panel order (all columns when ``None``)."""
        order = self._bundle().ticker_order
        if tickers is None:
            return list(range(len(order)))
        wanted = set(tickers)
        return [j for j, t in enumerate(order) if t in wanted]

    def _member_rows(self, cols: list[int]) -> np.ndarray | None:
        """Universe per calendar row and selected column; ``None`` when it never changes."""
        if self._members is None:
            return None
        bundle = self._bundle()
        names = [bundle.ticker_order[j] for j in cols]
        known = self._members.reindex(columns=names, fill_value=False).astype(float)
        return known.reindex(bundle.calendar, method="ffill").fillna(0.0).to_numpy() > 0

    def panel_context(self, tickers: Sequence[str] | None = None) -> AlphaContext:
        """:class:`AlphaContext` over the whole panel calendar (one row per bar), optionally for a ticker subset."""
        bundle = self._bundle()
        cols = self._columns(tickers)
        if not cols:
            raise ValueError("no panel tickers selected")
        members = self._member_rows(cols)
        return AlphaContext(
            open=bundle.open[:, cols],
            high=bundle.high[:, cols],
            low=bundle.low[:, cols],
            close=bundle.close[:, cols],
            volume=bundle.volume[:, cols],
            vwap=bundle.vwap[:, cols],
            trade_count=bundle.trade_count[:, cols],
            raw_close=bundle.raw_close[:, cols],
            features={k: v[:, cols] for k, v in bundle.extras.items()},
            tickers=[bundle.ticker_order[j] for j in cols],
            members=None if members is None else jnp.asarray(members),
            dates=bundle.calendar,
        )

    def group_codes(self, column: str) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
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

    def _signal_rows(self, t_len: int) -> tuple[np.ndarray, np.ndarray]:
        """Signal-bar row for each execution row (``t - signal_delay``) and whether it exists."""
        d = self.params.signal_delay
        if d > 0 and self._ts.trading_axis_mode != TradingAxisMode.OBSERVED:
            raise ValueError("signal_delay requires the observed trading axis")
        rows = np.arange(t_len) - d
        has_src = rows >= 0
        return np.where(has_src, rows, 0), has_src

    def weights(
        self,
        *,
        group_column: str | None = None,
        tickers: Sequence[str] | None = None,
    ) -> SignalPanel:
        """
        Run the alpha **once** over the whole panel and the post-alpha pipeline over
        every bar: returns target weights per execution bar (gross 1, or less with ``exposure='signal'``).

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
        if self.params.neutralization.is_grouped:
            col = {Neutralization.SECTOR: "Sector", Neutralization.INDUSTRY: "Industry"}.get(
                self.params.neutralization, group_column
            )
            if not col:
                raise ValueError("group_column is required when neutralization='group'")
            codes, known, labels = self.group_codes(col)
            codes, known = codes[:, cols], known[:, cols]
            num_groups = max(len(labels), 1)
            require_group_labels(tradable & ~known, tickers, cal[src])

        # A zero is a real score (the lowest ``cs.rank``), so names without one leave the cross-section instead.
        members = self._member_rows(cols)
        eligible = tradable if members is None else tradable & members[src]
        scored = eligible & np.isfinite(raw_exec)
        if self.params.nan_policy is NanPolicy.STRICT:
            bad = eligible & ~scored
            if bad.any():
                t = int(np.argwhere(bad)[0][0])
                raise ValueError(
                    f"non-finite raw scores with nan_policy='strict' at {cal[t]}"
                )
        else:
            raw_exec = np.where(np.isfinite(raw_exec), raw_exec, 0.0).astype(np.float32)

        rebalance = tradable.any(axis=1)
        gaps = self._decay_gaps(cal, rebalance)
        mw = float(self.params.max_single_weight) if self.params.max_single_weight is not None else 0.0
        w = _post_alpha_pipeline(
            jnp.asarray(raw_exec),
            jnp.asarray(scored),
            jnp.asarray(gaps),
            jnp.asarray(codes),
            jnp.float32(self.params.decay),
            jnp.float32(mw),
            decay_mode=self.params.decay_mode,
            decay_window=self.params.decay_window,
            truncation=self.params.truncation,
            neutralization=self.params.neutralization,
            num_groups=num_groups,
            long_only=self.params.long_only,
            exposure=self.params.exposure,
        )
        if self.params.target_volatility is not None:
            close = bundle.close[:, cols]
            returns = jnp.asarray(close[1:] / close[:-1] - 1.0, dtype=jnp.float32)
            w = _scale_to_volatility(
                w,
                jnp.concatenate([jnp.full((1, n), jnp.nan, jnp.float32), returns]),
                jnp.float32(self.params.target_volatility),
                window=self.params.volatility_days,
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
                f"{panel.shape}; return the full history, not only the last row"
            )
        return panel

    def _decay_gaps(self, cal: pd.DatetimeIndex, rebalance: np.ndarray) -> np.ndarray:
        """Bars since the previous rebalance, for decay (1 unless ``elapsed_trading_time``)."""
        gaps = np.ones(len(cal), dtype=np.int32)
        if self.params.temporal_mode is not TemporalMode.ELAPSED_TRADING_TIME:
            return gaps
        last: pd.Timestamp | None = None
        for t in np.flatnonzero(rebalance):
            ts = to_session_date(cal[t])
            if last is not None:
                bars, _ = self._ts.trading_distance(last, ts, mode=TradingAxisMode.CANONICAL)
                gaps[t] = max(1, int(abs(bars)))
            last = ts
        return gaps

