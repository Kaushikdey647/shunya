"""AlphaContext, AlphaSeries, and operator namespaces for declarative JAX alphas."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from collections.abc import Mapping, Sequence

import jax.numpy as jnp

import pandas as pd

from . import cross_section, time_series

from ..data.fundamentals import (
    FUNDAMENTAL_FIELDS,
    resolve_fundamental_feature_alias,
)


def _as_2d_float32(x: Any, *, name: str) -> jnp.ndarray:
    arr = jnp.asarray(x, dtype=jnp.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array shaped (time, n_tickers), got {arr.shape}")
    return arr


def _coerce_series_data(x: Any) -> jnp.ndarray:
    if isinstance(x, AlphaSeries):
        return x.data
    return jnp.asarray(x, dtype=jnp.float32)


@dataclass(frozen=True)
class AlphaSeries:
    """
    Lightweight wrapper for per-ticker history tensors.

    Shape is always ``(time, n_tickers)`` and every operator keeps the full history:
    an alpha is evaluated once over the whole panel, and row ``t`` is bar ``t``'s value.
    There is deliberately no "latest row" accessor: the last row of a panel is the
    last bar of the backtest, so reading it from inside an alpha is a lookahead.
    """

    data: jnp.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "data", _as_2d_float32(self.data, name="AlphaSeries.data"))

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the underlying ``(time, n_tickers)`` tensor."""
        return tuple(self.data.shape)

    def _binary(self, other: Any, op: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]) -> AlphaSeries:
        return AlphaSeries(op(self.data, _coerce_series_data(other)))

    def _rbinary(self, other: Any, op: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]) -> AlphaSeries:
        return AlphaSeries(op(_coerce_series_data(other), self.data))

    def __add__(self, other: Any) -> AlphaSeries:
        return self._binary(other, jnp.add)

    def __radd__(self, other: Any) -> AlphaSeries:
        return self._rbinary(other, jnp.add)

    def __sub__(self, other: Any) -> AlphaSeries:
        return self._binary(other, jnp.subtract)

    def __rsub__(self, other: Any) -> AlphaSeries:
        return self._rbinary(other, jnp.subtract)

    def __mul__(self, other: Any) -> AlphaSeries:
        return self._binary(other, jnp.multiply)

    def __rmul__(self, other: Any) -> AlphaSeries:
        return self._rbinary(other, jnp.multiply)

    def __truediv__(self, other: Any) -> AlphaSeries:
        return self._binary(other, jnp.divide)

    def __rtruediv__(self, other: Any) -> AlphaSeries:
        return self._rbinary(other, jnp.divide)

    def __pow__(self, other: Any) -> AlphaSeries:
        return self._binary(other, jnp.power)

    def __rpow__(self, other: Any) -> AlphaSeries:
        return self._rbinary(other, jnp.power)

    def __neg__(self) -> AlphaSeries:
        return AlphaSeries(-self.data)

    def __abs__(self) -> AlphaSeries:
        return AlphaSeries(jnp.abs(self.data))


class TimeSeriesOps:
    """Time-series operators over ``(time, n_tickers)`` history tensors."""

    @staticmethod
    def delay(x: AlphaSeries | jnp.ndarray, lag: int) -> AlphaSeries:
        """Lag history via :func:`~shunya.algorithm.time_series.tsdelay`."""
        return AlphaSeries(time_series.tsdelay(_coerce_series_data(x), lag))

    @staticmethod
    def delta(x: AlphaSeries | jnp.ndarray, lag: int) -> AlphaSeries:
        """Bar-over-bar change via :func:`~shunya.algorithm.time_series.tsdelta`."""
        return AlphaSeries(time_series.tsdelta(_coerce_series_data(x), lag))

    @staticmethod
    def sum(x: AlphaSeries | jnp.ndarray, window: int) -> AlphaSeries:
        """Rolling sum via :func:`~shunya.algorithm.time_series.tssum`."""
        return AlphaSeries(time_series.tssum(_coerce_series_data(x), window))

    @staticmethod
    def mean(x: AlphaSeries | jnp.ndarray, window: int) -> AlphaSeries:
        """Rolling mean via :func:`~shunya.algorithm.time_series.tsmean`."""
        return AlphaSeries(time_series.tsmean(_coerce_series_data(x), window))

    @staticmethod
    def std(x: AlphaSeries | jnp.ndarray, window: int) -> AlphaSeries:
        """Rolling std via :func:`~shunya.algorithm.time_series.tsstd`."""
        return AlphaSeries(time_series.tsstd(_coerce_series_data(x), window))

    @staticmethod
    def zscore(x: AlphaSeries | jnp.ndarray, window: int) -> AlphaSeries:
        """Rolling z-score via :func:`~shunya.algorithm.time_series.tszscore`."""
        return AlphaSeries(time_series.tszscore(_coerce_series_data(x), window))

    @staticmethod
    def rank(x: AlphaSeries | jnp.ndarray, window: int) -> AlphaSeries:
        """Rolling rank via :func:`~shunya.algorithm.time_series.tsrank`."""
        return AlphaSeries(time_series.tsrank(_coerce_series_data(x), window))

    @staticmethod
    def regression(
        y: AlphaSeries | jnp.ndarray,
        x: AlphaSeries | jnp.ndarray,
        window: int,
        lag: int = 0,
        retval: str = "b",
    ) -> AlphaSeries:
        """Rolling OLS via :func:`~shunya.algorithm.time_series.tsregression`."""
        return AlphaSeries(
            time_series.tsregression(
                _coerce_series_data(y),
                _coerce_series_data(x),
                window,
                lag=lag,
                retval=retval,
            )
        )

    @staticmethod
    def humpdecay(x: AlphaSeries | jnp.ndarray, hump: float) -> AlphaSeries:
        """Hump decay via :func:`~shunya.algorithm.time_series.humpdecay`."""
        return AlphaSeries(time_series.humpdecay(_coerce_series_data(x), hump))


class CrossSectionNamespace:
    """
    Cross-sectional operators (``ctx.cs``), applied to every row independently.

    Each op returns a ``(time, n_tickers)`` :class:`AlphaSeries` whose row ``t`` uses
    only row ``t`` of the input, so results compose with ``ctx.ts`` operators.
    With ``members`` (a boolean panel), names outside the universe of a day are NaN and do not count.
    """

    def __init__(self, members: jnp.ndarray | None = None) -> None:
        self._members = members

    def _rows(self, x: AlphaSeries | jnp.ndarray) -> jnp.ndarray:
        rows = _as_2d_float32(_coerce_series_data(x), name="cross-sectional input")
        return rows if self._members is None else jnp.where(self._members, rows, jnp.nan)

    def rank(self, x: AlphaSeries | jnp.ndarray) -> AlphaSeries:
        """Cross-sectional rank of each row."""
        return AlphaSeries(cross_section.rank(self._rows(x)))

    def zscore(self, x: AlphaSeries | jnp.ndarray) -> AlphaSeries:
        """Cross-sectional z-score of each row."""
        return AlphaSeries(cross_section.zscore(self._rows(x)))

    def scale(self, x: AlphaSeries | jnp.ndarray, *, target: float = 1.0) -> AlphaSeries:
        """Rescale each row to ``target`` gross."""
        return AlphaSeries(cross_section.scale(self._rows(x), target=target))

    def sign(self, x: AlphaSeries | jnp.ndarray) -> AlphaSeries:
        """Elementwise sign."""
        return AlphaSeries(cross_section.sign(self._rows(x)))

    def winsorize(self, x: AlphaSeries | jnp.ndarray, tail: float) -> AlphaSeries:
        """Winsorize the tails of each row."""
        return AlphaSeries(cross_section.winsorize(self._rows(x), tail))

    def neutralize_market(self, x: AlphaSeries | jnp.ndarray) -> AlphaSeries:
        """Demean each row."""
        return AlphaSeries(cross_section.neutralize_market(self._rows(x)))

    def neutralize_groups(
        self, x: AlphaSeries | jnp.ndarray, group_ids: jnp.ndarray
    ) -> AlphaSeries:
        """Group demean each row; ``group_ids`` is ``(time, n)`` or ``(n,)``."""
        return AlphaSeries(cross_section.neutralize_groups(self._rows(x), group_ids))


class FunNamespace:
    """
    Fundamental columns as attributes: ``ctx.fun.Revenue`` is equivalent to
    ``ctx.feature('Revenue')``.

    Field names from :data:`~shunya.data.fundamentals.FUNDAMENTAL_FIELDS` are installed as
    properties for editor completion; any other attached name (e.g. ``Revenue_Annual``) is resolved via
    ``__getattr__``.
    """

    __slots__ = ("_ctx",)

    def __init__(self, ctx: AlphaContext) -> None:
        object.__setattr__(self, "_ctx", ctx)

    def __getattr__(self, name: str) -> AlphaSeries:
        return self._ctx.feature(resolve_fundamental_feature_alias(name))

    def __dir__(self) -> list[str]:
        names: set[str] = set()
        for key in dir(type(self)):
            if not key.startswith("_"):
                names.add(key)
        names.update(self._ctx.feature_names)
        return sorted(names)


def _install_fun_namespace_properties() -> None:
    for fname in FUNDAMENTAL_FIELDS:
        if not fname.isidentifier():
            continue

        def _make_getter(field: str) -> property:
            def _get(self: FunNamespace) -> AlphaSeries:
                return self._ctx.feature(resolve_fundamental_feature_alias(field))

            return property(_get)

        setattr(FunNamespace, fname, _make_getter(fname))


_RESERVED_NAMES = frozenset(
    {"open", "high", "low", "close", "volume", "vwap", "trade_count", "raw_close", "ts", "cs", "fun"}
)


class AlphaContext:
    """
    User-facing alpha context.

    Exposes base fields as ``AlphaSeries`` and operator namespaces as ``ctx.ts`` and
    ``ctx.cs`` so alphas can stay declarative and JAX internals remain hidden.

    Base fields come from Alpaca SIP daily bars: ``open``/``high``/``low``/``close``/``vwap``
    are split- and dividend-adjusted prices, ``volume`` is consolidated volume adjusted for
    splits, ``trade_count`` is the raw number of trades. Sessions without a bar are NaN.
    ``raw_close`` is the unadjusted close: use it for price-level rules (e.g. ``ctx.raw_close > 5``).
    Adjusted levels are rescaled by *later* splits and dividends, so comparing them across names
    leaks the future; returns and ratios of adjusted prices are safe.

    Extra tensors from fundamentals (and similar) live in ``ctx.feature(name)`` and as
    attributes on ``ctx.fun`` (e.g. ``ctx.fun.Revenue``) for editor-friendly access.
    """

    def __init__(  # noqa: PLR0913 — OHLCV + optional feature tensors
        self,
        *,
        open: jnp.ndarray,
        high: jnp.ndarray,
        low: jnp.ndarray,
        close: jnp.ndarray,
        volume: jnp.ndarray,
        vwap: jnp.ndarray | None = None,
        trade_count: jnp.ndarray | None = None,
        raw_close: jnp.ndarray | None = None,
        features: Mapping[str, Any] | None = None,
        tickers: Sequence[str] | None = None,
        members: jnp.ndarray | None = None,
        dates: pd.DatetimeIndex | None = None,
    ) -> None:
        self.dates = dates
        self.members = members
        self.tickers = None if tickers is None else tuple(tickers)
        self.open = AlphaSeries(open)
        self.high = AlphaSeries(high)
        self.low = AlphaSeries(low)
        self.close = AlphaSeries(close)
        self.volume = AlphaSeries(volume)
        # Not every caller has VWAP / TradeCount (e.g. hand-built contexts): all-NaN, never a proxy.
        missing = jnp.full(self.close.shape, jnp.nan, dtype=jnp.float32)
        self.vwap = AlphaSeries(missing if vwap is None else vwap)
        self.trade_count = AlphaSeries(missing if trade_count is None else trade_count)
        self.raw_close = AlphaSeries(missing if raw_close is None else raw_close)
        raw_features = dict(features or {})
        overlap = sorted(set(raw_features).intersection(_RESERVED_NAMES))
        if overlap:
            raise ValueError(f"feature names collide with built-in AlphaContext fields: {overlap}")
        self.features = {str(name): AlphaSeries(value) for name, value in raw_features.items()}
        self.ts = TimeSeriesOps()
        self.cs = CrossSectionNamespace(members)
        self.fun = FunNamespace(self)

    def until(self, rows: int) -> AlphaContext:
        """The first ``rows`` bars only, as the panel looked back then."""
        base = ("open", "high", "low", "close", "volume", "vwap", "trade_count", "raw_close")
        return AlphaContext(
            **{name: getattr(self, name).data[:rows] for name in base},
            features={name: series.data[:rows] for name, series in self.features.items()},
            tickers=self.tickers,
            members=None if self.members is None else self.members[:rows],
            dates=None if self.dates is None else self.dates[:rows],
        )

    @property
    def n_tickers(self) -> int:
        """Number of tickers (width of OHLCV tensors)."""
        return int(self.close.shape[1])

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Names in the extra ``features`` map, in insertion order."""
        return tuple(self.features.keys())

    def column(self, ticker: str) -> int:
        """Column of ``ticker`` in every panel, for algorithms that treat named assets differently."""
        if self.tickers is None or ticker not in self.tickers:
            raise KeyError(f"ticker {ticker!r} is not in this panel")
        return self.tickers.index(ticker)

    def feature(self, name: str) -> AlphaSeries:
        """Resolve alias and return a named fundamental or custom feature tensor."""
        key = resolve_fundamental_feature_alias(str(name))
        if key not in self.features:
            raise KeyError(f"AlphaContext feature {name!r} is not available")
        return self.features[key]


_install_fun_namespace_properties()
