"""Turn an :class:`~shunya.algorithm.alpha_context.AlphaContext` into training arrays without looking ahead."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from shunya.algorithm import cross_section
from shunya.algorithm.alpha_context import AlphaContext, AlphaSeries

Features = Mapping[str, Callable[[AlphaContext], Any]]
SCALINGS = ("rank", "zscore", "none")
_RISK_DAYS = 252


@dataclass(frozen=True)
class Dataset:
    """Arrays of one panel; rows are sessions, columns are stocks.

    ``target[t]`` is what a position decided after the close of ``t`` earns: from the next open to the open ``horizon``
    sessions later. ``daily[t]`` is the same for one session. ``known[t]`` marks stocks that can be bought on ``t``.
    ``risk`` is set for neutral models: what :func:`neutralize` takes out; ``target`` then is the rest of the return rank.
    """

    dates: pd.DatetimeIndex
    names: tuple[str, ...]
    x: np.ndarray
    known: np.ndarray
    target: np.ndarray
    daily: np.ndarray
    horizon: int
    coverage: dict[str, float]
    risk: np.ndarray | None = None


def _array(x: Any) -> np.ndarray:
    return np.asarray(x.data if isinstance(x, AlphaSeries) else x, dtype=np.float32)


def forward_return(open_: np.ndarray, close: np.ndarray, horizon: int) -> np.ndarray:
    """Return from the open of ``t + 1`` to the open of ``t + 1 + horizon``; NaN when it is not over yet.

    A stock that stops trading on the way is sold at its last close. Leaving it out would drop the worst losers.
    """
    rows = len(open_)
    out = np.full(open_.shape, np.nan, dtype=np.float32)
    if rows <= horizon + 1:
        return out
    last_close = pd.DataFrame(close).ffill().to_numpy(dtype=np.float32)
    entry = open_[1 : rows - horizon]
    exit_ = open_[1 + horizon :]
    exit_ = np.where(np.isfinite(exit_), exit_, last_close[1 + horizon :])
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = exit_ / entry - 1.0
    out[: rows - horizon - 1] = np.where(np.isfinite(gain), gain, np.nan)
    return out


def risk_factors(close: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Per stock and day: 1, beta rank, volatility rank and its square, from the last year; NaN without enough history."""
    past = pd.DataFrame(close).pct_change(fill_method=None)
    market = past.where(known).mean(axis=1)
    window = past.rolling(_RISK_DAYS, min_periods=_RISK_DAYS // 2)
    covariance = past.mul(market, axis=0).rolling(_RISK_DAYS, min_periods=_RISK_DAYS // 2).mean().sub(
        window.mean().mul(market.rolling(_RISK_DAYS, min_periods=_RISK_DAYS // 2).mean(), axis=0)
    )  # fmt: skip
    beta = covariance.where(known).rank(axis=1, pct=True)  # the market's variance is the same for every stock
    volatility = window.std().where(known).rank(axis=1, pct=True)
    beta, volatility = beta.to_numpy(dtype=np.float64), volatility.to_numpy(dtype=np.float64)
    return np.stack([np.where(known, 1.0, np.nan), beta, volatility, volatility**2], axis=-1)


def neutralize(x: np.ndarray, risk: np.ndarray) -> np.ndarray:
    """What is left of each day's ranks of ``x`` after removing what beta and volatility explain."""
    ok = np.isfinite(x) & np.isfinite(risk).all(axis=-1)
    ranks = pd.DataFrame(np.where(ok, x, np.nan)).rank(axis=1, pct=True).fillna(0.0).to_numpy(dtype=np.float64)
    a = np.where(ok[..., None], risk, 0.0)
    fit = np.linalg.pinv(a.transpose(0, 2, 1) @ a, hermitian=True) @ (a.transpose(0, 2, 1) @ ranks[..., None])
    return np.where(ok, ranks - (a @ fit)[..., 0], np.nan).astype(np.float32)


def _scaled(x: np.ndarray, known: np.ndarray, scaling: str) -> np.ndarray:
    """Comparable across days; missing values become 0, the middle."""
    x = np.where(known, x, np.nan)
    if scaling == "rank":
        out = np.asarray(cross_section.rank(x)) * 2.0 - 1.0
    elif scaling == "zscore":
        out = np.clip(np.asarray(cross_section.zscore(x)), -5.0, 5.0)
    else:
        out = np.clip(x, -1e4, 1e4)
    return np.where(np.isfinite(x), out, 0.0).astype(np.float32)


def _causal(name: str, compute: Callable[[AlphaContext], Any], ctx: AlphaContext, past: AlphaContext) -> np.ndarray:
    """One feature, recomputed without the last third of the panel: its earlier rows must not change."""
    values = _array(compute(ctx))
    if values.shape != ctx.close.shape:
        raise ValueError(f"feature {name!r} must have shape {ctx.close.shape}, got {values.shape}")
    cut = past.close.shape[0]
    if not np.allclose(_array(compute(past)), values[:cut], rtol=1e-3, atol=1e-5, equal_nan=True):
        raise ValueError(f"feature {name!r} uses future data: its past values change when later days are removed")
    return values


def build_dataset(features: Features, ctx: AlphaContext, *, horizon: int, scaling: str, neutral: bool = False) -> Dataset:
    """Compute, check and scale the features, and the returns they should predict."""
    if ctx.dates is None:
        raise ValueError("training needs a context with dates")
    if not features:
        raise ValueError("a model needs at least one feature")
    open_, close = _array(ctx.open), _array(ctx.close)
    known = np.isfinite(close)
    if ctx.members is not None:
        known &= np.asarray(ctx.members)
    target, risk = forward_return(open_, close, horizon), None
    if neutral:
        risk = risk_factors(close, known)
        known &= np.isfinite(risk).all(axis=-1)
        target = neutralize(np.where(known, target, np.nan), risk)
    # One feature at a time and half precision: a panel of 2000 stocks and 25 features would not fit otherwise.
    x = np.empty((*known.shape, len(features)), dtype=np.float16)
    found, coverage = np.zeros_like(known), {}
    past = ctx.until(len(known) * 2 // 3)
    for j, (name, compute) in enumerate(features.items()):
        raw = _causal(name, compute, ctx, past)
        x[..., j] = _scaled(raw, known, scaling)
        found |= np.isfinite(raw)
        coverage[name] = float(np.isfinite(raw[known]).mean()) if known.any() else 0.0
    return Dataset(
        dates=ctx.dates,
        names=tuple(features),
        x=x,
        known=known & found,  # a stock with no feature at all cannot be scored
        target=target,
        daily=forward_return(open_, close, 1),
        horizon=horizon,
        coverage=coverage,
        risk=risk,
    )


@dataclass(frozen=True)
class Fold:
    """Row ranges of one walk-forward step, as ``[start, stop)``. Gaps keep overlapping returns out."""

    train: tuple[int, int]
    valid: tuple[int, int]
    test: tuple[int, int]


def walk_forward(dates: pd.DatetimeIndex, first_test: str, *, gap: int, valid_days: int) -> list[Fold]:
    """One fold per calendar year from ``first_test``: train on everything before, validate on the latest part of it.

    ``gap`` is the number of sessions a return needs to be complete, so no label reaches into the next range.
    """
    begin = int(dates.searchsorted(pd.Timestamp(first_test)))
    if begin >= len(dates):
        raise ValueError(f"first_test={first_test} is after the last session {dates[-1].date()}")
    years = np.asarray(dates.year)
    starts = [begin, *(t for t in range(begin + 1, len(dates)) if years[t] != years[t - 1])]
    folds = []
    for start, stop in zip(starts, [*starts[1:], len(dates)], strict=True):
        valid = (start - gap - valid_days, start - gap)
        train = (0, valid[0] - gap)
        if train[1] < valid_days:
            raise ValueError(f"only {max(train[1], 0)} sessions to train on before {dates[start].date()}; move first_test later")
        folds.append(Fold(train, valid, (start, stop)))
    return folds
