"""Corporate-action adjustment of raw daily bars (stored raw, adjusted at read time).

Each action gets a price and volume factor once, at ingest, from the raw close of the session
before its ex date (:func:`event_factors`). A bar on date ``d`` is then multiplied by the product
of the factors of every action with ``ex_date > d`` (:func:`adjust_bars`). The latest bar is never
scaled, so the last close stays the tradable price; this matches Alpaca's ``adjustment=all``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal
from collections.abc import Sequence

import numpy as np
import pandas as pd

AdjustmentMode = Literal["raw", "split", "all"]

# Share-count changes: prices scale by 1/r, volume by r.
SPLIT_TYPES = frozenset({"forward_split", "reverse_split", "stock_dividend"})
# Value paid out of the share: only prices scale.
DIVIDEND_TYPES = frozenset({"cash_dividend", "spin_off"})
# A split whose factor leaves the ex-date gap this much larger (log ratio) than no adjustment is wrong data.
_MISFIT = 0.3
_PRICE_COLUMNS = ("Open", "High", "Low", "Close", "VWAP", "FillClose", "FillHigh", "FillLow")


@dataclass(frozen=True)
class AdjustmentEvent:
    """Stored factors of one corporate action."""

    ex_date: date
    action_type: str
    price_factor: float
    volume_factor: float


def event_factors(  # noqa: PLR0913
    action_type: str,
    *,
    old_rate: float | None = None,
    new_rate: float | None = None,
    rate: float | None = None,
    prev_close: float | None = None,
    ex_open: float | None = None,
    spin_off_price: float | None = None,
) -> tuple[float, float] | None:
    """``(price_factor, volume_factor)`` for one action, or ``None`` when it has no price effect or is unknown.

    * splits: ``r = new_rate / old_rate`` (4-for-1: ``old=1, new=4``; 1-for-10 reverse: ``old=10, new=1``)
    * stock dividend: ``r = rate`` (Alpaca files shares held after per share held before: 10% is 1.1)
    * cash dividend: ``1 - rate / prev_close`` with the raw close of the session before the ex date
    * spin-off: ``1 - new_rate / old_rate * spin_off_price / prev_close`` (first open of the new security)

    Some records are wrong: spin-offs filed as reverse splits of 1 into less than 1 (UTX, 2020-04-03), stock
    dividends with a mistyped rate. An action is dropped when applying it widens the gap between ``prev_close``
    and ``ex_open`` instead of closing it. Spin-offs left without factors: see :func:`gap_factors`.
    """
    factors = _raw_factors(
        action_type, old_rate=old_rate, new_rate=new_rate, rate=rate, prev_close=prev_close, spin_off_price=spin_off_price
    )
    if factors is not None and prev_close and ex_open:
        gap = np.log(ex_open / prev_close)
        if abs(gap - np.log(factors[0])) > abs(gap) + _MISFIT:
            return None
    return factors


def is_unvalued_spin_off(action_type: str, old_rate: float | None, new_rate: float | None) -> bool:
    """Whether an action without factors is a spin-off, including those filed as a reverse split of 1 into less."""
    misfiled = action_type == "reverse_split" and old_rate == 1 and new_rate is not None and new_rate < 1
    return action_type == "spin_off" or misfiled


def gap_factors(prev_close: float | None, ex_open: float | None) -> tuple[float, float] | None:
    """Factors that treat the whole overnight drop as value paid out, for a spin-off of unknown price."""
    if not prev_close or not ex_open or ex_open >= prev_close:
        return None
    return float(ex_open) / float(prev_close), 1.0


def _raw_factors(  # noqa: PLR0913
    action_type: str,
    *,
    old_rate: float | None,
    new_rate: float | None,
    rate: float | None,
    prev_close: float | None,
    spin_off_price: float | None,
) -> tuple[float, float] | None:
    """Factors as filed, before the plausibility check."""
    if action_type in ("forward_split", "reverse_split"):
        if not old_rate or not new_rate or old_rate <= 0 or new_rate <= 0:
            return None
        r = float(new_rate) / float(old_rate)
        return 1.0 / r, r
    if action_type == "stock_dividend":
        if rate is None or rate <= 1:
            return None
        return 1.0 / float(rate), float(rate)
    if action_type == "cash_dividend":
        if rate is None or rate <= 0 or prev_close is None or not np.isfinite(prev_close) or prev_close <= rate:
            return None
        return 1.0 - float(rate) / float(prev_close), 1.0
    if action_type == "spin_off":
        if not old_rate or not new_rate or not spin_off_price or not prev_close:
            return None
        paid = float(new_rate) / float(old_rate) * float(spin_off_price)
        return (1.0 - paid / float(prev_close), 1.0) if 0 < paid < prev_close else None
    return None


def _events_for_mode(events: Sequence[AdjustmentEvent], mode: AdjustmentMode) -> list[AdjustmentEvent]:
    if mode == "raw":
        return []
    allowed = SPLIT_TYPES | (DIVIDEND_TYPES if mode == "all" else frozenset())
    return sorted((e for e in events if e.action_type in allowed), key=lambda e: e.ex_date)


def cumulative_factors(
    dates: pd.DatetimeIndex, events: Sequence[AdjustmentEvent], mode: AdjustmentMode = "all"
) -> tuple[np.ndarray, np.ndarray]:
    """Per-date ``(price, volume)`` multipliers: product over events with ``ex_date > date``."""
    evs = _events_for_mode(events, mode)
    n = len(dates)
    if not evs:
        return np.ones(n), np.ones(n)
    ex = np.array([np.datetime64(e.ex_date, "D") for e in evs])
    # suffix[i] = product of factors of events i..end; suffix[len] = 1
    pf = np.append(np.cumprod([e.price_factor for e in evs][::-1])[::-1], 1.0)
    vf = np.append(np.cumprod([e.volume_factor for e in evs][::-1])[::-1], 1.0)
    idx = np.searchsorted(ex, dates.values.astype("datetime64[D]"), side="right")
    return pf[idx], vf[idx]


def adjust_bars(bars: pd.DataFrame, events: Sequence[AdjustmentEvent], mode: AdjustmentMode = "all") -> pd.DataFrame:
    """Single-symbol raw bars (``DatetimeIndex`` of session dates) → adjusted copy.

    Prices (``Open/High/Low/Close/VWAP`` and the ``Fill*`` columns) scale by the price factor, ``Volume`` by the volume
    factor; ``TradeCount`` is a count of prints and stays raw.
    """
    out = bars.copy()
    pf, vf = cumulative_factors(pd.DatetimeIndex(out.index), events, mode)
    for col in _PRICE_COLUMNS:
        if col in out.columns:
            out[col] = out[col].to_numpy(dtype=float) * pf
    if "Volume" in out.columns:
        out["Volume"] = out["Volume"].to_numpy(dtype=float) * vf
    return out
