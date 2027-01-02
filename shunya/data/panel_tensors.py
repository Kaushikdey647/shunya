"""Dense ``(n_bars, n_tickers)`` tensors of a ``(Ticker, Date)`` panel for AlphaContext / FinBT."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Sequence

import numpy as np
import pandas as pd

# Panel columns exposed on AlphaContext (``VWAP`` / ``TradeCount`` / ``RawClose`` are NaN when absent).
CONTEXT_COLUMNS = ("Open", "High", "Low", "Close", "Volume", "VWAP", "TradeCount", "RawClose")
# Closing-auction prices of a ``close``-mode panel. Never on AlphaContext: the signal precedes them.
FILL_COLUMNS = ("FillClose", "FillHigh", "FillLow")


@dataclass
class ContextOhlcvTensorBundle:
    """
    Dense OHLCV, ``VWAP``, ``TradeCount`` (and optional fundamental columns) shaped
    ``(n_bars, n_tickers)``, aligned to :meth:`FinTs.get_trading_calendar` with ``mode='observed'``.
    Gap rows (no bar for a ticker on a session) are NaN in every array. ``fills`` holds the
    :data:`FILL_COLUMNS` of a ``close``-mode panel (empty otherwise), for the simulator only.

    Built once and reused by :meth:`~shunya.algorithm.finstrat.FinStrat.weights` (the
    whole-panel :class:`~shunya.algorithm.alpha_context.AlphaContext`) and by ``FinBT``.
    """

    calendar: pd.DatetimeIndex
    ticker_order: tuple[str, ...]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    vwap: np.ndarray
    trade_count: np.ndarray
    raw_close: np.ndarray
    extras: dict[str, np.ndarray]
    fills: dict[str, np.ndarray] = field(default_factory=dict)

    def position_of(self, panel_dt: pd.Timestamp) -> int:
        """Return the bar index for ``panel_dt`` or raise if it is off the trading calendar."""
        cal = self.calendar
        pos = int(cal.searchsorted(panel_dt, side="left"))
        if pos >= len(cal) or cal[pos] != panel_dt:
            raise ValueError(f"panel date {panel_dt!s} is not on trading calendar")
        return pos


def build_tensor_bundle(
    df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    tickers: Sequence[str],
    extras_names: Sequence[str] = (),
) -> ContextOhlcvTensorBundle:
    """Reindex each ticker of ``df`` onto ``calendar`` and stack ``float32`` columns (missing tickers stay NaN)."""
    missing = [name for name in extras_names if name not in df.columns]
    if missing:
        raise KeyError(f"Dataframe missing fundamental feature columns: {missing}")
    missing = [c for c in CONTEXT_COLUMNS[:5] if c not in df.columns]
    if missing:
        raise KeyError(f"Dataframe missing required OHLCV columns: {missing}")

    shape = (len(calendar), len(tickers))
    cols = [c for c in CONTEXT_COLUMNS if c in df.columns] + list(extras_names)
    fill_cols = [c for c in FILL_COLUMNS if c in df.columns]
    arrays = {c: np.full(shape, np.nan, dtype=np.float32) for c in (*CONTEXT_COLUMNS, *extras_names, *fill_cols)}
    present = set(df.index.get_level_values(0))
    for j, t in enumerate(tickers):
        if t not in present:
            continue
        aligned = df.xs(t, level="Ticker").sort_index().reindex(calendar)
        for c in cols + fill_cols:
            arrays[c][:, j] = pd.to_numeric(aligned[c], errors="coerce").to_numpy(dtype=np.float32, copy=False)
    return ContextOhlcvTensorBundle(
        calendar=calendar,
        ticker_order=tuple(tickers),
        open=arrays["Open"],
        high=arrays["High"],
        low=arrays["Low"],
        close=arrays["Close"],
        volume=arrays["Volume"],
        vwap=arrays["VWAP"],
        trade_count=arrays["TradeCount"],
        raw_close=arrays["RawClose"],
        extras={name: arrays[name] for name in extras_names},
        fills={name: arrays[name] for name in fill_cols},
    )


def require_group_labels(missing: np.ndarray, tickers: Sequence[str], dates: pd.DatetimeIndex) -> None:
    """Raise for the first ``True`` in the ``(date, ticker)`` mask of names that trade without a group label."""
    if missing.any():
        t, j = map(int, np.argwhere(missing)[0])
        raise ValueError(f"Missing group label for {tickers[j]!r} at {dates[t]}")
