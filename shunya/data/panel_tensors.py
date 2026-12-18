"""Dense ``(n_bars, n_tickers)`` tensors of a ``(Ticker, Date)`` panel for AlphaContext / FinBT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

# Panel columns exposed on AlphaContext (``VWAP`` / ``TradeCount`` are NaN when absent).
CONTEXT_COLUMNS = ("Open", "High", "Low", "Close", "Volume", "VWAP", "TradeCount")


@dataclass
class ContextOhlcvTensorBundle:
    """
    Dense OHLCV, ``VWAP``, ``TradeCount`` (and optional fundamental columns) shaped
    ``(n_bars, n_tickers)``, aligned to :meth:`finTs.get_trading_calendar` with ``mode='observed'``.
    Gap rows (no bar for a ticker on a session) are NaN in every array.

    Built once and reused by :meth:`~shunya.algorithm.finstrat.FinStrat.weights` (the
    whole-panel :class:`~shunya.algorithm.alpha_context.AlphaContext`) and by ``FinBT``.
    """

    calendar: pd.DatetimeIndex
    ticker_order: Tuple[str, ...]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    vwap: np.ndarray
    trade_count: np.ndarray
    extras: Dict[str, np.ndarray]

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
    arrays = {c: np.full(shape, np.nan, dtype=np.float32) for c in (*CONTEXT_COLUMNS, *extras_names)}
    present = set(df.index.get_level_values(0))
    for j, t in enumerate(tickers):
        if t not in present:
            continue
        aligned = df.xs(t, level="Ticker").sort_index().reindex(calendar)
        for c in cols:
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
        extras={name: arrays[name] for name in extras_names},
    )
