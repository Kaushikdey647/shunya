"""Live sleeve weights: the signal-date row of a FinStrat's whole-panel weights.

:meth:`FinStrat.weights` runs the alpha and the stateful decay over the whole lookback
window, exactly as FinBT does, so the last row matches the backtest. Weights are gross 1
and sized by the runner.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from shunya.algorithm.finstrat import FinStrat
from shunya.algorithm.inline_alpha import resolve_alpha_from_source
from shunya.data.fints import FinTs
from shunya.data.fints_config import FinTsConfig
from shunya.data.fundamentals import FundamentalDataProvider
from shunya.data.providers import MarketDataProvider
from shunya.enums import ExecutionMode
from shunya.schemas.transforms import finstrat_params, finstrat_params_json

# Sector / industry neutralization needs Timescale classifications the hosted runner lacks.
LIVE_NEUTRALIZATIONS = ("none", "market")

# Halted / suspended names can lack a bar on the signal date; tolerate a few before halting.
MAX_MISSING_FRACTION = 0.05


class StaleDataError(RuntimeError):
    """Bars unusable for trading: latest bar is not the signal date, or too many symbols missing."""


class UnsupportedForLive(ValueError):
    """Alpha or config uses a feature the hosted runner cannot provide."""


def validate_live_strategy(alpha_source: str, finstrat_config: Mapping[str, Any]) -> dict[str, Any]:
    """Compile the alpha and return the normalized FinStrat config; raise :class:`UnsupportedForLive`."""
    if "long_only" not in (finstrat_config or {}):
        raise UnsupportedForLive('set "long_only" in CONFIG: True only buys, False also sells short')
    params = finstrat_params(finstrat_config)
    if params.neutralization not in LIVE_NEUTRALIZATIONS:
        raise UnsupportedForLive(
            f"neutralization={params.neutralization.value!r} not supported live; use one of {LIVE_NEUTRALIZATIONS}"
        )
    resolve_alpha_from_source(alpha_source)
    return finstrat_params_json(params)


def load_daily_fin_ts(  # noqa: PLR0913
    tickers: Sequence[str],
    signal_date: date,
    lookback_days: int,
    *,
    market_data: MarketDataProvider,
    execution_mode: ExecutionMode = ExecutionMode.OPEN,
    fundamental_data: FundamentalDataProvider | None = None,
    classifications: Mapping[str, Mapping[str, str]] | None = None,
) -> FinTs:
    """Daily bars ``[signal_date - lookback_days, signal_date]``; in ``close`` mode as of the pre-close cutoff.

    Missing symbols (up to :data:`MAX_MISSING_FRACTION`) and NaN bars are tolerated; FinStrat skips non-finite names per date.
    More missing than that raises :class:`StaleDataError` (the runner auto-halts).
    Pass ``classifications`` (Sector/Industry) when live sleeves store group caps.
    """
    start = pd.Timestamp(signal_date - timedelta(days=int(lookback_days)))
    end = pd.Timestamp(signal_date + timedelta(days=1))  # end exclusive
    try:
        config = FinTsConfig(
            start_date=start,
            end_date=end,
            ticker_list=sorted(set(tickers)),
            execution_mode=execution_mode,
            attach_fundamentals=fundamental_data is not None,
            strict_provider_universe=False,
            strict_ohlcv=False,
        )
        fts = FinTs(config, market_data, classifications=classifications, fundamental_data=fundamental_data)
    except ValueError as exc:
        raise StaleDataError(f"daily bars unusable: {exc}") from exc
    wanted = set(tickers)
    missing = sorted(wanted - set(closes_on(fts, signal_date)))
    if len(missing) > MAX_MISSING_FRACTION * len(wanted):
        raise StaleDataError(f"{len(missing)} of {len(wanted)} symbols have no bar on {signal_date}: {missing[:10]}")
    return fts


def build_strategy(fts: FinTs, alpha_source: str, finstrat_config: Mapping[str, Any]) -> FinStrat:
    """FinStrat over a (possibly shared) panel from a frozen snapshot; buy only unless it says otherwise."""
    algo = resolve_alpha_from_source(alpha_source)
    return FinStrat(fts, algo, finstrat_params({"long_only": True, **(finstrat_config or {})}))


def panel_dates(fts: FinTs) -> list[pd.Timestamp]:
    """Sorted unique bar dates in the panel."""
    idx = fts.df.index.get_level_values("Date")
    return sorted(pd.DatetimeIndex(idx).unique())


def sleeve_weights(
    fs: FinStrat,
    signal_date: date,
    *,
    universe: Sequence[str],
) -> dict[str, float]:
    """Weights at ``signal_date`` from ``fs.weights()`` over the sleeve's ``universe``."""
    dates = [d for d in panel_dates(fs.fin_ts) if d.date() <= signal_date]
    if not dates or dates[-1].date() != signal_date:
        last = dates[-1].date().isoformat() if dates else "none"
        raise StaleDataError(f"latest bar {last} != signal date {signal_date.isoformat()}")
    try:
        sig = fs.weights(tickers=universe)
    except ValueError as exc:
        raise StaleDataError(f"no signal produced for {signal_date.isoformat()}: {exc}") from exc
    t = sig.dates.get_indexer([dates[-1]])[0]
    if t < 0 or not sig.rebalance[t]:
        raise StaleDataError(f"no signal produced for {signal_date.isoformat()}")
    return {
        n: float(v)
        for n, v, ok in zip(sig.tickers, sig.weights[t], sig.tradable[t], strict=False)
        if ok and math.isfinite(float(v))
    }


def closes_on(fts: FinTs, on: date) -> dict[str, float]:
    """Close price per ticker on ``on`` (only finite, positive)."""
    df = fts.df
    dates = pd.DatetimeIndex(df.index.get_level_values("Date"))
    sub = df[dates.date == on]
    out: dict[str, float] = {}
    for (ticker, _), row in sub.iterrows():
        c = float(row.get("Close", np.nan))
        if math.isfinite(c) and c > 0:
            out[str(ticker)] = c
    return out


def returns_until(fts: FinTs, day: date, tickers: Sequence[str]) -> np.ndarray:
    """Daily close-to-close returns ``(days, tickers)`` of the last year up to ``day``; NaN where a bar is missing."""
    close = fts.df["Close"].unstack("Ticker").sort_index().loc[: pd.Timestamp(day)].reindex(columns=list(tickers))
    return close.pct_change(fill_method=None).iloc[1:].tail(252).to_numpy(dtype=float)


def groups_on(fts: FinTs, on: date, column: str) -> dict[str, str]:
    """Group label per ticker on ``on`` from a panel column (e.g. ``Sector``)."""
    if column not in fts.df.columns:
        raise StaleDataError(
            f"group column {column!r} missing from panel; load classifications for live group caps"
        )
    dates = pd.DatetimeIndex(fts.df.index.get_level_values("Date"))
    sub = fts.df[dates.date == on]
    out: dict[str, str] = {}
    for (ticker, _), row in sub.iterrows():
        val = row.get(column)
        if val is None or (isinstance(val, float) and math.isnan(val)) or str(val) == "":
            continue
        out[str(ticker)] = str(val)
    return out


def adv_usd_on(fts: FinTs, on: date) -> dict[str, float]:
    """Dollar ADV proxy per ticker on ``on``: ``Close * Volume`` (same as the FinBT simulator)."""
    dates = pd.DatetimeIndex(fts.df.index.get_level_values("Date"))
    sub = fts.df[dates.date == on]
    out: dict[str, float] = {}
    for (ticker, _), row in sub.iterrows():
        c = float(row.get("Close", np.nan))
        v = float(row.get("Volume", np.nan))
        if math.isfinite(c) and math.isfinite(v) and c > 0 and v > 0:
            out[str(ticker)] = c * v
    return out
