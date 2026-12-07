"""Instrument OHLCV from stored Alpaca daily bars only; gaps raise ``DATA_INCOMPLETE`` (read-only)."""

from __future__ import annotations

import pandas as pd

from api.coverage import require_coverage
from api.db import resolve_database_url
from api.schemas.models import (
    InstrumentOhlcvResponse,
    OhlcvBar,
    OhlcvProvenance,
)
from shunya.data.market_data.constants import stored_bar_feed
from shunya.data.ohlcv_multindex import flatten_ohlcv_for_symbol
from shunya.data.timeframes import BarSpec, BarUnit
from shunya.data.timescale.alpaca_ingest import SIP_HISTORY_START
from shunya.data.timescale.alpaca_provider import TimescaleAlpacaProvider
from shunya.data.timescale.ohlcv_window import period_to_utc_bounds

MAX_OHLCV_ROWS = 5000

# Daily bars are stored; weekly / monthly candles are aggregated from them (pandas period aliases).
_RESAMPLE = {"1d": None, "1wk": "W", "1mo": "M"}


def _aggregate(flat: pd.DataFrame, period_alias: str) -> pd.DataFrame:
    """Daily → weekly / monthly OHLCV; each candle is stamped with its first session."""
    idx = pd.DatetimeIndex(flat.index)
    keys = (idx.tz_convert(None) if idx.tz is not None else idx).to_period(period_alias)
    g = flat.groupby(keys)
    out = pd.DataFrame(
        {
            "Open": g["Open"].first(),
            "High": g["High"].max(),
            "Low": g["Low"].min(),
            "Close": g["Close"].last(),
            "Volume": g["Volume"].sum(min_count=1),
        }
    )
    out.index = pd.Series(idx, index=keys).groupby(level=0).first().values
    return out


def _dataframe_to_bars(df: pd.DataFrame, *, max_rows: int) -> list[OhlcvBar]:
    if df is None or df.empty:
        return []
    part = df.sort_index().tail(max_rows)
    bars: list[OhlcvBar] = []
    for ts, row in part.iterrows():
        t = pd.Timestamp(ts)
        if t.tzinfo is not None:
            t = t.tz_convert("UTC")
        else:
            t = t.tz_localize("UTC")
        t_iso = t.isoformat()
        try:
            vol = row["Volume"]
            bars.append(
                OhlcvBar(
                    time=t_iso,
                    open=float(row["Open"]),
                    high=float(row["High"]),
                    low=float(row["Low"]),
                    close=float(row["Close"]),
                    volume=float(vol) if pd.notna(vol) else None,
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return bars


def resolve_instrument_ohlcv_sync(symbol: str, interval: str, period: str) -> InstrumentOhlcvResponse:
    """Check coverage (``DATA_INCOMPLETE`` on gaps), then read adjusted daily bars from Timescale."""
    if interval not in _RESAMPLE:
        raise ValueError(f"unsupported interval: {interval!r}")
    start, end_exclusive = period_to_utc_bounds(period)
    start = max(start, pd.Timestamp(SIP_HISTORY_START, tz="UTC"))
    require_coverage([symbol], start.date(), end_exclusive.date())

    feed = stored_bar_feed()
    panel = TimescaleAlpacaProvider(dsn=resolve_database_url(), feed=feed).download(
        [symbol], start, end_exclusive, bar_spec=BarSpec(BarUnit.DAYS, 1)
    )
    flat = flatten_ohlcv_for_symbol(panel, symbol)
    if flat is not None and not flat.empty:
        flat = flat.dropna(subset=["Close"])
        alias = _RESAMPLE[interval]
        if alias and not flat.empty:
            flat = _aggregate(flat, alias)

    return InstrumentOhlcvResponse(
        symbol=symbol,
        interval=interval,
        period=period,
        bars=_dataframe_to_bars(flat, max_rows=MAX_OHLCV_ROWS),
        provenance=OhlcvProvenance(read_path="timescale", upstream_source_id=f"alpaca_{feed}"),
    )
