"""Batched daily OHLCV snapshot for macro strip / watchlist (Alpaca bars)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from api.schemas.models import MarketSnapshotRow, OhlcvProvenance
from api.services.market_exceptions import MarketProviderError
from shunya.data.market_data.resolve import env_alpaca_bar_upstream_id
from shunya.data.providers import default_alpaca_data_feed_from_env
from shunya.integration.alpaca_settings import (
    build_stock_historical_data_client,
    try_load_alpaca_settings_from_env,
)

_log = logging.getLogger(__name__)

_SPARKLINE_MAX_BARS = 14
_LOOKBACK_CALENDAR_DAYS = 45


def build_snapshot(symbols: list[str], *, client: Any | None = None) -> list[MarketSnapshotRow]:
    """
    Fetch recent daily bars for all symbols and derive last price,
    session % change (last vs prior close), volume, and close series for sparklines.

    ``symbols`` must already be normalized (uppercase, validated).
    """
    if not symbols:
        return []
    data_client = client
    if data_client is None:
        settings = try_load_alpaca_settings_from_env()
        if settings is None:
            raise MarketProviderError("market data unavailable")
        data_client = build_stock_historical_data_client(settings)

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=_LOOKBACK_CALENDAR_DAYS)
    upstream = env_alpaca_bar_upstream_id()
    try:
        barset = data_client.get_stock_bars(
            StockBarsRequest(
                symbol_or_symbols=list(symbols),
                timeframe=TimeFrame.Day,
                start=start,
                end=end,
                feed=default_alpaca_data_feed_from_env(),
            )
        )
    except Exception as exc:  # noqa: BLE001
        _log.warning("market snapshot alpaca bars failed: %s", exc)
        raise MarketProviderError("market data unavailable") from exc

    df = getattr(barset, "df", None)
    if df is None or (isinstance(df, pd.DataFrame) and df.empty):
        raise MarketProviderError("empty market data")

    rows: list[MarketSnapshotRow] = []
    for sym in symbols:
        rows.append(_row_from_bars_df(df, sym, upstream=upstream))
    return rows


def _row_from_bars_df(raw: pd.DataFrame, symbol: str, *, upstream: str) -> MarketSnapshotRow:
    empty = MarketSnapshotRow(
        symbol=symbol,
        sparkline_close=[],
        provenance=OhlcvProvenance(
            read_path="live_fetch",
            upstream_source_id=upstream,
            route_rule_id="snapshot_daily_alpaca",
        ),
    )
    if raw is None or raw.empty:
        return empty

    # alpaca-py MultiIndex (symbol, timestamp) or single-symbol DatetimeIndex
    if isinstance(raw.index, pd.MultiIndex):
        try:
            flat = raw.xs(symbol, level=0)
        except (KeyError, ValueError):
            return empty
    else:
        flat = raw

    if flat.empty:
        return empty

    flat = flat.sort_index()
    close_col = "close" if "close" in flat.columns else "Close"
    vol_col = "volume" if "volume" in flat.columns else "Volume"
    if close_col not in flat.columns:
        return empty

    closes_s = flat[close_col].dropna()
    closes = [float(x) for x in closes_s.tail(_SPARKLINE_MAX_BARS).tolist()]
    last = float(closes_s.iloc[-1]) if len(closes_s) else None
    prev = float(closes_s.iloc[-2]) if len(closes_s) >= 2 else None
    pct: float | None = None
    if last is not None and prev is not None and prev != 0.0:
        pct = (last - prev) / prev * 100.0

    volume = None
    if vol_col in flat.columns and len(flat):
        vol_raw = flat[vol_col].iloc[-1]
        if vol_raw is not None and pd.notna(vol_raw):
            volume = float(vol_raw)

    return MarketSnapshotRow(
        symbol=symbol,
        last=last,
        pct_change_1d=pct,
        volume=volume,
        sparkline_close=closes,
        provenance=OhlcvProvenance(
            read_path="live_fetch",
            upstream_source_id=upstream,
            route_rule_id="snapshot_daily_alpaca",
        ),
    )
