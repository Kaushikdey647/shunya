"""
Pluggable market data for :class:`finTs` (research parity and broker-aligned history).

Implement :class:`MarketDataProvider` to swap Alpaca bars (or custom feeds)
without changing :class:`~shunya.algorithm.finstrat.FinStrat`.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Protocol, Union

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from shunya.integration.alpaca_settings import (
    AlpacaRuntimeSettings,
    build_stock_historical_data_client,
    load_alpaca_settings_from_env,
)

from .timeframes import (
    BarIndexPolicy,
    BarSpec,
    BarUnit,
    bar_spec_is_intraday,
    bar_spec_to_alpaca_timeframe,
    default_bar_index_policy,
    default_bar_spec,
    normalize_history_index,
    resample_ohlcv_yearly,
)

_LOG = logging.getLogger(__name__)


def data_feed_for_alpaca_upstream(upstream_id: str) -> DataFeed | None:
    """Map registry :class:`~shunya.data.market_data` upstream ids to Alpaca ``DataFeed``."""
    u = str(upstream_id).strip().lower()
    if u == "alpaca_sip":
        return DataFeed.SIP
    if u == "alpaca_iex":
        return DataFeed.IEX
    if u == "alpaca_delayed_sip":
        return DataFeed.DELAYED_SIP
    return None


def default_alpaca_data_feed_from_env() -> DataFeed:
    """Alpaca stock bar feed from ``SHUNYA_ALPACA_BAR_FEED`` (``sip`` default | ``iex`` | ``delayed_sip``).

    SIP matches the stored bars backtests read. Daily bars are fetched after the close, past the
    free plan's 15-minute SIP delay.
    """
    raw = (os.environ.get("SHUNYA_ALPACA_BAR_FEED") or "sip").strip().lower()
    if raw == "iex":
        return DataFeed.IEX
    if raw in ("delayed_sip", "delayed-sip"):
        return DataFeed.DELAYED_SIP
    return DataFeed.SIP


def default_alpaca_adjustment_from_env() -> Adjustment:
    """Corporate-action adjustment from ``SHUNYA_ALPACA_BAR_ADJUSTMENT`` (``all`` default | ``split`` | ``dividend`` | ``raw``).

    Alpaca's API default is ``raw``: a 4:1 split would read as a -75% bar and poison price-based alphas.
    Adjustments are anchored at the latest bar, so the last close stays the tradable price.
    """
    raw = (os.environ.get("SHUNYA_ALPACA_BAR_ADJUSTMENT") or "all").strip().lower()
    try:
        return Adjustment(raw)
    except ValueError as exc:
        raise ValueError(f"SHUNYA_ALPACA_BAR_ADJUSTMENT must be raw|split|dividend|all, got {raw!r}") from exc


class MarketDataProvider(Protocol):
    """
    Download OHLCV in a multi-ticker panel shape.

    Contract:
    - Index: ``DatetimeIndex``, named ``"Date"``. Interpretation follows ``bar_index_policy``
      (default: :func:`~.timeframes.default_bar_index_policy` — NY session clock, naive).
      Daily-like bars use midnight in the policy timezone (or UTC if ``daily_anchor='utc'``);
      intraday bars preserve wall clock after conversion to the policy zone.
    - Single ticker: flat OHLCV columns (e.g. ``Open``, ``High``, ``Low``, ``Close``, ``Volume``).
    - Multi ticker: column MultiIndex shaped as ``(Ticker, Field)``.
    """

    def download(
        self,
        ticker_list: List[str],
        start: Union[str, pd.Timestamp],
        end: Union[str, pd.Timestamp],
        *,
        bar_spec: Optional[BarSpec] = None,
        bar_index_policy: Optional[BarIndexPolicy] = None,
    ) -> pd.DataFrame:
        """Return raw dataframe: MultiIndex columns per ticker for multi-name, or single-level for one ticker."""



def _alpaca_request_bounds(
    start: Union[str, pd.Timestamp], end: Union[str, pd.Timestamp], spec: BarSpec
) -> tuple[pd.Timestamp, pd.Timestamp]:
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    if bar_spec_is_intraday(spec):
        return s, e
    return s.normalize(), e.normalize()


class AlpacaHistoricalMarketDataProvider:
    """
    Historical stock bars from Alpaca Market Data.

    Requires ``APCA_API_KEY_ID`` / ``APCA_API_SECRET_KEY`` (or explicit keys). Free-tier
    data may differ by symbol universe; handle API errors at call time.
    """

    # TODO(market-data-router): Drive bar_feed_upstream / _data_feed from capability registry.

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        paper: bool = True,
        data_feed: Optional[DataFeed] = None,
        bar_feed_upstream: Optional[str] = None,
        adjustment: Optional[Adjustment] = None,
        max_missing_fraction: float = 0.0,
    ) -> None:
        if not 0.0 <= float(max_missing_fraction) < 1.0:
            raise ValueError("max_missing_fraction must be in [0, 1)")
        self._adjustment: Adjustment = adjustment if adjustment is not None else default_alpaca_adjustment_from_env()
        self._max_missing_fraction = float(max_missing_fraction)
        self.missing_symbols: List[str] = []
        """Symbols dropped by the last :meth:`download` (only when ``max_missing_fraction > 0``)."""
        if (api_key or secret_key) and not (api_key and secret_key):
            raise ValueError("Pass both api_key and secret_key, or omit both to load from the environment.")
        if api_key and secret_key:
            settings = AlpacaRuntimeSettings(api_key_id=api_key, secret_key=secret_key, paper=paper)
        else:
            settings = load_alpaca_settings_from_env(default_paper=paper)
        self._client = build_stock_historical_data_client(settings)
        if bar_feed_upstream is not None:
            mapped = data_feed_for_alpaca_upstream(bar_feed_upstream)
            self._data_feed: DataFeed = mapped if mapped is not None else default_alpaca_data_feed_from_env()
        elif data_feed is not None:
            self._data_feed = data_feed
        else:
            self._data_feed = default_alpaca_data_feed_from_env()

    def download(
        self,
        ticker_list: List[str],
        start: Union[str, pd.Timestamp],
        end: Union[str, pd.Timestamp],
        *,
        bar_spec: Optional[BarSpec] = None,
        bar_index_policy: Optional[BarIndexPolicy] = None,
    ) -> pd.DataFrame:
        """Fetch Alpaca stock bars for each symbol and assemble a multi-ticker frame."""
        if not ticker_list:
            return pd.DataFrame()

        spec = bar_spec if bar_spec is not None else default_bar_spec()
        idx_policy = (
            bar_index_policy
            if bar_index_policy is not None
            else default_bar_index_policy()
        )
        tf_mapped = bar_spec_to_alpaca_timeframe(spec)
        post_year_resample = False
        request_spec = spec
        month_norm = BarSpec(BarUnit.MONTHS, 1)
        year_norm = BarSpec(BarUnit.YEARS, 1)

        if tf_mapped == "__monthly_then_year_resample":
            timeframe = TimeFrame(1, TimeFrameUnit.Month)
            post_year_resample = True
            request_spec = month_norm
        else:
            timeframe = tf_mapped

        start_ts, end_ts = _alpaca_request_bounds(start, end, request_spec)
        req = StockBarsRequest(
            symbol_or_symbols=list(ticker_list),
            timeframe=timeframe,
            start=start_ts.to_pydatetime(),
            end=end_ts.to_pydatetime(),
            feed=self._data_feed,
            adjustment=self._adjustment,
        )
        try:
            barset = self._client.get_stock_bars(req)
        except Exception as exc:
            raise RuntimeError(
                "Alpaca historical bars request failed. "
                "Check credentials, symbol permissions, and network/API status."
            ) from exc

        norm_for_piece = month_norm if post_year_resample else spec
        frames: List[pd.DataFrame] = []
        keys: List[str] = []
        for sym in ticker_list:
            bars = barset.data.get(sym)
            if not bars:
                continue
            records = []
            idx = []
            for b in bars:
                records.append(
                    {
                        "Open": float(b.open),
                        "High": float(b.high),
                        "Low": float(b.low),
                        "Close": float(b.close),
                        "Volume": float(b.volume),
                        "VWAP": float("nan") if b.vwap is None else float(b.vwap),
                        "TradeCount": float("nan") if b.trade_count is None else float(b.trade_count),
                    }
                )
                idx.append(pd.Timestamp(b.timestamp))
            part = pd.DataFrame(records, index=idx).sort_index()
            if post_year_resample:
                part = normalize_history_index(part, month_norm, policy=idx_policy)
                part = resample_ohlcv_yearly(part)
                part = normalize_history_index(part, year_norm, policy=idx_policy)
            else:
                part = normalize_history_index(part, norm_for_piece, policy=idx_policy)
            frames.append(part)
            keys.append(sym)

        missing = [sym for sym in ticker_list if sym not in keys]
        self.missing_symbols = sorted(missing)
        if missing and len(missing) / len(ticker_list) > self._max_missing_fraction:
            raise ValueError(
                "Alpaca historical bars missing for symbols: "
                + ", ".join(sorted(missing))
            )
        if missing:
            _LOG.warning(
                "Alpaca bars missing for %d/%d symbols (dropped): %s",
                len(missing),
                len(ticker_list),
                ", ".join(sorted(missing)[:20]),
            )
        if not frames:
            return pd.DataFrame()
        if len(frames) == 1 and len(ticker_list) == 1:
            return frames[0]
        out = pd.concat({k: f for k, f in zip(keys, frames, strict=True)}, axis=1)
        return out
