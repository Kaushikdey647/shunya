"""Impure helpers: materialize OHLCV from a :class:`~shunya.data.market_data.decision.MarketRouteDecision`."""

from __future__ import annotations

import logging

import pandas as pd

from shunya.data.market_data.constants import upstream_to_feed
from shunya.data.market_data.decision import BestEffortReadOutcome, MarketRouteDecision
from shunya.data.ohlcv_multindex import flatten_ohlcv_for_symbol
from shunya.data.providers import AlpacaHistoricalMarketDataProvider
from shunya.data.timeframes import BarIndexPolicy, BarSpec, default_bar_index_policy
from shunya.data.validation import validate_core_ohlcv_coverage

_LOG = logging.getLogger(__name__)


def try_timescale_then_live_ohlcv(
    *,
    symbol: str,
    bar_spec: BarSpec,
    start_inclusive: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    decision: MarketRouteDecision,
    dsn: str | None,
    val_start: pd.Timestamp,
    val_end: pd.Timestamp,
    intraday: bool,
    bar_index_policy: BarIndexPolicy | None = None,
) -> tuple[pd.DataFrame, BestEffortReadOutcome, str, str]:
    """
    Return ``(flat_df, outcome, read_path, upstream_source_id)``.

    ``read_path`` is :class:`~shunya.data.market_data.types.ReadPath` value string.
    """
    from shunya.data.market_data.types import ReadPath

    policy = bar_index_policy or default_bar_index_policy()
    attempted: list[str] = []

    if dsn and not intraday and decision.cache_policy == "prefer_timescale":
        from shunya.data.timescale.alpaca_provider import TimescaleAlpacaProvider

        for feed in dict.fromkeys(upstream_to_feed(u) for u in decision.timescale_upstream_attempts):
            src = f"alpaca_{feed}"
            attempted.append(f"timescale:{src}")
            try:
                ts_df = TimescaleAlpacaProvider(dsn=dsn, feed=feed).download(
                    [symbol],
                    start_inclusive,
                    end_exclusive,
                    bar_spec=bar_spec,
                    bar_index_policy=policy,
                )
            except Exception as exc:  # noqa: BLE001
                _LOG.info("timescale read failed for %s feed=%s: %s", symbol, feed, exc)
                continue
            if ts_df is None or ts_df.empty:
                continue
            try:
                validate_core_ohlcv_coverage(
                    ts_df,
                    ticker_list=[symbol],
                    start=val_start,
                    end=val_end,
                    bar_spec=bar_spec,
                    strict_provider_universe=True,
                    strict_ohlcv=True,
                    strict_empty=True,
                    strict_trading_grid=True,
                    bar_index_policy=policy,
                )
            except ValueError as exc:
                _LOG.info("timescale ohlcv incomplete for %s: %s", symbol, exc)
                continue
            flat = flatten_ohlcv_for_symbol(ts_df, symbol)
            return (
                flat,
                BestEffortReadOutcome(
                    satisfied_source=src,
                    attempted=tuple(attempted),
                    partial_coverage=False,
                ),
                ReadPath.TIMESCALE.value,
                src,
            )

    chain = (decision.primary_upstream,) + decision.fallbacks
    for upstream in chain:
        if not upstream.startswith("alpaca"):
            continue
        attempted.append(upstream)
        try:
            prov = AlpacaHistoricalMarketDataProvider(bar_feed_upstream=upstream)
            raw = prov.download(
                [symbol],
                start_inclusive,
                end_exclusive,
                bar_spec=bar_spec,
                bar_index_policy=policy,
            )
        except Exception as exc:  # noqa: BLE001
            _LOG.info("alpaca download failed for %s: %s", symbol, exc)
            continue
        flat = flatten_ohlcv_for_symbol(raw, symbol)
        if flat is not None and not flat.empty:
            return (
                flat,
                BestEffortReadOutcome(
                    satisfied_source=upstream,
                    attempted=tuple(attempted),
                    partial_coverage=False,
                ),
                ReadPath.LIVE_FETCH.value,
                upstream,
            )

    return (
        pd.DataFrame(),
        BestEffortReadOutcome(satisfied_source=None, attempted=tuple(attempted), partial_coverage=False),
        ReadPath.LIVE_FETCH.value,
        decision.primary_upstream,
    )
