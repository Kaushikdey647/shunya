"""Instrument OHLCV: stored Alpaca bars first, Alpaca live fallback (read-only)."""

from __future__ import annotations

import os

import pandas as pd
from fastapi import HTTPException

from api.schemas.models import (
    InstrumentOhlcvResponse,
    OhlcvBar,
    OhlcvProvenance,
)
from shunya.data.market_data.context import MarketDataRouteContext
from shunya.data.market_data.decision import MarketRouteDecision
from shunya.data.market_data.errors import MarketRouteError
from shunya.data.market_data.resolve import resolve_market_route
from shunya.data.market_data.types import is_upstream_source_id
from shunya.data.market_router import try_timescale_then_live_ohlcv
from shunya.data.timeframes import bar_spec_is_intraday, default_bar_index_policy
from shunya.data.timescale.ohlcv_window import interval_key_to_bar_spec, period_to_utc_bounds

MAX_OHLCV_ROWS = 5000


def _validation_window(
    start_inclusive: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    *,
    intraday: bool,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    if intraday:
        return start_inclusive, end_exclusive - pd.Timedelta(seconds=1)
    s = pd.Timestamp(start_inclusive)
    e = pd.Timestamp(end_exclusive) - pd.Timedelta(days=1)
    if s.tzinfo is None:
        s = s.tz_localize("UTC")
    else:
        s = s.tz_convert("UTC")
    if e.tzinfo is None:
        e = e.tz_localize("UTC")
    else:
        e = e.tz_convert("UTC")
    return s.normalize(), e.normalize()


def _normalize_instrument_route(route: str) -> str:
    r = str(route).strip().lower()
    if r in ("auto", "best_effort", "timescale"):
        return r
    if is_upstream_source_id(r):
        return r
    raise HTTPException(status_code=400, detail="invalid market route")


def _provenance_from(
    *,
    read_path: str,
    upstream_source_id: str,
    decision: MarketRouteDecision,
    attempted: tuple[str, ...],
    partial_coverage: bool,
) -> OhlcvProvenance:
    return OhlcvProvenance(
        read_path=read_path,  # type: ignore[arg-type]
        upstream_source_id=upstream_source_id,
        route_rule_id=decision.rule_id,
        attempted_sources=list(attempted) if attempted else None,
        partial_coverage=partial_coverage if partial_coverage else None,
    )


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


def resolve_instrument_ohlcv_sync(
    symbol: str,
    interval: str,
    period: str,
    *,
    route: str = "auto",
) -> InstrumentOhlcvResponse:
    """Resolve the market route and return OHLCV from stored bars or a live Alpaca fetch."""
    bar_spec = interval_key_to_bar_spec(interval)
    start_inclusive, end_exclusive = period_to_utc_bounds(period)
    policy = default_bar_index_policy()
    intraday = bar_spec_is_intraday(bar_spec)
    val_start, val_end = _validation_window(start_inclusive, end_exclusive, intraday=intraday)

    mode = _normalize_instrument_route(route)
    ctx = MarketDataRouteContext(symbols=(symbol,), bar_spec=bar_spec, dataset="ohlcv", demo_relaxed=False)
    try:
        decision = resolve_market_route(ctx, mode)
    except MarketRouteError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "message": exc.message},
        ) from exc

    dsn: str | None = None
    if os.environ.get("DATABASE_URL") or os.environ.get("SHUNYA_DATABASE_URL"):
        from shunya.data.timescale.dbutil import get_database_url

        dsn = get_database_url()

    flat_df, outcome, read_path, upstream = try_timescale_then_live_ohlcv(
        symbol=symbol,
        bar_spec=bar_spec,
        start_inclusive=start_inclusive,
        end_exclusive=end_exclusive,
        decision=decision,
        dsn=dsn,
        val_start=val_start,
        val_end=val_end,
        intraday=intraday,
        bar_index_policy=policy,
    )

    return InstrumentOhlcvResponse(
        symbol=symbol,
        interval=interval,
        period=period,
        bars=_dataframe_to_bars(flat_df, max_rows=MAX_OHLCV_ROWS),
        provenance=_provenance_from(
            read_path=read_path,
            upstream_source_id=upstream,
            decision=decision,
            attempted=outcome.attempted,
            partial_coverage=outcome.partial_coverage,
        ),
    )
