"""Synthetic cap-weighted total-return benchmark of a backtest universe (stored Alpaca bars + SEC shares).

Market cap on session ``t`` is ``raw_shares(t) × raw_close(t)``. Shares come from filings, so a split
between a filing and ``t`` would make that product wrong. Both factors are therefore expressed in
latest share units: shares are scaled by the split volume factor at their visibility date
(``raw_close / split_adjusted_close``) and multiplied by the split-adjusted close. Returns use the
fully adjusted close (splits + cash dividends), matching the strategy panel.
"""

from __future__ import annotations

from typing import Any
from collections.abc import Sequence

import pandas as pd

from ...enums import Feed
from ...time.types import DateLike

BENCHMARK_BASE = 100.0


def cap_weighted_index(
    adj_close: pd.DataFrame,
    split_close: pd.DataFrame,
    raw_close: pd.DataFrame,
    shares: pd.DataFrame,
) -> tuple[pd.Series, dict[str, Any]]:
    """Benchmark level (base 100) from per-ticker close panels and visibility-dated share counts.

    ``adj_close`` / ``split_close`` / ``raw_close``: index = sessions, columns = tickers, NaN = no bar.
    ``shares``: index = date the count became visible, columns = tickers. Each session's return is the
    previous-session cap-weighted mean of member returns; members without a cap or a return that day
    are left out of that day's weights. Sessions with no weighted member return 0.
    """
    tickers = list(adj_close.columns)
    cal = pd.DatetimeIndex(adj_close.index)
    # Split volume factor (cumulative share multiplier for splits after each date); constant between splits.
    k = (raw_close / split_close).reindex(index=cal, columns=tickers).ffill().bfill()
    units: dict[str, pd.Series] = {}
    for t in tickers:
        if t not in shares.columns:
            continue
        s = pd.to_numeric(shares[t], errors="coerce").dropna()
        s = s[s > 0].sort_index()
        if s.empty or k[t].isna().all():
            continue
        kt = k[t].reindex(k.index.union(s.index)).ffill().bfill().reindex(s.index)
        latest = (s * kt).groupby(level=0).last()
        units[t] = latest.reindex(latest.index.union(cal)).sort_index().ffill().reindex(cal)
    if not units:
        raise ValueError(
            f"no share counts for any of {len(tickers)} members; run `shunya-timescale ingest-companyfacts` "
            "or choose a benchmark ticker such as SPY"
        )
    cap = pd.DataFrame(units, index=cal).reindex(columns=tickers) * split_close.reindex(index=cal, columns=tickers)
    rets = adj_close.reindex(index=cal, columns=tickers).pct_change(fill_method=None)
    w = cap.shift(1)
    w = w.where((w > 0) & rets.notna())
    bench_ret = (w * rets).sum(axis=1, min_count=1) / w.sum(axis=1, min_count=1)
    level = BENCHMARK_BASE * (1.0 + bench_ret.fillna(0.0)).cumprod()
    level.name = "Close"
    n_weighted = w.notna().sum(axis=1)
    stats = {
        "n_members": len(tickers),
        "n_members_with_shares": len(units),
        "mean_weighted_members": float(n_weighted.iloc[1:].mean()) if len(cal) > 1 else 0.0,
        "n_sessions_unweighted": int((n_weighted.iloc[1:] == 0).sum()),
    }
    return level, stats


def _close_panel(panel: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame(columns=list(tickers), dtype=float)
    if isinstance(panel.columns, pd.MultiIndex):
        return panel.xs("Close", axis=1, level=1)
    return panel[["Close"]].rename(columns={"Close": tickers[0]})


def cap_weighted_benchmark(
    tickers: Sequence[str],
    start: DateLike,
    end: DateLike,
    *,
    dsn: str | None = None,
    feed: Feed | None = None,
) -> tuple[pd.Series, dict[str, Any]]:
    """Load closes (raw / split / all) and SEC shares from the DB and build :func:`cap_weighted_index`.

    ``end`` is exclusive. Never calls an external API.
    """
    from .alpaca_provider import TimescaleAlpacaProvider
    from .sec_facts_provider import SecCompanyfactsFundamentalProvider

    tickers = list(dict.fromkeys(str(t) for t in tickers))
    closes = {
        mode: _close_panel(
            TimescaleAlpacaProvider(dsn=dsn, feed=feed, adjustment=mode).download(tickers, start, end), tickers
        )
        for mode in ("all", "split", "raw")
    }
    fund = SecCompanyfactsFundamentalProvider(dsn=dsn).fetch(tickers, start, end, fields=["Shares_Outstanding"])
    shares = (
        fund["Shares_Outstanding"].groupby(level=["Date", "Ticker"]).last().unstack(level="Ticker")
        if len(fund.index)
        else pd.DataFrame(columns=tickers, dtype=float)
    )
    shares.index = pd.DatetimeIndex(shares.index)
    adj = closes["all"]
    if adj.empty:
        return pd.Series(dtype=float, name="Close"), {"n_members": len(tickers), "n_members_with_shares": 0}
    # Panels share the provider's calendar; align the share index tz to it.
    tz = getattr(adj.index, "tz", None)
    if tz is not None and shares.index.tz is None:
        shares.index = shares.index.tz_localize(tz)
    return cap_weighted_index(adj, closes["split"], closes["raw"], shares)


__all__ = ["BENCHMARK_BASE", "cap_weighted_benchmark", "cap_weighted_index"]
