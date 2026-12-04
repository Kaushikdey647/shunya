"""Read stored Alpaca daily bars from Timescale as the :class:`MarketDataProvider` contract.

Bars are stored raw (``alpaca_bars_daily``) and adjusted here from the stored per-event factors.
The panel is an **outer join on the Alpaca trading calendar**: a symbol without a bar on a session
(halt, pre-listing, delisted, thin name) gets a NaN row instead of removing that date for the whole
universe. Bars are never filtered by current tradability (survivorship); symbols simply have rows
where Alpaca served bars.
"""

from __future__ import annotations

from datetime import date
from typing import Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..adjustments import AdjustmentEvent, AdjustmentMode, adjust_bars
from ..timeframes import (
    BarIndexPolicy,
    BarSpec,
    BarUnit,
    bar_spec_is_intraday,
    default_bar_index_policy,
    default_bar_spec,
    normalize_history_index,
)
from ..market_data.constants import stored_bar_feed
from .dbutil import get_database_url

_COLUMNS = ["Open", "High", "Low", "Close", "Volume", "VWAP", "TradeCount"]
_BARS_SQL = """
SELECT s.ticker, b.session_date, b.open, b.high, b.low, b.close, b.volume, b.vwap, b.trade_count
FROM alpaca_bars_daily b
JOIN symbols s ON s.id = b.symbol_id
WHERE s.ticker = ANY(%s) AND b.feed = %s AND b.session_date >= %s AND b.session_date < %s
ORDER BY b.session_date
"""
_EVENTS_SQL = """
SELECT s.ticker, a.ex_date, a.action_type, a.price_factor, a.volume_factor
FROM alpaca_corporate_actions a
JOIN symbols s ON s.id = a.symbol_id
WHERE s.ticker = ANY(%s) AND a.price_factor IS NOT NULL AND a.volume_factor IS NOT NULL AND a.ex_date > %s
"""
_LAST_SESSION_SQL = """
SELECT s.ticker, c.last_session
FROM symbol_data_coverage c
JOIN symbols s ON s.id = c.symbol_id
WHERE s.ticker = ANY(%s) AND c.feed = %s
"""
_CALENDAR_SQL = "SELECT session_date FROM market_sessions WHERE session_date >= %s AND session_date < %s ORDER BY 1"


def _blank_invalid_rows(p: pd.DataFrame) -> pd.DataFrame:
    """Rows with a non-finite OHLC or negative volume become all-NaN (a gap), never a partial row."""
    ohlc = p[["Open", "High", "Low", "Close"]].to_numpy(dtype=float)
    vol = p["Volume"].to_numpy(dtype=float)
    bad = ~np.isfinite(ohlc).all(axis=1) | ~(vol >= 0.0)  # NaN volume also counts as bad
    if bad.any():
        p = p.copy()
        p.loc[bad, :] = np.nan
    return p


def assemble_panel(
    bars: pd.DataFrame,
    events: Mapping[str, Sequence[AdjustmentEvent]],
    last_session: Mapping[str, date],
    calendar: pd.DatetimeIndex,
    tickers: Sequence[str],
    *,
    adjustment: AdjustmentMode = "all",
) -> pd.DataFrame:
    """Raw long ``bars`` (``ticker``, ``session_date`` + ``_COLUMNS``) → adjusted wide panel on ``calendar``.

    Events with an ex date after a symbol's last stored bar are ignored, so the latest stored close
    is never scaled. Dates with bars outside ``calendar`` are kept (calendar ∪ observed). Tickers
    without any bar are omitted. A single ticker returns flat columns, several a ``(Ticker, field)``
    MultiIndex.
    """
    if bars.empty:
        return pd.DataFrame()
    bars = bars.assign(session_date=pd.to_datetime(bars["session_date"]))
    grid = pd.DatetimeIndex(calendar).union(pd.DatetimeIndex(bars["session_date"].unique())).sort_values()
    parts: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        sub = bars.loc[bars["ticker"] == t]
        if sub.empty:
            continue
        p = sub.set_index("session_date")[_COLUMNS].astype(float).sort_index()
        p = _blank_invalid_rows(p)
        cutoff = pd.Timestamp(last_session.get(t, p.index.max()))
        evs = [e for e in events.get(t, ()) if pd.Timestamp(e.ex_date) <= cutoff]
        parts[t] = adjust_bars(p, evs, adjustment).reindex(grid)
    if not parts:
        return pd.DataFrame()
    if len(parts) == 1 and len(tickers) == 1:
        return next(iter(parts.values()))
    out = pd.concat(parts, axis=1)
    out.columns = out.columns.set_names(["Ticker", None])
    return out


class TimescaleAlpacaProvider:
    """Default backtest source: adjusted daily bars (``Open High Low Close Volume VWAP TradeCount``) from the DB.

    Daily bars only. ``end`` is exclusive. ``feed`` selects which
    stored feed to read (default :func:`~shunya.data.market_data.constants.stored_bar_feed`).
    ``adjustment``: ``all`` (splits + cash dividends), ``split`` or ``raw``.
    Requires ``DATABASE_URL`` and the ``timescale`` extra. Never calls an external API.
    """

    def __init__(
        self,
        *,
        dsn: Optional[str] = None,
        feed: Optional[str] = None,
        adjustment: AdjustmentMode = "all",
    ) -> None:
        feed = feed or stored_bar_feed()
        if feed not in ("sip", "iex"):
            raise ValueError(f"feed must be 'sip' or 'iex', got {feed!r}")
        self._dsn = dsn or get_database_url()
        self._feed = feed
        self._adjustment: AdjustmentMode = adjustment

    def download(
        self,
        ticker_list: List[str],
        start: Union[str, pd.Timestamp],
        end: Union[str, pd.Timestamp],
        *,
        bar_spec: Optional[BarSpec] = None,
        bar_index_policy: Optional[BarIndexPolicy] = None,
    ) -> pd.DataFrame:
        """Adjusted daily panel on the Alpaca calendar; NaN rows mark symbol-sessions without a bar."""
        try:
            import psycopg
        except ModuleNotFoundError as exc:
            raise ImportError("Install the timescale extra: pip install 'shunya-py[timescale]'") from exc

        spec = bar_spec if bar_spec is not None else default_bar_spec()
        if bar_spec_is_intraday(spec) or spec != BarSpec(BarUnit.DAYS, 1):
            raise ValueError("TimescaleAlpacaProvider serves daily bars only (BarSpec(DAYS, 1)).")
        policy = bar_index_policy if bar_index_policy is not None else default_bar_index_policy()
        if not ticker_list:
            return pd.DataFrame()
        tickers = list(dict.fromkeys(str(t) for t in ticker_list))
        d0, d1 = pd.Timestamp(start).date(), pd.Timestamp(end).date()

        with psycopg.connect(self._dsn) as conn, conn.cursor() as cur:
            cur.execute(_BARS_SQL, (tickers, self._feed, d0, d1))
            rows = cur.fetchall()
            cur.execute(_EVENTS_SQL, (tickers, d0))
            ev_rows = cur.fetchall()
            cur.execute(_LAST_SESSION_SQL, (tickers, self._feed))
            last = {str(t): ls for t, ls in cur.fetchall()}
            cur.execute(_CALENDAR_SQL, (d0, d1))
            cal = pd.DatetimeIndex([r[0] for r in cur.fetchall()])

        bars = pd.DataFrame(rows, columns=["ticker", "session_date"] + _COLUMNS)
        events: Dict[str, List[AdjustmentEvent]] = {}
        for t, ex, atype, pf, vf in ev_rows:
            events.setdefault(str(t), []).append(AdjustmentEvent(ex, str(atype), float(pf), float(vf)))
        out = assemble_panel(bars, events, last, cal, tickers, adjustment=self._adjustment)
        if out.empty:
            return out
        out.index.name = "Date"
        return normalize_history_index(out, spec, policy=policy)
