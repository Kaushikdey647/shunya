"""Read stored Alpaca daily bars from Timescale as the :class:`MarketDataProvider` contract.

Bars are stored raw (``alpaca_bars_daily``) and adjusted here from the stored per-event factors.
The panel is an **outer join on the Alpaca trading calendar**: a symbol without a bar on a session
(halt, pre-listing, delisted, thin name) gets a NaN row instead of removing that date for the whole
universe. Bars are never filtered by current tradability (survivorship); symbols simply have rows
where Alpaca served bars.

``execution_mode="close"`` reads the pre-close bars instead (OHLCV as of 30 minutes before the close) and adds
the official auction price of the same session as ``FillClose`` / ``FillHigh`` / ``FillLow``. Alphas never see
those three columns.
"""

from __future__ import annotations

from datetime import date
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sqlalchemy import Connection, and_, select

from ...enums import ExecutionMode, Feed
from ...time.types import DateLike
from ..adjustments import AdjustmentEvent, AdjustmentMode, adjust_bars
from ..panel_tensors import FILL_COLUMNS
from ..timeframes import (
    BarIndexPolicy,
    default_bar_index_policy,
    normalize_history_index,
)
from ..market_data.settings import market_data_settings
from shunya.db.engine import connect, database_url
from shunya.db.models import (
    AlpacaBarDaily,
    AlpacaBarPreclose,
    AlpacaCorporateAction as A,
    MarketSession as MS,
    Symbol,
    SymbolDataCoverage as C,
)

_COLUMNS = ["Open", "High", "Low", "Close", "Volume", "VWAP", "TradeCount"]


def read_raw(  # noqa: PLR0913
    conn: Connection,
    tickers: Sequence[str],
    feed: Feed,
    d0: date,
    d1: date,
    mode: ExecutionMode = ExecutionMode.OPEN,
) -> tuple[pd.DataFrame, dict[str, list[AdjustmentEvent]], dict[str, date], pd.DatetimeIndex]:
    """Stored inputs of :func:`assemble_panel` for ``[d0, d1)``: raw bars, factor events, last sessions, calendar."""
    D = AlpacaBarDaily
    B = AlpacaBarPreclose if mode is ExecutionMode.CLOSE else D
    columns = [Symbol.ticker, B.session_date, B.open, B.high, B.low, B.close, B.volume, B.vwap, B.trade_count]
    names = ["ticker", "session_date", *_COLUMNS]
    if mode is ExecutionMode.CLOSE:
        columns += [D.close, D.high, D.low]
        names += FILL_COLUMNS
    bars_stmt = select(*columns).select_from(B).join(Symbol, Symbol.id == B.symbol_id)
    if mode is ExecutionMode.CLOSE:
        bars_stmt = bars_stmt.outerjoin(
            D, and_(D.symbol_id == B.symbol_id, D.session_date == B.session_date, D.feed == B.feed)
        )
    bars_stmt = bars_stmt.where(
        Symbol.ticker.in_(tickers), B.feed == feed, B.session_date >= d0, B.session_date < d1
    ).order_by(B.session_date)
    events_stmt = (
        select(Symbol.ticker, A.ex_date, A.action_type, A.price_factor, A.volume_factor)
        .join(Symbol, Symbol.id == A.symbol_id)
        .where(
            Symbol.ticker.in_(tickers), A.price_factor.is_not(None), A.volume_factor.is_not(None), A.ex_date > d0
        )
    )
    last_stmt = (
        select(Symbol.ticker, C.last_session)
        .join(Symbol, Symbol.id == C.symbol_id)
        .where(Symbol.ticker.in_(tickers), C.feed == feed)
    )
    cal_stmt = (
        select(MS.session_date).where(MS.session_date >= d0, MS.session_date < d1).order_by(MS.session_date)
    )
    bars = pd.DataFrame(conn.execute(bars_stmt).all(), columns=names)
    events: dict[str, list[AdjustmentEvent]] = {}
    for t, ex, atype, pf, vf in conn.execute(events_stmt).all():
        events.setdefault(str(t), []).append(AdjustmentEvent(ex, str(atype), float(pf), float(vf)))
    last = {str(t): ls for t, ls in conn.execute(last_stmt).all()}
    cal = pd.DatetimeIndex(list(conn.execute(cal_stmt).scalars()))
    return bars, events, last, cal


def _blank_invalid_rows(p: pd.DataFrame) -> pd.DataFrame:
    """Rows with a non-finite OHLC or negative volume become all-NaN (a gap), never a partial row."""
    ohlc = p[["Open", "High", "Low", "Close"]].to_numpy(dtype=float)
    vol = p["Volume"].to_numpy(dtype=float)
    bad = ~np.isfinite(ohlc).all(axis=1) | ~(vol >= 0.0)  # NaN volume also counts as bad
    if bad.any():
        p = p.copy()
        p.loc[bad, :] = np.nan
    return p


def assemble_panel(  # noqa: PLR0913
    bars: pd.DataFrame,
    events: Mapping[str, Sequence[AdjustmentEvent]],
    last_session: Mapping[str, date],
    calendar: pd.DatetimeIndex,
    tickers: Sequence[str],
    *,
    adjustment: AdjustmentMode = "all",
) -> pd.DataFrame:
    """Raw long ``bars`` (``ticker``, ``session_date`` + ``_COLUMNS``) → adjusted wide panel on ``calendar``.

    ``RawClose`` keeps the unadjusted close, the price level that was known on the day.

    Events with an ex date after a symbol's last stored bar are ignored, so the latest stored close
    is never scaled. Dates with bars outside ``calendar`` are kept (calendar ∪ observed). Tickers
    without any bar are omitted. A single ticker returns flat columns, several a ``(Ticker, field)``
    MultiIndex.
    """
    if bars.empty:
        return pd.DataFrame()
    bars = bars.assign(session_date=pd.to_datetime(bars["session_date"]))
    grid = pd.DatetimeIndex(calendar).union(pd.DatetimeIndex(bars["session_date"].unique())).sort_values()
    parts: dict[str, pd.DataFrame] = {}
    rows = bars.groupby("ticker", sort=False).indices
    for t in tickers:
        if t not in rows:
            continue
        sub = bars.take(rows[t])
        fields = [c for c in (*_COLUMNS, *FILL_COLUMNS) if c in sub.columns]
        p = sub.set_index("session_date")[fields].astype(float).sort_index()
        p = _blank_invalid_rows(p)
        p["RawClose"] = p["Close"]
        # Today's pre-close bar is newer than the last daily bar, and may already trade ex-dividend.
        cutoff = max(pd.Timestamp(last_session.get(t, p.index.max())), p.index.max())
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
    stored feed to read (default :attr:`MarketDataSettings.stored_feed <shunya.data.market_data.settings.MarketDataSettings>`).
    ``adjustment``: ``all`` (splits, cash dividends, spin-offs), ``split`` or ``raw``.
    ``execution_mode`` picks the bars the signal may see (see the module docstring).
    Requires ``DATABASE_URL`` and the ``timescale`` extra. Never calls an external API.
    """

    def __init__(
        self,
        *,
        dsn: str | None = None,
        feed: Feed | str | None = None,
        adjustment: AdjustmentMode = "all",
        execution_mode: ExecutionMode = ExecutionMode.OPEN,
    ) -> None:
        self._execution_mode = ExecutionMode(execution_mode)
        try:
            self._feed = Feed(feed) if feed else market_data_settings().stored_feed
        except ValueError:
            raise ValueError(f"feed must be one of {[f.value for f in Feed]}, got {feed!r}") from None
        self._dsn = dsn or database_url()
        self._adjustment: AdjustmentMode = adjustment

    def download(
        self,
        ticker_list: list[str],
        start: DateLike,
        end: DateLike,
        *,
        bar_index_policy: BarIndexPolicy | None = None,
    ) -> pd.DataFrame:
        """Adjusted daily panel on the Alpaca calendar; NaN rows mark symbol-sessions without a bar."""
        policy = bar_index_policy if bar_index_policy is not None else default_bar_index_policy()
        if not ticker_list:
            return pd.DataFrame()
        tickers = list(dict.fromkeys(str(t) for t in ticker_list))
        d0, d1 = pd.Timestamp(start).date(), pd.Timestamp(end).date()

        with connect(self._dsn) as conn:
            bars, events, last, cal = read_raw(conn, tickers, self._feed, d0, d1, self._execution_mode)
        out = assemble_panel(bars, events, last, cal, tickers, adjustment=self._adjustment)
        if out.empty:
            return out
        out.index.name = "Date"
        return normalize_history_index(out, policy=policy)
