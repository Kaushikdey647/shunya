"""FinTS panel builder: OHLCV download, alignment, features, and QA diagnostics."""
from __future__ import annotations

from typing import Literal
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..enums import ExecutionMode, TradingAxisMode
from ..time.types import DateLike, DateRange, to_session_date
from .fints_config import FinTsConfig
from .fundamentals import (
    FundamentalDataProvider,
    align_fundamental_panel_to_panel_index,
    validate_fundamental_fields,
)
from .panel_align import PanelAlignReport, PanelQADiagnostics, align_panel, qa_diagnostics
from .panel_features import (
    assemble_panel,
    attach_classifications,
    check_feature_history,
    validate_provider_output,
)
from .panel_tensors import FILL_COLUMNS, ContextOhlcvTensorBundle, build_tensor_bundle
from .providers import MarketDataProvider
from .timeframes import (
    US_EQUITIES_SESSION_SECONDS,
    BarIndexPolicy,
    build_trading_calendar,
    default_bar_index_policy,
    trading_time_distance,
)
from .validation import bounds_for_validation, validate_core_ohlcv_coverage

__all__ = ["ContextOhlcvTensorBundle", "PanelAlignReport", "PanelQADiagnostics", "FinTs"]


class FinTs:
    """
    Load OHLCV from a required :class:`~shunya.data.providers.MarketDataProvider`
    (:class:`~shunya.data.timescale.alpaca_provider.TimescaleAlpacaProvider` for backtests) and attach technical / stationary features.

    Bars are daily (one per trading session); in ``execution_mode="close"`` they stop at the pre-close cutoff. ``config`` (:class:`FinTsConfig`) sets the
    dates, tickers, strictness, feature mode and fundamentals to attach.

    **Gaps:** an all-NaN row for a symbol on a session is a gap (halt, pre-listing, delisting),
    kept as NaN so every calendar date survives. See
    :func:`~shunya.data.validation.validate_core_ohlcv_coverage` for the strict checks.

    Raw ``Open``, ``High``, ``Low``, ``Close``, and ``Volume`` are kept on the frame and
    are the first columns in :obj:`shunya.utils.indicators.STRATEGY_FEATURES`
    for :class:`shunya.algorithm.finstrat.FinStrat` panels.

    The panel index level named ``Date`` holds the **session label** (midnight in
    ``bar_index_policy.timezone``).

    ``bar_index_policy`` defaults to NY session clock with a naive index; pass
    ``BarIndexPolicy(timezone="UTC")`` (and optionally ``daily_anchor="utc"`` for dailies)
    for legacy UTC-naive panels.
    """

    execution_mode: ExecutionMode = ExecutionMode.OPEN

    def __init__(
        self,
        config: FinTsConfig,
        market_data: MarketDataProvider,
        *,
        classifications: Mapping[str, Mapping[str, str]] | None = None,
        fundamental_data: FundamentalDataProvider | None = None,
        bar_index_policy: BarIndexPolicy | None = None,
    ) -> None:
        self.config = config
        self.start_date = config.start_date
        self.end_date = config.end_date
        self.ticker_list = list(config.ticker_list)

        self._bar_index_policy: BarIndexPolicy = (
            bar_index_policy
            if bar_index_policy is not None
            else default_bar_index_policy()
        )
        self._aligned_calendar: pd.DatetimeIndex | None = None
        self._context_ohlcv_tensor_cache: ContextOhlcvTensorBundle | None = None
        self._fundamental_feature_columns: tuple[str, ...] = tuple()
        self._strict_provider_universe = config.strict_provider_universe
        self._strict_ohlcv = config.strict_ohlcv
        self._strict_empty = config.strict_empty
        self._trading_axis_mode = config.trading_axis_mode
        self._strict_trading_grid = config.strict_trading_grid
        self._feature_mode = config.feature_mode
        self.execution_mode = config.execution_mode

        raw = market_data.download(
            self.ticker_list,
            self.start_date,
            self.end_date,
            bar_index_policy=self._bar_index_policy,
        )
        validate_provider_output(raw)
        fields = raw.columns.get_level_values(-1)
        if self.execution_mode is ExecutionMode.CLOSE and not raw.empty and not set(FILL_COLUMNS) <= set(fields):
            raise ValueError("execution_mode='close' needs a provider that serves pre-close bars (stored Alpaca bars)")
        validate_core_ohlcv_coverage(
            raw,
            ticker_list=self.ticker_list,
            strict_provider_universe=self._strict_provider_universe,
            strict_ohlcv=self._strict_ohlcv,
            strict_empty=self._strict_empty,
            bar_index_policy=self._bar_index_policy,
            strict_trading_grid=self._strict_trading_grid,
        )
        self.df = assemble_panel(
            raw, self.ticker_list, mode=self._feature_mode, strict_provider_universe=self._strict_provider_universe
        )
        check_feature_history(self.df, self._feature_mode, config.require_history_bars)
        attach_classifications(
            self.df,
            {str(t): dict(v) for t, v in (classifications or {}).items()},
            single_ticker=self.ticker_list[0] if self.ticker_list else "",
        )
        if config.attach_fundamentals:
            if fundamental_data is None:
                raise ValueError("attach_fundamentals=True requires fundamental_data (e.g. SecCompanyfactsFundamentalProvider())")
            fund_provider = fundamental_data
            self._attach_fundamentals(
                fund_provider,
                fields=config.fundamental_fields,
                quarterly=True,
                append_columns=False,
                column_suffix="",
            )
            if config.attach_fundamentals_annual:
                self._attach_fundamentals(
                    fund_provider,
                    fields=config.fundamental_fields,
                    quarterly=False,
                    append_columns=True,
                    column_suffix="_Annual",
                )

    @property
    def bar_index_policy(self) -> BarIndexPolicy:
        """Normalization used for the panel index (see :class:`~shunya.data.timeframes.BarIndexPolicy`)."""
        return self._bar_index_policy

    @property
    def trading_axis_mode(self) -> TradingAxisMode:
        """Default time axis mode used by calendar/lag helpers."""
        return self._trading_axis_mode

    @property
    def fundamental_feature_columns(self) -> tuple[str, ...]:
        """Attached time-varying fundamental columns that are safe to expose in ``AlphaContext``."""
        return self._fundamental_feature_columns

    @property
    def aligned_calendar(self) -> pd.DatetimeIndex | None:
        """Shared session calendar set by :meth:`align_universe`, or ``None`` before alignment."""
        return self._aligned_calendar

    def _attach_fundamentals(
        self,
        provider: FundamentalDataProvider,
        *,
        fields: Sequence[str] | None = None,
        quarterly: bool = True,
        append_columns: bool = False,
        column_suffix: str = "",
    ) -> None:
        if not isinstance(self.df, pd.DataFrame) or self.df.empty:
            return
        specs = validate_fundamental_fields(fields)
        requested = [spec.column for spec in specs]
        periodic = provider.fetch(
            self.ticker_list,
            self.start_date,
            self.end_date,
            fields=requested,
            quarterly=quarterly,
        )
        if not isinstance(periodic, pd.DataFrame):
            raise TypeError(
                f"fundamental_data.fetch(...) must return pandas.DataFrame, got {type(periodic)!r}"
            )
        if periodic.empty:
            aligned = pd.DataFrame(index=self.df.index, columns=requested, dtype=float)
        else:
            aligned = align_fundamental_panel_to_panel_index(periodic, self.df.index)
        aligned = aligned.reindex(self.df.index)
        missing = [col for col in requested if col not in aligned.columns]
        for col in missing:
            aligned[col] = np.nan
        out_cols = [f"{c}{column_suffix}" for c in requested] if column_suffix else requested
        for src, dst in zip(requested, out_cols, strict=False):
            self.df[dst] = pd.to_numeric(aligned[src], errors="coerce").to_numpy(dtype=float)
        if append_columns:
            self._fundamental_feature_columns = tuple(self._fundamental_feature_columns) + tuple(out_cols)
        else:
            self._fundamental_feature_columns = tuple(out_cols)
        self._invalidate_context_ohlcv_tensor_cache()

    def _require_nonempty_df(self) -> None:
        if not isinstance(self.df, pd.DataFrame) or self.df.empty:
            raise ValueError("No data loaded; dataframe is empty.")

    def get_trading_calendar(
        self, *, mode: TradingAxisMode | None = None
    ) -> pd.DatetimeIndex:
        """
        Ordered session labels for the panel.

        After :meth:`align_universe`, returns the intersection calendar shared by all
        tickers. Before alignment, returns the sorted **union** of bar timestamps
        in the index.
        """
        self._require_nonempty_df()
        use_mode = mode if mode is not None else self._trading_axis_mode
        if use_mode not in tuple(TradingAxisMode):
            raise ValueError(f"mode must be 'observed' or 'canonical', got {use_mode!r}")
        if use_mode == TradingAxisMode.CANONICAL:
            return build_trading_calendar(
                self.start_date,
                self.end_date,
                policy=self._bar_index_policy,
            )
        if self._aligned_calendar is not None:
            return self._aligned_calendar
        df = self.df
        level = df.index.get_level_values("Date") if isinstance(df.index, pd.MultiIndex) else df.index
        raw = pd.DatetimeIndex(pd.to_datetime(level))
        return pd.DatetimeIndex(raw.normalize().unique()).sort_values()

    def _invalidate_context_ohlcv_tensor_cache(self) -> None:
        self._context_ohlcv_tensor_cache = None

    def get_or_build_context_ohlcv_tensor_bundle(self) -> ContextOhlcvTensorBundle | None:
        """
        Lazily materialize a dense (time × ticker) tensor view of OHLCV, VWAP, TradeCount
        (+ fundamental columns). ``TradeCount`` is NaN when the provider does not report it.

        Returns ``None`` when the panel is not a non-empty ``(Ticker, Date)`` MultiIndex
        (``FinStrat`` / ``FinBT`` then raise). The cache is cleared when :meth:`align_universe`
        mutates the frame or when fundamentals are (re)attached.
        """
        if self._context_ohlcv_tensor_cache is not None:
            return self._context_ohlcv_tensor_cache
        df = self.df
        if not isinstance(df, pd.DataFrame) or df.empty or tuple(df.index.names) != ("Ticker", "Date"):
            return None
        cal = self.get_trading_calendar(mode=TradingAxisMode.OBSERVED).sort_values()
        if len(cal) == 0 or not self.ticker_list:
            return None
        self._context_ohlcv_tensor_cache = build_tensor_bundle(
            df, cal, self.ticker_list, self.fundamental_feature_columns
        )
        return self._context_ohlcv_tensor_cache

    def trading_distance(
        self,
        start: DateLike,
        end: DateLike,
        *,
        mode: TradingAxisMode = TradingAxisMode.CANONICAL,
    ) -> tuple[int, float]:
        """
        Trading-time distance between two timestamps as ``(bar_steps, trading_seconds)``.

        ``mode='canonical'`` uses the canonical US-equities grid, while
        ``mode='observed'`` measures distance on the panel's observed calendar.
        """
        if mode == TradingAxisMode.CANONICAL:
            return trading_time_distance(start, end, policy=self._bar_index_policy)
        if mode != TradingAxisMode.OBSERVED:
            raise ValueError(f"mode must be 'observed' or 'canonical', got {mode!r}")
        t0 = pd.Timestamp(start)
        t1 = pd.Timestamp(end)
        sign = 1
        if t1 < t0:
            t0, t1 = t1, t0
            sign = -1
        cal = self.get_trading_calendar(mode=TradingAxisMode.OBSERVED).sort_values()
        p0 = int(cal.searchsorted(t0, side="left"))
        p1 = int(cal.searchsorted(t1, side="left"))
        if p0 >= len(cal) or cal[p0] != t0:
            raise ValueError(f"start timestamp {t0!s} is not on observed trading calendar")
        if p1 >= len(cal) or cal[p1] != t1:
            raise ValueError(f"end timestamp {t1!s} is not on observed trading calendar")
        bars = (p1 - p0) * sign
        return bars, float(bars) * US_EQUITIES_SESSION_SECONDS

    def align_universe(
        self,
        required_columns: Sequence[str],
        *,
        start: DateLike | None = None,
        end: DateLike | None = None,
        reference_ticker: str | None = None,
        on_bad_ticker: Literal["drop", "raise"] = "drop",
    ) -> PanelAlignReport:
        """
        Restrict ``df`` and ``ticker_list`` to tickers that have **finite** values in
        ``required_columns`` on every date in a **common** calendar (intersection of
        dates per ticker in ``[start, end]``, optionally clipped to ``reference_ticker``'s
        dates).

        Mutates ``self.df``, ``self.ticker_list``, and sets ``_aligned_calendar``.
        """
        self._require_nonempty_df()
        window = DateRange.of(
            start if start is not None else self.start_date,
            end if end is not None else self.end_date,
        )
        t0, t1 = bounds_for_validation(window, self._bar_index_policy)
        self.df, report = align_panel(
            self.df,
            self.ticker_list,
            required_columns,
            t0=t0,
            t1=t1,
            reference_ticker=reference_ticker,
            on_bad_ticker=on_bad_ticker,
        )
        self.ticker_list = list(report.kept_tickers)
        self._aligned_calendar = report.calendar
        self._invalidate_context_ohlcv_tensor_cache()
        return report

    def execution_lag_calendar_date(
        self,
        execution_date: DateLike,
        *,
        lag: int,
        calendar_mode: TradingAxisMode | None = None,
    ) -> pd.Timestamp:
        """
        Map execution **bar time** to the signal bar ``lag`` steps earlier on
        :meth:`get_trading_calendar`.

        ``lag`` counts **bars** (prior trading sessions) on the panel calendar.
        ``lag == 1`` means use the prior bar's features for this execution bar.
        """
        if lag < 0:
            raise ValueError("lag must be non-negative")
        dt = to_session_date(execution_date)
        cal = self.get_trading_calendar(mode=calendar_mode).sort_values()
        if lag == 0:
            pos = int(cal.searchsorted(dt, side="left"))
            if pos >= len(cal) or cal[pos] != dt:
                raise ValueError(f"execution_date {dt} not on trading calendar")
            return pd.Timestamp(cal[pos])
        pos = int(cal.searchsorted(dt, side="left"))
        if pos >= len(cal) or cal[pos] != dt:
            raise ValueError(f"execution_date {dt} not on trading calendar")
        sig_pos = pos - lag
        if sig_pos < 0:
            raise ValueError(
                f"lag={lag} would read before calendar start {cal[0]} for execution {dt}"
            )
        return pd.Timestamp(cal[sig_pos])

    def qa_diagnostics(
        self,
        *,
        as_of: DateLike | None = None,
        max_stale_days: int = 7,
    ) -> PanelQADiagnostics:
        """Panel QA checks for research and pre-trade validation (see :func:`~.panel_align.qa_diagnostics`)."""
        self._require_nonempty_df()
        return qa_diagnostics(
            self.df, as_of=pd.Timestamp(as_of) if as_of is not None else None, max_stale_days=max_stale_days
        )
