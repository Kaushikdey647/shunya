"""Closed vocabularies shared by the library, schemas and HTTP API.

All are :class:`~enum.StrEnum`, so members compare equal to (and JSON-serialize as) their
string values; construct from untrusted input with ``Enum(value)``.
"""

from __future__ import annotations

from enum import StrEnum


class DecayMode(StrEnum):
    """How a signal is smoothed through time."""

    EMA = "ema"
    LINEAR = "linear"


class NanPolicy(StrEnum):
    """How non-finite raw scores are handled."""

    STRICT = "strict"
    ZERO_FILL = "zero_fill"


class TemporalMode(StrEnum):
    """Whether decay steps per bar or per elapsed trading time."""

    BAR_STEP = "bar_step"
    ELAPSED_TRADING_TIME = "elapsed_trading_time"


class Neutralization(StrEnum):
    """Cross-sectional neutralization applied after truncation."""

    NONE = "none"
    MARKET = "market"
    GROUP = "group"
    SECTOR = "sector"
    INDUSTRY = "industry"

    @property
    def is_grouped(self) -> bool:
        """True when weights are demeaned within groups rather than across the whole panel."""
        return self in (Neutralization.GROUP, Neutralization.SECTOR, Neutralization.INDUSTRY)


class BreachMode(StrEnum):
    """What a portfolio constraint does when it is violated."""

    RESCALE = "rescale"
    RAISE = "raise"


class OrderSide(StrEnum):
    """Order direction; values match Alpaca and the ``live_orders.side`` column."""

    BUY = "buy"
    SELL = "sell"


class Feed(StrEnum):
    """Alpaca stock bar feed stored in Timescale."""

    SIP = "sip"
    IEX = "iex"


class ExecutionMode(StrEnum):
    """When an alpha's orders fill, and therefore which bar its signal may use.

    ``open``: signal on session T's full daily bar, market-on-open (OPG) fill at T+1's opening auction.
    ``close``: signal on session T's bar as of the pre-close cutoff, market-on-close (CLS) fill at
    T's closing auction.
    """

    OPEN = "open"
    CLOSE = "close"


class Exposure(StrEnum):
    """How much of its capital a strategy invests.

    ``full``: always all of it; scores only decide the split.
    ``signal``: scores are portfolio fractions, and what they leave over stays in cash.
    """

    FULL = "full"
    SIGNAL = "signal"


class BarDataset(StrEnum):
    """Stored bar dataset: full daily bars, or daily bars aggregated up to the pre-close cutoff."""

    DAILY = "daily"
    PRECLOSE = "preclose"


class LiquidityTier(StrEnum):
    """Point-in-time universe: the N most traded stocks (trailing median dollar volume) at a scenario's start."""

    TOP100 = "top100"
    TOP200 = "top200"
    TOP500 = "top500"
    TOP1000 = "top1000"

    @property
    def size(self) -> int:
        """Number of names in the tier."""
        return int(self.value.removeprefix("top"))


class FeatureMode(StrEnum):
    """Feature columns ``FinTs`` builds."""

    FULL = "full"
    OHLCV_ONLY = "ohlcv_only"


class TradingAxisMode(StrEnum):
    """Which calendar ``FinTs`` uses: observed panel dates or the canonical trading calendar."""

    OBSERVED = "observed"
    CANONICAL = "canonical"


class MarketDataMode(StrEnum):
    """How a ``FinTsRequest`` picks its market data provider."""

    AUTO = "auto"
    TIMESCALE = "timescale"
    ALPACA = "alpaca"
    BEST_EFFORT = "best_effort"


class JobStatus(StrEnum):
    """Lifecycle of API backtest and ingest jobs (``api_backtest_jobs`` / ``api_ingest_jobs``)."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class KillLevel(StrEnum):
    """Kill-switch severity: halt new orders, also cancel open ones, or also flatten positions."""

    HALT = "halt"
    CANCEL = "cancel"
    FLATTEN = "flatten"


class ControlState(StrEnum):
    """Kill-switch state in ``live_control``."""

    ARMED = "armed"
    HALTED = "halted"


class BookStatus(StrEnum):
    """``live_books.status``."""

    ACTIVE = "active"
    INACTIVE = "inactive"


class SleeveStatus(StrEnum):
    """``live_sleeves.status``."""

    ACTIVE = "active"
    PAUSED = "paused"
    DRAINING = "draining"
    RETIRED = "retired"


class RunStatus(StrEnum):
    """``live_runs.status`` for one book-session cycle."""

    RUNNING = "running"
    SUBMITTED = "submitted"
    RECONCILING = "reconciling"
    RECONCILED = "reconciled"
    FAILED = "failed"
    SKIPPED = "skipped"


class TickStatus(StrEnum):
    """Overall result of one ``shunya-live tick`` (also written to the heartbeat)."""

    OK = "ok"
    HALTED = "halted"
    ERROR = "error"


class DurationBucket(StrEnum):
    """SEC companyfacts reporting-period bucket."""

    Q = "Q"
    YTD6 = "YTD6"
    YTD9 = "YTD9"
    FY = "FY"


class FundamentalSource(StrEnum):
    """Statement family a fundamental field comes from."""

    INCOME_STATEMENT = "income_statement"
    BALANCE_SHEET_STATEMENT = "balance_sheet_statement"
    CASH_FLOW_STATEMENT = "cash_flow_statement"
    PROFITABILITY_RATIOS = "profitability_ratios"
    LIQUIDITY_RATIOS = "liquidity_ratios"
    SOLVENCY_RATIOS = "solvency_ratios"
    VALUATION_RATIOS = "valuation_ratios"
