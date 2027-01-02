"""Fixed tune / test calendar windows for HTTP backtests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from api.schemas import BacktestCreate
from shunya.data.timescale.alpaca_write import last_closed_date

# OHLCV and FinTs use [start, end) semantics (end exclusive).
BACKTEST_SIM_START = "2016-01-01"
# The scheduler stores a session about 3.5 hours after its close. Until then a backtest ends one session earlier:
# with bars of only some symbols, the others would look delisted on the last day.
BARS_DUE_AFTER_CLOSE = timedelta(hours=4)
# First instant in the "test" slice; tune-only results exclude this date onward.
BACKTEST_TEST_START = "2025-01-01"


def sim_end_exclusive(now: datetime | None = None) -> str:
    """The day after the last session whose bars should be stored by ``now``."""
    settled = last_closed_date((now or datetime.now(UTC)) - BARS_DUE_AFTER_CLOSE)
    return (settled + timedelta(days=1)).isoformat()


def normalize_backtest_create(body: BacktestCreate) -> BacktestCreate:
    """Force the simulation window; ignore client-supplied dates."""
    ft = body.fin_ts.model_copy(
        update={
            "start_date": BACKTEST_SIM_START,
            "end_date": sim_end_exclusive(),
        }
    )
    return body.model_copy(update={"fin_ts": ft})
