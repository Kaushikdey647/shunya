"""Fixed backtest calendar windows and request validation."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from api.backtest_windows import BACKTEST_SIM_START, normalize_backtest_create, sim_end_exclusive
from api.schemas import BacktestCreate, FinTsRequest


def test_normalize_backtest_create_overwrites_window() -> None:
    b = BacktestCreate(
        alpha_id="00000000-0000-0000-0000-000000000000",
        index_code="SP500",
        fin_ts=FinTsRequest(
            start_date="2010-01-01",
            end_date="2011-01-01",
            ticker_list=[],
        ),
    )
    n = normalize_backtest_create(b)
    assert n.fin_ts.start_date == BACKTEST_SIM_START
    assert n.fin_ts.end_date == sim_end_exclusive()


@pytest.mark.parametrize(
    ("now", "end"),
    [
        (datetime(2027, 1, 5, 17, 0), "2027-01-05"),  # today's bars are not stored yet
        (datetime(2027, 1, 5, 21, 0), "2027-01-06"),
        (datetime(2027, 1, 6, 9, 0), "2027-01-06"),
    ],
)
def test_window_ends_at_the_last_session_whose_bars_are_due(now: datetime, end: str) -> None:
    assert sim_end_exclusive(now.replace(tzinfo=ZoneInfo("America/New_York"))) == end


def test_unknown_fin_ts_fields_are_rejected() -> None:
    with pytest.raises(ValidationError, match="bar_spec"):
        BacktestCreate.model_validate(
            {
                "alpha_id": "00000000-0000-0000-0000-000000000000",
                "index_code": "SP500",
                "fin_ts": {"start_date": "2020-01-01", "end_date": "2026-01-01", "bar_spec": {"unit": "DAYS"}},
            }
        )
