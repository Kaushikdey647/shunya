"""Fixed backtest calendar windows and tune-only result trimming."""

from __future__ import annotations

import pandas as pd

from api.backtest_windows import (
    BACKTEST_SIM_END_EXCLUSIVE,
    BACKTEST_SIM_START,
    BACKTEST_TEST_START,
    normalize_backtest_create,
)
from api.result_tune_filter import apply_tune_only_to_finbt_results
from api.schemas.models import BacktestCreate, FinTsRequest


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
    assert n.fin_ts.end_date == BACKTEST_SIM_END_EXCLUSIVE


def test_stored_payload_with_legacy_bar_spec_still_validates() -> None:
    """Jobs persisted before bar_spec was removed re-validate in the runner."""
    stored = {
        "alpha_id": "00000000-0000-0000-0000-000000000000",
        "index_code": "SP500",
        "fin_ts": {
            "start_date": "2020-01-01",
            "end_date": "2026-01-01",
            "ticker_list": [],
            "bar_spec": {"unit": "DAYS", "step": 1},
        },
    }
    b = BacktestCreate.model_validate(stored)
    assert "bar_spec" not in b.fin_ts.model_dump()


def test_apply_tune_only_trims_rows_before_test_start() -> None:
    idx = pd.date_range("2024-06-01", periods=400, freq="D")
    eq = pd.DataFrame({"Equity": range(len(idx))}, index=idx)
    raw = {
        "equity_curve": eq,
        "turnover_history": pd.DataFrame(),
        "target_history": [],
        "group_exposure_history": [],
        "metrics": {"bar_unit": "DAYS", "bar_step": 1, "start_value": 100_000.0},
    }
    out = apply_tune_only_to_finbt_results(raw, include_test=False)
    assert len(out["equity_curve"]) < len(eq)
    assert out["equity_curve"].index.max() < pd.Timestamp(BACKTEST_TEST_START)


def test_apply_tune_only_noop_when_include_test() -> None:
    idx = pd.date_range("2024-06-01", periods=10, freq="D")
    eq = pd.DataFrame({"Equity": [1.0] * 10}, index=idx)
    raw = {
        "equity_curve": eq,
        "turnover_history": pd.DataFrame(),
        "target_history": [],
        "group_exposure_history": [],
        "metrics": {"bar_unit": "DAYS", "bar_step": 1},
    }
    out = apply_tune_only_to_finbt_results(raw, include_test=True)
    assert len(out["equity_curve"]) == len(eq)
