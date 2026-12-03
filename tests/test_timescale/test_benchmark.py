"""Cap-weighted synthetic benchmark weighting (no database)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shunya.data.timescale.benchmark import cap_weighted_index

D = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])


def _frame(**cols: list[float]) -> pd.DataFrame:
    return pd.DataFrame(cols, index=D, dtype=float)


def test_previous_session_cap_weights() -> None:
    close = _frame(A=[10, 11, 11, 11], B=[20, 20, 22, 22])
    shares = pd.DataFrame({"A": [300.0], "B": [100.0]}, index=pd.DatetimeIndex(["2023-12-01"]))
    level, stats = cap_weighted_index(close, close, close, shares)
    # Day 2: caps A=3000, B=2000 → 0.6 × 10% = 6%. Day 3: caps A=3300, B=2000 → (2000/5300) × 10%.
    r = level.pct_change().to_numpy()
    assert level.iloc[0] == pytest.approx(100.0)
    assert r[1] == pytest.approx(0.06)
    assert r[2] == pytest.approx(0.1 * 2000 / 5300)
    assert r[3] == pytest.approx(0.0)
    assert stats["n_members_with_shares"] == 2


def test_split_after_filing_keeps_caps_consistent() -> None:
    # A: 2-for-1 split ex 2024-01-04; shares (100) filed before the split, in pre-split units.
    raw = _frame(A=[10, 10, 5, 5], B=[10, 10, 10, 11])
    split = _frame(A=[5, 5, 5, 5], B=[10, 10, 10, 11])  # back-adjusted to latest units
    shares = pd.DataFrame({"A": [100.0], "B": [100.0]}, index=pd.DatetimeIndex(["2023-12-01"]))
    level, _ = cap_weighted_index(split, split, raw, shares)
    # True caps: A = 100 × 10 = 1000 before, 200 × 5 = 1000 after; B = 1000 → B weight 0.5 on day 4.
    assert level.pct_change().iloc[3] == pytest.approx(0.05)


def test_members_without_shares_or_bar_are_excluded() -> None:
    close = _frame(A=[10, 11, np.nan, 12], B=[10, 10, 10, 10], C=[10, 20, 20, 20])
    shares = pd.DataFrame({"A": [100.0], "B": [100.0]}, index=pd.DatetimeIndex(["2023-12-01"]))
    level, stats = cap_weighted_index(close, close, close, shares)
    r = level.pct_change().to_numpy()
    assert r[1] == pytest.approx(0.05)  # C (no shares) ignored despite +100%
    assert r[2] == pytest.approx(0.0)  # A has no bar → only B
    assert r[3] == pytest.approx(0.0)  # A's return after the gap is NaN → only B
    assert stats["n_members_with_shares"] == 2


def test_shares_visible_mid_window_and_none_before() -> None:
    close = _frame(A=[10, 11, 12, 12])
    shares = pd.DataFrame({"A": [100.0]}, index=pd.DatetimeIndex(["2024-01-03"]))
    level, stats = cap_weighted_index(close, close, close, shares)
    r = level.pct_change().to_numpy()
    assert r[1] == pytest.approx(0.0)  # no cap visible on 01-02
    assert r[2] == pytest.approx(12 / 11 - 1)
    assert stats["n_sessions_unweighted"] == 1
