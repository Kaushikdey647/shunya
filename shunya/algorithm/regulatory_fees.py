"""Regulatory fees on US stock sales, by trade date (they are passed through by Alpaca).

Rates change a few times a year; add a row when the SEC or FINRA publishes a new one:

* SEC Section 31 fee, dollars per dollar sold: https://www.sec.gov/rules-regulations/fee-rate-advisories
* FINRA Trading Activity Fee (TAF), dollars per share sold with a cap per trade:
  https://www.finra.org/rules-guidance/rulebooks/corporate-organization/section-1-member-regulatory-fees
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

# (first trade date, dollars per million sold)
SEC_FEE_PER_MILLION = (
    ("2015-02-14", 18.40),
    ("2016-02-16", 21.80),
    ("2017-07-04", 23.10),
    ("2018-05-22", 13.00),
    ("2019-04-16", 20.70),
    ("2020-02-18", 22.10),
    ("2021-02-25", 5.10),
    ("2022-05-14", 22.90),
    ("2023-02-27", 8.00),
    ("2024-05-22", 27.80),
    ("2025-05-14", 0.00),
    ("2026-04-04", 20.60),
)
# (first trade date, dollars per share, cap per trade)
TAF_PER_SHARE = (
    ("2012-07-01", 0.000119, 5.95),
    ("2022-01-01", 0.000130, 6.49),
    ("2023-01-01", 0.000145, 7.27),
    ("2024-01-01", 0.000166, 8.30),
    ("2026-01-01", 0.000195, 9.79),
)


class FeeSchedule(NamedTuple):
    """Per-date sell-side fees: ``sec`` (fraction of value), ``taf`` ($/share) and ``taf_cap`` ($/trade)."""

    sec: np.ndarray
    taf: np.ndarray
    taf_cap: np.ndarray


def fee_schedule(dates: pd.DatetimeIndex) -> FeeSchedule:
    """Fees in force on each trade date (the earliest row also covers anything before it)."""

    def _row(first_dates: list[str]) -> np.ndarray:
        starts = pd.DatetimeIndex(first_dates)
        return np.clip(starts.searchsorted(dates.tz_localize(None), side="right") - 1, 0, None)

    sec = np.array([r[1] for r in SEC_FEE_PER_MILLION])[_row([r[0] for r in SEC_FEE_PER_MILLION])] / 1e6
    row = _row([r[0] for r in TAF_PER_SHARE])
    return FeeSchedule(
        sec, np.array([r[1] for r in TAF_PER_SHARE])[row], np.array([r[2] for r in TAF_PER_SHARE])[row]
    )
