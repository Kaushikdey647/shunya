"""Catalog of historical market events used as backtest test cases (Alpaca era, 2016 onward)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

WINDOW_MONTHS = 5


@dataclass(frozen=True, slots=True)
class Scenario:
    """One event; the test window is the event date ± :data:`WINDOW_MONTHS` months."""

    key: str
    label: str
    event: date
    regime: str

    @property
    def start(self) -> date:
        """First reported session (inclusive)."""
        return (pd.Timestamp(self.event) - pd.DateOffset(months=WINDOW_MONTHS)).date()

    @property
    def end(self) -> date:
        """End of the window (exclusive)."""
        return (pd.Timestamp(self.event) + pd.DateOffset(months=WINDOW_MONTHS)).date()


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("brexit_2016", "Brexit vote", date(2016, 6, 24), "shock"),
    Scenario("us_election_2016", "US election 2016", date(2016, 11, 9), "rotation"),
    Scenario("volmageddon_2018", "Volatility spike", date(2018, 2, 5), "shock"),
    Scenario("q4_selloff_2018", "Q4 2018 sell-off", date(2018, 12, 24), "bear"),
    Scenario("quant_rotation_2019", "Momentum to value rotation", date(2019, 9, 9), "rotation"),
    Scenario("covid_crash_2020", "COVID crash", date(2020, 3, 16), "bear"),
    Scenario("vaccine_rotation_2020", "Vaccine news and value rotation", date(2020, 11, 9), "rotation"),
    Scenario("meme_squeeze_2021", "Meme-stock short squeeze", date(2021, 1, 27), "bubble"),
    Scenario("rate_hikes_2022", "Rate-hike bear market", date(2022, 6, 13), "bear"),
    Scenario("svb_2023", "Regional bank failures", date(2023, 3, 10), "shock"),
    Scenario("carry_unwind_2024", "Yen carry unwind", date(2024, 8, 5), "shock"),
    Scenario("tariffs_2025", "US tariff announcement", date(2025, 4, 3), "shock"),
)


def scenario(key: str) -> Scenario:
    """Look up a scenario by key."""
    for s in SCENARIOS:
        if s.key == key:
            return s
    raise KeyError(key)


__all__ = ["SCENARIOS", "WINDOW_MONTHS", "Scenario", "scenario"]
