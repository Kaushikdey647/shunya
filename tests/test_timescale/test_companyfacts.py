"""SEC companyfacts parse + derive traps (no network, no database)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from shunya.data.companyfacts_derive import (
    RawFact,
    derive_field_quarters,
    first_known_versions,
    next_session_after,
    build_periodic_panel,
    duration_bucket,
)
from shunya.data.timescale.companyfacts_sync import parse_companyfacts


def _entry(*, start=None, end, val, accn, filed, fy=2023, fp="Q2", form="10-Q"):
    e = {
        "end": end,
        "val": val,
        "accn": accn,
        "fy": fy,
        "fp": fp,
        "form": form,
        "filed": filed,
    }
    if start is not None:
        e["start"] = start
    return e


# One 10-Q with both 3-month and YTD revenue (same end, same accn) + 10-K comparatives.
SAMPLE_COMPANYFACTS = {
    "cik": "0000320193",
    "entityName": "Apple Inc.",
    "facts": {
        "us-gaap": {
            "Revenues": {
                "units": {
                    "USD": [
                        # 10-Q: quarter + YTD same end/accn
                        _entry(
                            start="2023-04-01",
                            end="2023-06-30",
                            val=81_0,
                            accn="0000320193-23-000077",
                            filed="2023-08-04",
                            fy=2023,
                            fp="Q3",
                        ),
                        _entry(
                            start="2022-10-01",
                            end="2023-06-30",
                            val=300_0,
                            accn="0000320193-23-000077",
                            filed="2023-08-04",
                            fy=2023,
                            fp="Q3",
                        ),
                        # 10-K tagged fy=2023 carries FY2022 + FY2021 comparatives
                        _entry(
                            start="2022-10-01",
                            end="2023-09-30",
                            val=383_0,
                            accn="0000320193-23-000106",
                            filed="2023-11-03",
                            fy=2023,
                            fp="FY",
                            form="10-K",
                        ),
                        _entry(
                            start="2021-10-01",
                            end="2022-09-30",
                            val=394_0,
                            accn="0000320193-23-000106",
                            filed="2023-11-03",
                            fy=2023,
                            fp="FY",
                            form="10-K",
                        ),
                        _entry(
                            start="2020-10-01",
                            end="2021-09-30",
                            val=365_0,
                            accn="0000320193-23-000106",
                            filed="2023-11-03",
                            fy=2023,
                            fp="FY",
                            form="10-K",
                        ),
                    ]
                }
            },
            "NetCashProvidedByUsedInOperatingActivities": {
                "units": {
                    "USD": [
                        # YTD only on 10-Qs
                        _entry(
                            start="2022-10-01",
                            end="2023-03-31",
                            val=100.0,
                            accn="a-q2",
                            filed="2023-05-05",
                            fy=2023,
                            fp="Q2",
                        ),
                        _entry(
                            start="2022-10-01",
                            end="2023-06-30",
                            val=160.0,
                            accn="a-q3",
                            filed="2023-08-04",
                            fy=2023,
                            fp="Q3",
                        ),
                        _entry(
                            start="2022-10-01",
                            end="2023-09-30",
                            val=220.0,
                            accn="a-fy",
                            filed="2023-11-03",
                            fy=2023,
                            fp="FY",
                            form="10-K",
                        ),
                    ]
                }
            },
        }
    },
}


def test_parse_keeps_quarter_and_ytd_same_end_accn() -> None:
    rows = parse_companyfacts(SAMPLE_COMPANYFACTS)
    rev = [r for r in rows if r.concept == "Revenues" and r.period_end == date(2023, 6, 30)]
    assert len(rev) == 2
    starts = {r.period_start for r in rev}
    assert starts == {date(2023, 4, 1), date(2022, 10, 1)}
    assert all(r.accn == "0000320193-23-000077" for r in rev)


def test_duration_buckets_from_start_end_not_fy_fp() -> None:
    assert duration_bucket(date(2023, 4, 1), date(2023, 6, 30)) == "Q"
    assert duration_bucket(date(2022, 10, 1), date(2023, 6, 30)) == "YTD9"
    assert duration_bucket(date(2022, 10, 1), date(2023, 9, 30)) == "FY"
    # Instant
    assert duration_bucket(None, date(2023, 9, 30)) is None


def test_revenue_prefers_quarter_over_ytd() -> None:
    rows = parse_companyfacts(SAMPLE_COMPANYFACTS)
    facts = [
        RawFact(
            ticker="AAPL",
            taxonomy=r.taxonomy,
            concept=r.concept,
            unit=r.unit,
            period_start=r.period_start,
            period_end=r.period_end,
            val=r.val,
            filed=r.filed,
        )
        for r in rows
        if r.concept == "Revenues"
    ]
    q = derive_field_quarters(facts, "Revenue")
    # 3-month row kept; fiscal 2023 yields its fourth quarter. The two earlier years have no nine-month figure,
    # and a full year must not pass for a quarter.
    ends = {v.period_end: v.val for v in q}
    assert ends[date(2023, 6, 30)] == 81_0
    assert ends == {date(2023, 6, 30): 81_0, date(2023, 9, 30): 383_0 - 300_0}


def _income(start: date, end: date, val: float, filed: date) -> RawFact:
    return RawFact("T", "us-gaap", "NetIncomeLoss", "USD", start, end, val, filed)


def _year(*, nine_months: bool) -> list[RawFact]:
    jan = date(2022, 1, 1)
    rows = [
        _income(jan, date(2022, 3, 31), 10.0, date(2022, 5, 1)),
        _income(date(2022, 4, 1), date(2022, 6, 30), 20.0, date(2022, 8, 1)),
        _income(date(2022, 7, 1), date(2022, 9, 30), 30.0, date(2022, 11, 1)),
        _income(jan, date(2022, 12, 31), 100.0, date(2023, 2, 1)),
    ]
    return [*rows, _income(jan, date(2022, 9, 30), 60.0, date(2022, 11, 1))] if nine_months else rows


@pytest.mark.parametrize("nine_months", [True, False])
def test_fourth_quarter_income_is_the_year_minus_nine_months(nine_months: bool) -> None:
    q = derive_field_quarters(_year(nine_months=nine_months), "Net_Income")
    assert [v.val for v in q] == [10.0, 20.0, 30.0, 40.0]
    assert q[-1].first_filed == date(2023, 2, 1)


def test_a_company_that_switches_concepts_keeps_reporting() -> None:
    def row(concept: str, start: date, end: date, val: float) -> RawFact:
        return RawFact("T", "us-gaap", concept, "USD", start, end, val, end)

    q1, q2 = (date(2014, 1, 1), date(2014, 3, 31)), (date(2014, 4, 1), date(2014, 6, 30))
    facts = [row("NetIncomeLoss", *q1, 10.0), row("ProfitLoss", *q1, 11.0), row("ProfitLoss", *q2, 20.0)]
    assert [v.val for v in derive_field_quarters(facts, "Net_Income")] == [10.0, 20.0]


def test_restatement_neither_hides_the_first_value_nor_replaces_a_newer_quarter() -> None:
    q1_start, q1_end = date(2022, 1, 1), date(2022, 3, 31)
    facts = [
        *_year(nine_months=True),
        _income(q1_start, q1_end, 12.0, date(2022, 6, 1)),  # before the next quarter is out: used
        _income(q1_start, q1_end, 15.0, date(2022, 9, 1)),  # after it: too old to matter
    ]
    panel = build_periodic_panel({"T": facts}, ["Net_Income"])["Net_Income"]
    assert list(panel) == [10.0, 12.0, 20.0, 30.0, 40.0]


def test_ocf_ytd_differencing_q3_and_q4() -> None:
    rows = parse_companyfacts(SAMPLE_COMPANYFACTS)
    facts = [
        RawFact(
            ticker="AAPL",
            taxonomy=r.taxonomy,
            concept=r.concept,
            unit=r.unit,
            period_start=r.period_start,
            period_end=r.period_end,
            val=r.val,
            filed=r.filed,
        )
        for r in rows
        if r.concept == "NetCashProvidedByUsedInOperatingActivities"
    ]
    q = derive_field_quarters(facts, "Operating_Cash_Flow")
    by_end = {v.period_end: v.val for v in q}
    # YTD6 kept as H1 point (100); Q3 = 160-100; Q4 = 220-160
    assert by_end[date(2023, 3, 31)] == 100.0
    assert by_end[date(2023, 6, 30)] == 60.0
    assert by_end[date(2023, 9, 30)] == 60.0


def test_first_known_and_restatement() -> None:
    facts = [
        RawFact("T", "us-gaap", "Revenues", "USD", date(2022, 1, 1), date(2022, 12, 31), 100.0, date(2023, 2, 1)),
        # Same value as comparative in later filing — must not move first_filed
        RawFact("T", "us-gaap", "Revenues", "USD", date(2022, 1, 1), date(2022, 12, 31), 100.0, date(2024, 2, 1)),
        # Restatement
        RawFact("T", "us-gaap", "Revenues", "USD", date(2022, 1, 1), date(2022, 12, 31), 90.0, date(2024, 3, 1)),
    ]
    vers = first_known_versions(facts)
    by_val = {v.val: v.first_filed for v in vers}
    assert by_val[100.0] == date(2023, 2, 1)
    assert by_val[90.0] == date(2024, 3, 1)


def test_next_session_after_filed_is_next_bday() -> None:
    # Friday filed → Monday
    assert next_session_after(date(2023, 8, 4)).date() == date(2023, 8, 7)
    assert next_session_after(date(2023, 8, 3)).date() == date(2023, 8, 4)


def test_panel_visibility_skips_filed_session() -> None:
    facts = [
        RawFact(
            "AAPL",
            "us-gaap",
            "Revenues",
            "USD",
            date(2023, 4, 1),
            date(2023, 6, 30),
            81.0,
            date(2023, 8, 4),
        )
    ]
    panel = build_periodic_panel({"AAPL": facts}, ["Revenue"])
    dates = list(panel.index.get_level_values("Date"))
    assert dates == [pd.Timestamp("2023-08-07")]
    assert float(panel.loc[("AAPL", pd.Timestamp("2023-08-07")), "Revenue"]) == 81.0


def test_concept_fallback_order() -> None:
    # Only secondary concept present
    doc = {
        "cik": "1",
        "facts": {
            "us-gaap": {
                "SalesRevenueNet": {
                    "units": {
                        "USD": [
                            _entry(
                                start="2023-01-01",
                                end="2023-03-31",
                                val=10.0,
                                accn="x",
                                filed="2023-05-01",
                            )
                        ]
                    }
                }
            }
        },
    }
    rows = parse_companyfacts(doc)
    facts = [
        RawFact("T", r.taxonomy, r.concept, r.unit, r.period_start, r.period_end, r.val, r.filed)
        for r in rows
    ]
    q = derive_field_quarters(facts, "Revenue")
    assert len(q) == 1 and q[0].val == 10.0
