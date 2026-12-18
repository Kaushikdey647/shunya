"""Map SEC companyfacts rows to quarterly ``fun.*`` values with point-in-time rules.

Design locks (issue #17):
- Period identity from ``period_start`` / ``period_end`` only (ignore ``fy`` / ``fp``).
- Prefer 3-month duration facts for income concepts; cash-flow quarters via YTD differencing.
- First-known: earliest ``filed`` per (concept, unit, start, end, val); later different val = restatement.
- Visibility: first trading session strictly after ``filed`` (``BDay(1)``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Mapping, Optional, Sequence

import pandas as pd

from ..enums import DurationBucket
from ..time.types import DateLike, to_session_date


# Canonical fun.* column → ordered (taxonomy, concept) fallbacks.
SEC_FIELD_CONCEPTS: dict[str, tuple[tuple[str, str], ...]] = {
    "Revenue": (
        ("us-gaap", "Revenues"),
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("us-gaap", "SalesRevenueNet"),
    ),
    "Net_Income": (
        ("us-gaap", "NetIncomeLoss"),
        ("us-gaap", "ProfitLoss"),
    ),
    "EPS_Diluted": (("us-gaap", "EarningsPerShareDiluted"),),
    "Operating_Cash_Flow": (("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),),
    "Total_Assets": (("us-gaap", "Assets"),),
    "Total_Equity": (
        ("us-gaap", "StockholdersEquity"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    ),
    "Gross_Profit": (("us-gaap", "GrossProfit"),),
    "Operating_Income": (("us-gaap", "OperatingIncomeLoss"),),
    "Assets_Current": (("us-gaap", "AssetsCurrent"),),
    "Liabilities_Current": (("us-gaap", "LiabilitiesCurrent"),),
    "Long_Term_Debt": (
        ("us-gaap", "LongTermDebt"),
        ("us-gaap", "LongTermDebtNoncurrent"),
    ),
    "Short_Term_Debt": (
        ("us-gaap", "ShortTermBorrowings"),
        ("us-gaap", "LongTermDebtCurrent"),
    ),
    "Capex": (("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"),),
    "Shares_Outstanding": (("dei", "EntityCommonStockSharesOutstanding"),),
}

# Columns that are duration facts and must use YTD differencing when only YTD rows exist.
YTD_DIFFERENCE_FIELDS: frozenset[str] = frozenset(
    {"Operating_Cash_Flow", "Capex", "Free_Cash_Flow"}
)

# Instant (balance-sheet / shares) fields — period_start is null.
INSTANT_FIELDS: frozenset[str] = frozenset(
    {
        "Total_Assets",
        "Total_Equity",
        "Assets_Current",
        "Liabilities_Current",
        "Long_Term_Debt",
        "Short_Term_Debt",
        "Shares_Outstanding",
    }
)


@dataclass(frozen=True)
class RawFact:
    """Minimal fact used by derivation (CIK already resolved to ticker upstream)."""

    ticker: str
    taxonomy: str
    concept: str
    unit: str
    period_start: Optional[date]
    period_end: date
    val: float
    filed: date


@dataclass(frozen=True)
class VersionedValue:
    """One value-version for a fiscal period after first-known collapse."""

    period_start: Optional[date]
    period_end: date
    val: float
    first_filed: date
    bucket: Optional[DurationBucket]


def duration_bucket(period_start: Optional[date], period_end: date) -> Optional[DurationBucket]:
    """Label duration from start/end only (not fy/fp). None for instants or odd lengths."""
    if period_start is None:
        return None
    days = (period_end - period_start).days
    if 70 <= days <= 110:
        return DurationBucket.Q
    if 160 <= days <= 200:
        return DurationBucket.YTD6
    if 250 <= days <= 290:
        return DurationBucket.YTD9
    if 350 <= days <= 400:
        return DurationBucket.FY
    return None


def next_session_after(filed: DateLike) -> pd.Timestamp:
    """First business session strictly after ``filed`` (safe rule when ``filed`` is date-only)."""
    d = to_session_date(filed)
    return d + pd.offsets.BDay(1)


def first_known_versions(facts: Sequence[RawFact]) -> list[VersionedValue]:
    """
    Collapse identical (concept already filtered) values to earliest filed; keep restatements.

    Input facts must already share the same (ticker, taxonomy, concept, unit).
    """
    # (start, end, val) -> min filed
    earliest: dict[tuple[Optional[date], date, float], date] = {}
    for f in facts:
        key = (f.period_start, f.period_end, float(f.val))
        prev = earliest.get(key)
        if prev is None or f.filed < prev:
            earliest[key] = f.filed
    out: list[VersionedValue] = []
    for (start, end, val), filed in earliest.items():
        out.append(
            VersionedValue(
                period_start=start,
                period_end=end,
                val=val,
                first_filed=filed,
                bucket=duration_bucket(start, end),
            )
        )
    return out


def _pick_concept_facts(
    facts: Sequence[RawFact],
    concept_chain: Sequence[tuple[str, str]],
) -> list[RawFact]:
    """Return facts for the first concept in the chain that has any rows."""
    by_concept: dict[tuple[str, str], list[RawFact]] = {}
    for f in facts:
        by_concept.setdefault((f.taxonomy, f.concept), []).append(f)
    for key in concept_chain:
        rows = by_concept.get(key)
        if rows:
            return rows
    return []


def _quarter_series_from_versions(versions: Sequence[VersionedValue]) -> list[VersionedValue]:
    """
    Build one value per fiscal quarter end.

    Prefer explicit 3-month (Q) rows. For YTD-difference fields (and when only YTD exists),
    derive Q2/Q3 from successive YTD and Q4 = FY − YTD9 (same start).
    """
    # Prefer latest restatement per (start, end, bucket) by first_filed — caller usually
    # passes all versions; for derivation we want the chronologically latest known value
    # per period key when building the fiscal series structure. Visibility is applied later.
    by_key: dict[tuple[Optional[date], date, Optional[DurationBucket]], VersionedValue] = {}
    for v in versions:
        key = (v.period_start, v.period_end, v.bucket)
        prev = by_key.get(key)
        if prev is None or v.first_filed >= prev.first_filed:
            by_key[key] = v
    rows = list(by_key.values())

    q_rows = [v for v in rows if v.bucket is DurationBucket.Q]
    ytd6 = [v for v in rows if v.bucket is DurationBucket.YTD6]
    ytd9 = [v for v in rows if v.bucket is DurationBucket.YTD9]
    fy = [v for v in rows if v.bucket is DurationBucket.FY]

    by_end: dict[date, VersionedValue] = {v.period_end: v for v in q_rows}

    if not q_rows:
        # No explicit quarters: keep YTD6 as H1 points and difference YTD9/FY.
        for v in ytd6:
            by_end[v.period_end] = v
        ytd6_by_start = {v.period_start: v for v in ytd6 if v.period_start is not None}
        for v9 in ytd9:
            v6 = ytd6_by_start.get(v9.period_start) if v9.period_start else None
            if v6 is None:
                by_end[v9.period_end] = v9
                continue
            by_end[v9.period_end] = VersionedValue(
                period_start=v6.period_end,
                period_end=v9.period_end,
                val=v9.val - v6.val,
                first_filed=max(v9.first_filed, v6.first_filed),
                bucket=DurationBucket.Q,
            )
        ytd9_by_start = {v.period_start: v for v in ytd9 if v.period_start is not None}
        for vf in fy:
            v9 = ytd9_by_start.get(vf.period_start) if vf.period_start else None
            if v9 is None:
                by_end.setdefault(vf.period_end, vf)
                continue
            by_end[vf.period_end] = VersionedValue(
                period_start=v9.period_end,
                period_end=vf.period_end,
                val=vf.val - v9.val,
                first_filed=max(vf.first_filed, v9.first_filed),
                bucket=DurationBucket.Q,
            )
    else:
        # Prefer Q; still keep FY (and prior-year) annual points whose end is not already a Q.
        for vf in fy:
            by_end.setdefault(vf.period_end, vf)

    return sorted(by_end.values(), key=lambda x: x.period_end)


def _difference_ytd_quarters(versions: Sequence[VersionedValue]) -> list[VersionedValue]:
    """Force YTD differencing for cash-flow-like fields (ignore any spurious Q rows)."""
    by_key: dict[tuple[Optional[date], date, Optional[DurationBucket]], VersionedValue] = {}
    for v in versions:
        key = (v.period_start, v.period_end, v.bucket)
        prev = by_key.get(key)
        if prev is None or v.first_filed >= prev.first_filed:
            by_key[key] = v
    rows = list(by_key.values())
    ytd6 = sorted([v for v in rows if v.bucket is DurationBucket.YTD6], key=lambda x: x.period_end)
    ytd9 = sorted([v for v in rows if v.bucket is DurationBucket.YTD9], key=lambda x: x.period_end)
    fy = sorted([v for v in rows if v.bucket is DurationBucket.FY], key=lambda x: x.period_end)
    # Also treat ~3m as Q1 when present
    q = [v for v in rows if v.bucket is DurationBucket.Q]

    out: list[VersionedValue] = []
    out.extend(q)

    ytd6_by_start = {v.period_start: v for v in ytd6 if v.period_start}
    # Q2 = YTD6 − Q1 (same fiscal start) when Q1 exists; else keep YTD6 as cumulative H1
    for v6 in ytd6:
        q1 = None
        if v6.period_start is not None:
            for vq in q:
                if vq.period_start == v6.period_start:
                    q1 = vq
                    break
        if q1 is not None:
            out.append(
                VersionedValue(
                    period_start=q1.period_end,
                    period_end=v6.period_end,
                    val=v6.val - q1.val,
                    first_filed=max(v6.first_filed, q1.first_filed),
                    bucket=DurationBucket.Q,
                )
            )
        else:
            out.append(v6)

    for v9 in ytd9:
        v6 = ytd6_by_start.get(v9.period_start)
        if v6 is None:
            out.append(v9)
            continue
        out.append(
            VersionedValue(
                period_start=v6.period_end,
                period_end=v9.period_end,
                val=v9.val - v6.val,
                first_filed=max(v9.first_filed, v6.first_filed),
                bucket=DurationBucket.Q,
            )
        )

    ytd9_by_start = {v.period_start: v for v in ytd9 if v.period_start}
    for vf in fy:
        v9 = ytd9_by_start.get(vf.period_start)
        if v9 is None:
            out.append(vf)
            continue
        out.append(
            VersionedValue(
                period_start=v9.period_end,
                period_end=vf.period_end,
                val=vf.val - v9.val,
                first_filed=max(vf.first_filed, v9.first_filed),
                bucket=DurationBucket.Q,
            )
        )

    by_end = {v.period_end: v for v in out}
    return sorted(by_end.values(), key=lambda x: x.period_end)


def derive_field_quarters(
    facts: Sequence[RawFact],
    field: str,
    *,
    concept_chain: Sequence[tuple[str, str]] | None = None,
) -> list[VersionedValue]:
    """Map raw facts for one ticker/field to quarterly (or instant) versioned values."""
    chain = concept_chain or SEC_FIELD_CONCEPTS.get(field, ())
    if not chain:
        return []
    picked = _pick_concept_facts(facts, chain)
    if not picked:
        return []
    versions = first_known_versions(picked)
    if field in INSTANT_FIELDS:
        # One version per period_end (instant); ignore duration buckets
        by_end: dict[date, VersionedValue] = {}
        for v in versions:
            prev = by_end.get(v.period_end)
            if prev is None or v.first_filed >= prev.first_filed:
                by_end[v.period_end] = v
        return sorted(by_end.values(), key=lambda x: x.period_end)
    if field in YTD_DIFFERENCE_FIELDS:
        return _difference_ytd_quarters(versions)
    return _quarter_series_from_versions(versions)


def visible_points(versions: Sequence[VersionedValue]) -> list[tuple[pd.Timestamp, float, date]]:
    """``(visible_from, val, period_end)`` for each version (restatements included)."""
    out: list[tuple[pd.Timestamp, float, date]] = []
    for v in versions:
        out.append((next_session_after(v.first_filed), float(v.val), v.period_end))
    return out


def build_periodic_panel(
    facts_by_ticker: Mapping[str, Sequence[RawFact]],
    fields: Sequence[str],
) -> pd.DataFrame:
    """
    Sparse ``(Ticker, Date)`` frame where ``Date`` is visibility (next session after filed).

    When multiple fiscal periods share a visibility date, keep the latest ``period_end``.
    Restatements appear as later dates with updated values for ffill.
    """
    records: list[dict[str, object]] = []
    for ticker, facts in facts_by_ticker.items():
        for field in fields:
            versions = derive_field_quarters(facts, field)
            # Emit each version at its visibility date; for same (ticker, date, field),
            # prefer latest period_end then latest first_filed (already in versions).
            scored: dict[pd.Timestamp, tuple[date, date, float]] = {}
            for v in versions:
                vis = next_session_after(v.first_filed)
                prev = scored.get(vis)
                if prev is None or (v.period_end, v.first_filed) >= (prev[0], prev[1]):
                    scored[vis] = (v.period_end, v.first_filed, float(v.val))
            for vis, (_pe, _ff, val) in scored.items():
                records.append({"Ticker": ticker, "Date": vis, "field": field, "val": val})

    if not records:
        idx = pd.MultiIndex.from_arrays(
            [pd.Index([], dtype=object), pd.DatetimeIndex([], name="Date")],
            names=["Ticker", "Date"],
        )
        return pd.DataFrame(index=idx, columns=list(fields), dtype=float)

    long = pd.DataFrame.from_records(records)
    wide = long.pivot_table(index=["Ticker", "Date"], columns="field", values="val", aggfunc="last")
    wide = wide.reindex(columns=list(fields))
    wide.index = pd.MultiIndex.from_arrays(
        [wide.index.get_level_values("Ticker"), pd.DatetimeIndex(wide.index.get_level_values("Date"))],
        names=["Ticker", "Date"],
    )
    return wide.sort_index()


def derive_ratio_columns(panel: pd.DataFrame) -> pd.DataFrame:
    """Add ratio / derived ``fun.*`` columns from statement columns already on ``panel``."""
    out = panel.copy()
    if "Gross_Profit" in out.columns and "Revenue" in out.columns:
        out["Gross_Margin"] = out["Gross_Profit"] / out["Revenue"]
    if "Operating_Income" in out.columns and "Revenue" in out.columns:
        out["Operating_Margin"] = out["Operating_Income"] / out["Revenue"]
    if "Net_Income" in out.columns and "Total_Assets" in out.columns:
        out["Return_On_Assets"] = out["Net_Income"] / out["Total_Assets"]
    if "Net_Income" in out.columns and "Total_Equity" in out.columns:
        out["Return_On_Equity"] = out["Net_Income"] / out["Total_Equity"]
    if "Assets_Current" in out.columns and "Liabilities_Current" in out.columns:
        out["Current_Ratio"] = out["Assets_Current"] / out["Liabilities_Current"]
    debt = None
    if "Long_Term_Debt" in out.columns or "Short_Term_Debt" in out.columns:
        ltd = out["Long_Term_Debt"] if "Long_Term_Debt" in out.columns else 0.0
        std = out["Short_Term_Debt"] if "Short_Term_Debt" in out.columns else 0.0
        debt = ltd.fillna(0.0) + std.fillna(0.0)
        out["Total_Debt"] = debt
    if debt is not None and "Total_Equity" in out.columns:
        out["Debt_To_Equity"] = debt / out["Total_Equity"]
    if "Operating_Cash_Flow" in out.columns and "Capex" in out.columns:
        # Capex is often reported as positive outflow in XBRL PaymentsToAcquire*
        out["Free_Cash_Flow"] = out["Operating_Cash_Flow"] - out["Capex"].abs()
    return out


def concept_to_field_map() -> dict[tuple[str, str], str]:
    """Reverse map for ingest filtering / debugging: first concept wins per field."""
    out: dict[tuple[str, str], str] = {}
    for field, chain in SEC_FIELD_CONCEPTS.items():
        for key in chain:
            out.setdefault(key, field)
    return out
