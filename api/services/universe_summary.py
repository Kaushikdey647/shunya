"""Universe summary DTO: aggregate classifications and market caps (no SQL)."""

from __future__ import annotations

import statistics
from typing import Optional

from api.repositories.universes import UniverseSummaryInputs, fetch_universe_summary_inputs
from api.schemas import UniverseBreakdownSlice, UniverseSummaryOut


def _counted_label(label: Optional[str], key: Optional[str]) -> bool:
    """A classification counts in a breakdown unless its key is blank or its label is a placeholder."""
    if not (key or "").strip():
        return False
    return (label or "").strip().lower() not in ("", "other", "unknown")


def _breakdown(counts: dict[str, int]) -> list[UniverseBreakdownSlice]:
    """Label counts as slices with their share of the total."""
    denom = sum(counts.values()) or 1
    return [
        UniverseBreakdownSlice(label=k, count=v, fraction=round(v / denom, 6))
        for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


def build_universe_summary(raw: UniverseSummaryInputs) -> UniverseSummaryOut:
    """Turn fetched class rows + caps into :class:`UniverseSummaryOut`."""
    if raw.member_count == 0:
        return UniverseSummaryOut(
            member_count=0,
            classified_for_breakdown_count=0,
            sector_breakdown=[],
            industry_breakdown=[],
            market_cap_coverage_count=0,
            median_market_cap=None,
        )

    sector_counts: dict[str, int] = {}
    industry_counts: dict[str, int] = {}
    for r in raw.class_rows:
        sector = r.sector or "Unknown"
        industry = r.industry or r.sic or "Unknown"
        if _counted_label(sector, r.sector):
            sector_counts[sector] = sector_counts.get(sector, 0) + 1
        if _counted_label(industry, r.sic):
            industry_counts[industry] = industry_counts.get(industry, 0) + 1

    caps = raw.market_caps
    return UniverseSummaryOut(
        member_count=raw.member_count,
        classified_for_breakdown_count=sum(sector_counts.values()),
        sector_breakdown=_breakdown(sector_counts),
        industry_breakdown=_breakdown(industry_counts),
        market_cap_coverage_count=len(caps),
        median_market_cap=float(statistics.median(caps)) if caps else None,
    )


def compute_universe_summary(universe_id: str) -> Optional[UniverseSummaryOut]:
    """Load summary inputs from the repository and build the response DTO."""
    raw = fetch_universe_summary_inputs(universe_id)
    if raw is None:
        return None
    return build_universe_summary(raw)
