"""Timescale ``sec_facts`` → periodic ``fun.*`` panel (filed / next-session visibility)."""

from __future__ import annotations

from datetime import date
from typing import Optional, Sequence

import pandas as pd

from ..companyfacts_derive import (
    INSTANT_FIELDS,
    SEC_FIELD_CONCEPTS,
    YTD_DIFFERENCE_FIELDS,
    RawFact,
    build_periodic_panel,
    derive_ratio_columns,
)
from ..fundamentals import validate_fundamental_fields
from ..timeframes import BarSpec, default_bar_spec
from .dbutil import get_database_url

# Intermediate columns needed to derive ratios / FCF but not always in FUNDAMENTAL_FIELDS.
_HELPER_FIELDS: tuple[str, ...] = (
    "Gross_Profit",
    "Operating_Income",
    "Assets_Current",
    "Liabilities_Current",
    "Long_Term_Debt",
    "Short_Term_Debt",
    "Capex",
)


def _load_raw_facts(
    cur: object,
    *,
    tickers: Sequence[str],
) -> dict[str, list[RawFact]]:
    """Load allow-listed concepts for tickers that have a CIK."""
    concepts = sorted({c for chain in SEC_FIELD_CONCEPTS.values() for _, c in chain})
    sql = """
    SELECT s.ticker, f.taxonomy, f.concept, f.unit, f.period_start, f.period_end, f.val, f.filed
    FROM sec_facts f
    JOIN symbols s ON s.cik = f.cik
    WHERE s.ticker = ANY(%s)
      AND f.concept = ANY(%s)
    """
    cur.execute(sql, (list(str(t) for t in tickers), concepts))
    out: dict[str, list[RawFact]] = {str(t): [] for t in tickers}
    for ticker, taxonomy, concept, unit, pstart, pend, val, filed in cur.fetchall():
        t = str(ticker)
        if t not in out:
            out[t] = []
        ps = pstart if isinstance(pstart, date) else (date.fromisoformat(str(pstart)) if pstart else None)
        pe = pend if isinstance(pend, date) else date.fromisoformat(str(pend)[:10])
        fd = filed if isinstance(filed, date) else date.fromisoformat(str(filed)[:10])
        out[t].append(
            RawFact(
                ticker=t,
                taxonomy=str(taxonomy),
                concept=str(concept),
                unit=str(unit),
                period_start=ps,
                period_end=pe,
                val=float(val),
                filed=fd,
            )
        )
    return out


class SecCompanyfactsFundamentalProvider:
    """
    Point-in-time fundamentals from ``sec_facts``.

    Index ``Date`` is the first session after ``filed`` (not fiscal period end). Use with
    :func:`~shunya.data.fundamentals.align_fundamental_panel_to_panel_index` to ffill onto bars.
    """

    def __init__(self, *, dsn: Optional[str] = None) -> None:
        self._dsn = dsn or get_database_url()

    def fetch(
        self,
        ticker_list: Sequence[str],
        start: str | pd.Timestamp,
        end: str | pd.Timestamp,
        *,
        fields: Optional[Sequence[str]] = None,
        quarterly: bool = True,
        bar_spec: Optional[BarSpec] = None,
    ) -> pd.DataFrame:
        """Load, derive quarters, and return a visibility-dated fundamental panel."""
        _ = quarterly  # annual attach uses same filed visibility; FY rows feed Q4 derivation
        _ = bar_spec if bar_spec is not None else default_bar_spec()
        specs = validate_fundamental_fields(fields)
        want = [s.column for s in specs]
        if not ticker_list:
            idx = pd.MultiIndex.from_arrays(
                [pd.Index([], dtype=object), pd.DatetimeIndex([], name="Date")],
                names=["Ticker", "Date"],
            )
            return pd.DataFrame(index=idx, columns=want, dtype=float)

        try:
            import psycopg
        except ModuleNotFoundError as exc:
            raise ImportError(
                "Install the timescale extra: pip install 'shunya-py[timescale]'"
            ) from exc

        # Pull helpers needed for ratios even if not requested.
        derive_fields = list(dict.fromkeys([*want, *_HELPER_FIELDS, *INSTANT_FIELDS, *YTD_DIFFERENCE_FIELDS]))
        # Only keep fields we know how to source from SEC concepts or derive
        derive_fields = [
            f
            for f in derive_fields
            if f in SEC_FIELD_CONCEPTS or f in want
        ]

        with psycopg.connect(self._dsn) as conn:
            with conn.cursor() as cur:
                by_ticker = _load_raw_facts(cur, tickers=ticker_list)

        panel = build_periodic_panel(by_ticker, [f for f in derive_fields if f in SEC_FIELD_CONCEPTS])
        panel = derive_ratio_columns(panel)

        # Restrict to requested columns; create missing as NaN
        for col in want:
            if col not in panel.columns:
                panel[col] = float("nan")
        panel = panel.loc[:, want]

        # Optional window trim on visibility date (keep history before start for ffill)
        start_ts = pd.Timestamp(start).normalize()
        end_ts = pd.Timestamp(end).normalize()
        if len(panel.index):
            dates = pd.DatetimeIndex(panel.index.get_level_values("Date"))
            # Keep rows at or before end; keep pre-start for ffill continuity
            mask = dates <= end_ts
            panel = panel.loc[mask]
            _ = start_ts  # retained intentionally for callers that reindex

        return panel.sort_index()


_MARKET_CAP_SQL = """
SELECT s.ticker, sh.val * b.close
FROM symbols s
JOIN LATERAL (
    SELECT f.val FROM sec_facts f
    WHERE f.cik = s.cik AND f.taxonomy = 'dei' AND f.concept = 'EntityCommonStockSharesOutstanding'
    ORDER BY f.filed DESC, f.period_end DESC
    LIMIT 1
) sh ON true
JOIN LATERAL (
    SELECT b.close FROM alpaca_bars_daily b
    WHERE b.symbol_id = s.id AND b.feed = %s
    ORDER BY b.session_date DESC
    LIMIT 1
) b ON true
WHERE s.ticker = ANY(%s) AND sh.val > 0 AND b.close > 0
"""


def latest_market_caps(cur: object, tickers: Sequence[str], *, feed: str) -> dict[str, float]:
    """``ticker -> latest SEC shares outstanding × latest raw close``; tickers without either are omitted.

    Raw (unadjusted) close matches the reported share count, except across a split between the
    last filing and the last bar.
    """
    cur.execute(_MARKET_CAP_SQL, (feed, [str(t) for t in tickers]))
    return {str(t): float(v) for t, v in cur.fetchall()}


__all__ = ["SecCompanyfactsFundamentalProvider", "latest_market_caps"]
