"""Fundamental field specs, provider protocols, and panel alignment helpers.

Statement ``fun.*`` columns are sourced from SEC XBRL ``companyfacts`` (see
:mod:`shunya.data.companyfacts_derive` and :class:`~shunya.data.timescale.sec_facts_provider.SecCompanyfactsFundamentalProvider`).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, Optional, Protocol, Sequence, runtime_checkable

import pandas as pd

from ..enums import FundamentalSource
from ..time.types import DateLike




@dataclass(frozen=True)
class FundamentalFieldSpec:
    """Canonical ``fun.*`` column (SEC-mapped or ratio derived from SEC concepts)."""

    attr: str
    column: str
    source: FundamentalSource
    source_label: str


# Canonical fundamental columns for Alpha Studio `fun.*`.
# When adding rows here, update docs/concepts/fundamentals-for-alphas.md and
# ui/src/alphaEditor/alphaDslCatalog.ts so completions stay aligned.
_FUNDAMENTAL_FIELD_SPECS: tuple[FundamentalFieldSpec, ...] = (
    FundamentalFieldSpec("REVENUE", "Revenue", FundamentalSource.INCOME_STATEMENT, "Revenue"),
    FundamentalFieldSpec("NET_INCOME", "Net_Income", FundamentalSource.INCOME_STATEMENT, "Net Income"),
    FundamentalFieldSpec("EPS_DILUTED", "EPS_Diluted", FundamentalSource.INCOME_STATEMENT, "EPS Diluted"),
    FundamentalFieldSpec(
        "OPERATING_CASH_FLOW",
        "Operating_Cash_Flow",
        FundamentalSource.CASH_FLOW_STATEMENT,
        "Operating Cash Flow",
    ),
    FundamentalFieldSpec(
        "FREE_CASH_FLOW",
        "Free_Cash_Flow",
        FundamentalSource.CASH_FLOW_STATEMENT,
        "Free Cash Flow",
    ),
    FundamentalFieldSpec("TOTAL_ASSETS", "Total_Assets", FundamentalSource.BALANCE_SHEET_STATEMENT, "Total Assets"),
    FundamentalFieldSpec("TOTAL_EQUITY", "Total_Equity", FundamentalSource.BALANCE_SHEET_STATEMENT, "Total Equity"),
    FundamentalFieldSpec("TOTAL_DEBT", "Total_Debt", FundamentalSource.BALANCE_SHEET_STATEMENT, "Total Debt"),
    FundamentalFieldSpec("CURRENT_RATIO", "Current_Ratio", FundamentalSource.LIQUIDITY_RATIOS, "Current Ratio"),
    FundamentalFieldSpec("GROSS_MARGIN", "Gross_Margin", FundamentalSource.PROFITABILITY_RATIOS, "Gross Margin"),
    FundamentalFieldSpec(
        "OPERATING_MARGIN",
        "Operating_Margin",
        FundamentalSource.PROFITABILITY_RATIOS,
        "Operating Margin",
    ),
    FundamentalFieldSpec(
        "RETURN_ON_ASSETS",
        "Return_On_Assets",
        FundamentalSource.PROFITABILITY_RATIOS,
        "Return on Assets",
    ),
    FundamentalFieldSpec(
        "RETURN_ON_EQUITY",
        "Return_On_Equity",
        FundamentalSource.PROFITABILITY_RATIOS,
        "Return on Equity",
    ),
    FundamentalFieldSpec(
        "DEBT_TO_EQUITY",
        "Debt_To_Equity",
        FundamentalSource.SOLVENCY_RATIOS,
        "Debt-to-Equity Ratio",
    ),
    FundamentalFieldSpec(
        "FREE_CASH_FLOW_YIELD",
        "Free_Cash_Flow_Yield",
        FundamentalSource.SOLVENCY_RATIOS,
        "Free Cash Flow Yield",
    ),
    FundamentalFieldSpec(
        "PRICE_TO_EARNINGS",
        "Price_To_Earnings",
        FundamentalSource.VALUATION_RATIOS,
        "Price-to-Earnings",
    ),
    FundamentalFieldSpec(
        "SHARES_OUTSTANDING",
        "Shares_Outstanding",
        FundamentalSource.BALANCE_SHEET_STATEMENT,
        "Shares Outstanding",
    ),
)

FUND = SimpleNamespace(**{spec.attr: spec.column for spec in _FUNDAMENTAL_FIELD_SPECS})
FUNDAMENTAL_FIELDS: tuple[str, ...] = tuple(spec.column for spec in _FUNDAMENTAL_FIELD_SPECS)
FUNDAMENTAL_FIELD_MAP: Dict[str, FundamentalFieldSpec] = {
    spec.column: spec for spec in _FUNDAMENTAL_FIELD_SPECS
}

@functools.lru_cache
def _fundamental_feature_alias_to_canonical() -> dict[str, str]:
    """
    Map alternate spellings (camelCase, lower_snake, UPPER_SNAKE) to canonical column names.

    Canonical names stay ``Pascal_Case_With_Underscores`` as stored on panels and in
    :data:`FUNDAMENTAL_FIELDS`.
    """
    out: dict[str, str] = {}
    for canonical in FUNDAMENTAL_FIELDS:
        parts = canonical.split("_")
        camel = parts[0].lower() + "".join(p.title() for p in parts[1:])
        snake_lo = "_".join(p.lower() for p in parts)
        upper_snake = "_".join(p.upper() for p in parts)
        for alias in (camel, snake_lo, upper_snake):
            if alias == canonical:
                continue
            prev = out.get(alias)
            if prev is not None and prev != canonical:
                raise RuntimeError(
                    f"Fundamental alias collision: {alias!r} maps to both {prev!r} and {canonical!r}"
                )
            out[alias] = canonical
    return out


def resolve_fundamental_feature_alias(name: str) -> str:
    """
    If ``name`` is a known fundamental (or alias), return the canonical column name; else
    return ``name`` unchanged (for custom non-fundamental feature keys).
    """
    raw = str(name).strip()
    if raw in FUNDAMENTAL_FIELD_MAP:
        return raw
    return _fundamental_feature_alias_to_canonical().get(raw, raw)


def default_fundamental_fields() -> tuple[str, ...]:
    """Curated first-pass field set exposed by default."""
    return FUNDAMENTAL_FIELDS


def validate_fundamental_fields(fields: Optional[Sequence[str]]) -> tuple[FundamentalFieldSpec, ...]:
    """Resolve requested field names into field specifications."""
    if fields is None:
        return _FUNDAMENTAL_FIELD_SPECS
    resolved: list[FundamentalFieldSpec] = []
    missing: list[str] = []
    for field in fields:
        key = resolve_fundamental_feature_alias(str(field))
        spec = FUNDAMENTAL_FIELD_MAP.get(key)
        if spec is None:
            missing.append(str(field))
        else:
            resolved.append(spec)
    if missing:
        raise KeyError(f"Unknown fundamental fields: {missing}")
    return tuple(resolved)


@runtime_checkable
class FundamentalDataProvider(Protocol):
    """
    Fetch point-in-time fundamentals for one or more equities.

    Implementations return a dataframe indexed by ``('Ticker', 'Date')`` where ``Date`` is
    the visibility date (first session after SEC ``filed`` for companyfacts) and columns are
    normalized field names from :data:`FUNDAMENTAL_FIELDS`.
    """

    def fetch(
        self,
        ticker_list: Sequence[str],
        start: DateLike,
        end: DateLike,
        *,
        fields: Optional[Sequence[str]] = None,
        quarterly: bool = True,
    ) -> pd.DataFrame:
        """Implementations return a ``('Ticker', 'Date')`` visibility-dated fundamentals frame."""
        ...


def align_fundamental_panel_to_panel_index(
    periodic: pd.DataFrame,
    panel_index: pd.Index | pd.MultiIndex,
) -> pd.DataFrame:
    """
    Forward-fill visibility-dated fundamentals onto an existing panel index.

    The returned frame uses the same index ordering as ``panel_index`` and keeps the source
    columns unchanged.
    """
    if isinstance(panel_index, pd.MultiIndex):
        if tuple(panel_index.names) != ("Ticker", "Date"):
            raise ValueError(
                f"Expected panel index names ('Ticker', 'Date'), got {tuple(panel_index.names)!r}"
            )
        columns = list(periodic.columns)
        if not columns:
            return pd.DataFrame(index=panel_index)
        frames: list[pd.DataFrame] = []
        tickers = panel_index.get_level_values("Ticker").unique().tolist()
        for ticker in tickers:
            target = pd.DatetimeIndex(
                panel_index[panel_index.get_level_values("Ticker") == ticker].get_level_values("Date"),
                name="Date",
            )
            if isinstance(periodic.index, pd.MultiIndex) and ticker in periodic.index.get_level_values("Ticker"):
                source = periodic.xs(ticker, level="Ticker").sort_index()
            else:
                source = pd.DataFrame(index=pd.DatetimeIndex([], name="Date"), columns=columns, dtype=float)
            aligned = source.reindex(source.index.union(target)).sort_index().ffill().reindex(target)
            frames.append(aligned)
        out = pd.concat(frames, keys=tickers, names=["Ticker", "Date"])
        return out.reindex(panel_index)

    if isinstance(periodic.index, pd.MultiIndex):
        tickers = periodic.index.get_level_values("Ticker").unique().tolist()
        if len(tickers) > 1:
            raise ValueError("Single-index panel cannot align multiple ticker fundamentals")
        periodic = periodic.xs(tickers[0], level="Ticker")
    target = pd.DatetimeIndex(panel_index, name=getattr(panel_index, "name", "Date"))
    return periodic.reindex(periodic.index.union(target)).sort_index().ffill().reindex(target)


def default_fundamental_data_provider():
    """SEC companyfacts provider when ``DATABASE_URL`` is set; otherwise raise."""
    from .timescale.dbutil import get_database_url
    from .timescale.sec_facts_provider import SecCompanyfactsFundamentalProvider

    try:
        get_database_url()
    except ValueError as exc:
        raise RuntimeError(
            "attach_fundamentals requires DATABASE_URL / SHUNYA_DATABASE_URL and "
            "sec_facts populated via shunya-timescale ingest-companyfacts"
        ) from exc
    return SecCompanyfactsFundamentalProvider()


__all__ = [
    "FUND",
    "FUNDAMENTAL_FIELDS",
    "FUNDAMENTAL_FIELD_MAP",
    "FundamentalDataProvider",
    "FundamentalFieldSpec",
    "align_fundamental_panel_to_panel_index",
    "default_fundamental_data_provider",
    "default_fundamental_fields",
    "validate_fundamental_fields",
]
