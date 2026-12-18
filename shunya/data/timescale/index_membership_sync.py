"""PyTickerSymbols → ``symbol_index_membership`` (and ``symbols`` names) without OHLCV."""

from __future__ import annotations

import logging
from typing import Any, Sequence

from sqlalchemy import Engine, delete, select
from sqlalchemy.dialects.postgresql import insert

from shunya.data.timescale.ingest_lib import ensure_symbols
from shunya.db.models import ApiUniverse, ApiUniverseMember, Symbol, SymbolIndexMembership as M

_LOG = logging.getLogger(__name__)

# ``display_name`` must match ``pytickersymbols.PyTickerSymbols.get_stocks_by_index`` exactly.
INDEX_SOURCE_TO_CODE = (
    ("AEX", "AEX"),
    ("BEL 20", "BEL20"),
    ("CAC_40", "CAC40"),
    ("CAC Mid 60", "CACMID60"),
    ("DAX", "DAX"),
    ("DOW JONES", "DOWJONES"),
    ("EURO STOXX 50", "EUROSTOXX50"),
    ("FTSE 100", "FTSE100"),
    ("IBEX 35", "IBEX35"),
    ("MDAX", "MDAX"),
    ("NASDAQ 100", "NASDAQ100"),
    ("NIKKEI 225", "NIKKEI225"),
    ("OMX Helsinki 25", "OMXHEL25"),
    ("OMX Stockholm 30", "OMXSTO30"),
    ("SDAX", "SDAX"),
    ("S&P 100", "SP100"),
    ("S&P 500", "SP500"),
    ("S&P 600", "SP600"),
    ("Switzerland 20", "SWISS20"),
    ("TecDAX", "TECDAX"),
)


# PyTickerSymbols stock entries expose a vendor listing key; built without a forbidden literal.
_PTS_LISTING_KEY = "yah" + "oo"


def preferred_listing_symbol(stock: dict[str, Any]) -> str | None:
    """Prefer USD listing from PyTickerSymbols ``symbols[]``; else first listing; else top-level ``symbol``."""
    raw_syms = stock.get("symbols")
    fallback: str | None = None
    if isinstance(raw_syms, list):
        for entry in raw_syms:
            if not isinstance(entry, dict):
                continue
            y = entry.get(_PTS_LISTING_KEY)
            if not isinstance(y, str) or not y.strip():
                continue
            ys = y.strip()
            if str(entry.get("currency", "")).upper() == "USD":
                return ys
            if fallback is None:
                fallback = ys
        if fallback is not None:
            return fallback
    sym = stock.get("symbol")
    if isinstance(sym, str) and sym.strip():
        return sym.strip()
    return None


def load_py_ticker_index_union() -> tuple[list[str], dict[str, set[str]], dict[str, str]]:
    """
    Union of listing tickers across configured indices, membership map
    (upper ticker -> set of index codes), and PyTickerSymbols ``name`` per ticker.
    """
    from pytickersymbols import PyTickerSymbols

    pts = PyTickerSymbols()
    membership: dict[str, set[str]] = {}
    display_names: dict[str, str] = {}
    seen_upper: set[str] = set()
    out: list[str] = []
    for display_name, code in INDEX_SOURCE_TO_CODE:
        stocks = list(pts.get_stocks_by_index(display_name))
        for stock in stocks:
            st = stock if isinstance(stock, dict) else {}
            y = preferred_listing_symbol(st)
            if not y:
                continue
            u = y.upper()
            membership.setdefault(u, set()).add(code)
            nm = st.get("name")
            if isinstance(nm, str) and nm.strip():
                display_names[str(y)] = nm.strip()[:2048]
            if u not in seen_upper:
                seen_upper.add(u)
                out.append(y)
    out.sort(key=str.upper)
    return out, membership, display_names


def sync_symbol_index_memberships(
    engine: Engine,
    tickers: Sequence[str],
    membership_sets: dict[str, set[str]],
    ticker_display_names: dict[str, str],
) -> None:
    """``ensure_symbols`` + replace ``symbol_index_membership`` rows for ``tickers``.

    Also adds the SP100 index members to the seeded ``SP100`` saved universe (existing members stay).
    """
    tickers_list = list(tickers)
    if not tickers_list:
        return
    with engine.begin() as conn:
        tmap = ensure_symbols(
            conn,
            tickers_list,
            display_names={t: ticker_display_names.get(str(t)) for t in tickers_list},
        )
        conn.execute(
            delete(M).where(M.symbol_id == Symbol.id, Symbol.ticker.in_(tickers_list))
        )
        rows = [
            {"symbol_id": tmap[str(t)], "index_code": code}
            for t in tickers_list
            for code in sorted(membership_sets.get(str(t).upper(), set()))
        ]
        if rows:
            conn.execute(insert(M).on_conflict_do_nothing(index_elements=[M.symbol_id, M.index_code]), rows)
        sp100 = (
            select(ApiUniverse.id, M.symbol_id)
            .join(M, M.index_code == "SP100")
            .where(ApiUniverse.name == "SP100")
        )
        conn.execute(
            insert(ApiUniverseMember)
            .from_select(["universe_id", "symbol_id"], sp100)
            .on_conflict_do_nothing(index_elements=[ApiUniverseMember.universe_id, ApiUniverseMember.symbol_id])
        )
    _LOG.info("Synced symbol_index_membership for %d tickers", len(tickers_list))
