"""PyTickerSymbols → ``symbol_index_membership`` (and ``symbols`` names) without OHLCV."""

from __future__ import annotations

import logging
from typing import Any
from collections.abc import Sequence

from sqlalchemy import Engine, delete, select
from sqlalchemy.dialects.postgresql import insert

from shunya.data.timescale.ingest_lib import ensure_symbols
from shunya.db.models import ApiUniverse, ApiUniverseMember, Symbol, SymbolIndexMembership as M

_log = logging.getLogger(__name__)

# US indexes only (Alpaca bars). ``display_name`` must match
# ``pytickersymbols.PyTickerSymbols.get_stocks_by_index`` exactly.
INDEX_SOURCE_TO_CODE = (
    ("DOW JONES", "DOWJONES"),
    ("NASDAQ 100", "NASDAQ100"),
    ("S&P 100", "SP100"),
    ("S&P 500", "SP500"),
    ("S&P 600", "SP600"),
)


def listing_symbol(stock: dict[str, Any]) -> str | None:
    """Primary symbol of a PyTickerSymbols entry in Alpaca form (``BRK-B`` → ``BRK.B``).

    The entry's ``symbols[]`` listings are ignored: they mix in preferreds, foreign lines and
    retired tickers (``GS-PK``, ``ASMLF``, ``BLL``).
    """
    sym = stock.get("symbol")
    if not isinstance(sym, str) or not sym.strip():
        return None
    return sym.strip().upper().replace("-", ".")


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
            u = listing_symbol(st)
            if not u:
                continue
            membership.setdefault(u, set()).add(code)
            nm = st.get("name")
            if isinstance(nm, str) and nm.strip():
                display_names[u] = nm.strip()[:2048]
            if u not in seen_upper:
                seen_upper.add(u)
                out.append(u)
    out.sort()
    return out, membership, display_names


def sync_symbol_index_memberships(
    engine: Engine,
    tickers: Sequence[str],
    membership_sets: dict[str, set[str]],
    ticker_display_names: dict[str, str],
) -> None:
    """``ensure_symbols`` + replace all ``symbol_index_membership`` rows of the indexes in ``membership_sets``.

    Also adds the SP100 index members to the seeded ``SP100`` saved universe. Existing members stay, except
    symbols Alpaca does not know (no asset id, no bars) that are no longer in the index.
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
            delete(M).where(M.index_code.in_(sorted(set().union(*membership_sets.values()))))
        )
        rows = [
            {"symbol_id": tmap[str(t)], "index_code": code}
            for t in tickers_list
            for code in sorted(membership_sets.get(str(t).upper(), set()))
        ]
        if rows:
            conn.execute(insert(M).on_conflict_do_nothing(index_elements=[M.symbol_id, M.index_code]), rows)
        in_sp100 = select(M.symbol_id).where(M.index_code == "SP100")
        conn.execute(
            delete(ApiUniverseMember).where(
                ApiUniverseMember.universe_id.in_(select(ApiUniverse.id).where(ApiUniverse.name == "SP100")),
                ApiUniverseMember.symbol_id.in_(
                    select(Symbol.id).where(Symbol.alpaca_asset_id.is_(None), Symbol.has_alpaca_data.is_(False))
                ),
                ApiUniverseMember.symbol_id.not_in(in_sp100),
            )
        )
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
    _log.info("Synced symbol_index_membership for %d tickers", len(tickers_list))
