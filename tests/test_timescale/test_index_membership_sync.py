"""PyTickerSymbols → Alpaca index member symbols."""

from __future__ import annotations

import pytest

from shunya.data.timescale import index_membership_sync as ims


@pytest.mark.parametrize(
    ("stock", "expected"),
    [
        # Listings mix preferreds and retired tickers in front of the primary one.
        ({"symbol": "GS", "symbols": [{"yahoo": "GS-PK", "currency": "USD"}]}, "GS"),
        ({"symbol": "BALL", "symbols": [{"yahoo": "BLL", "currency": "USD"}]}, "BALL"),
        ({"symbol": "BRK-B"}, "BRK.B"),
        ({"symbol": " bf.b "}, "BF.B"),
        ({"symbol": "", "symbols": [{"yahoo": "X", "currency": "USD"}]}, None),
    ],
)
def test_listing_symbol_is_the_primary_alpaca_symbol(stock: dict, expected: str | None) -> None:
    assert ims.listing_symbol(stock) == expected


def test_packaged_index_lists_have_no_vendor_symbols() -> None:
    tickers, membership, _ = ims.load_py_ticker_index_union()
    assert {"BRK.B", "GS", "GOOG", "GOOGL"} <= {t for t in tickers if "SP100" in membership[t]}
    assert not [t for t in tickers if "-" in t or t in {"ASMLF", "ARM.L", "BLL", "WLTW"}]
