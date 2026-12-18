#!/usr/bin/env python3
"""
Exit status for Docker Compose one-shot bootstrap (see docker/compose-bootstrap.sh).

- 0: DB already has SP100-scale daily Alpaca bars — skip ingest.
- 1: Run bootstrap ingest.
- 2: Unexpected error (connection, missing env).

Runs after ``shunya-timescale migrate``, so both tables exist. Criteria: rows in ``alpaca_bars_daily`` for the ``sip`` feed. Requires at least
``SHUNYA_COMPOSE_BOOTSTRAP_MIN_SP100_BARS`` distinct SP100 members with at least one
such bar (default 50).
"""

from __future__ import annotations

import os
import sys

from sqlalchemy import func, select

from shunya.db.engine import connect
from shunya.db.models import AlpacaBarDaily as B, SymbolIndexMembership as M

_DEFAULT_FEED = "sip"
_DEFAULT_MIN_SP100 = 50


def main() -> int:
    try:
        min_sp100 = int(os.environ.get("SHUNYA_COMPOSE_BOOTSTRAP_MIN_SP100_BARS", str(_DEFAULT_MIN_SP100)))
    except ValueError:
        print("compose_bootstrap_probe: SHUNYA_COMPOSE_BOOTSTRAP_MIN_SP100_BARS must be an int", file=sys.stderr)
        return 2

    stmt = (
        select(func.count(M.symbol_id.distinct()))
        .join(B, B.symbol_id == M.symbol_id)
        .where(M.index_code == "SP100", B.feed == _DEFAULT_FEED)
    )
    try:
        with connect() as conn:
            sp100_with_bars = int(conn.execute(stmt).scalar_one())
    except Exception as exc:  # noqa: BLE001
        print(f"compose_bootstrap_probe: error: {exc}", file=sys.stderr)
        return 2

    populated = sp100_with_bars >= min_sp100
    if populated:
        print(
            f"compose_bootstrap_probe: populated "
            f"(SP100 symbols with {_DEFAULT_FEED!r} bars={sp100_with_bars}, "
            f"min_required={min_sp100}) — skip ingest"
        )
        return 0

    print(
        f"compose_bootstrap_probe: not populated "
        f"(SP100_with_bars={sp100_with_bars}, min_required={min_sp100})"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
