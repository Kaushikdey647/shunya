"""``symbols`` upsert helper shared by the ingest and sync CLIs."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

_NAME_MAX = 2048


def ensure_symbols(
    cur: Any,
    tickers: Sequence[str],
    *,
    display_names: Mapping[str, str | None] | None = None,
) -> dict[str, int]:
    """Upsert tickers into ``symbols``; return mapping ``ticker -> symbol_id``.

    When ``display_names`` is set, non-empty values update ``symbols.name`` on insert/conflict.
    """
    out: dict[str, int] = {}
    dn = display_names or {}
    for t in tickers:
        tick = str(t)
        raw_nm = dn.get(tick)
        nm: str | None = None
        if raw_nm is not None:
            s = str(raw_nm).strip()
            if s:
                nm = s[:_NAME_MAX]
        if nm:
            cur.execute(
                """
                INSERT INTO symbols (ticker, name) VALUES (%s, %s)
                ON CONFLICT (ticker) DO UPDATE SET
                    ticker = EXCLUDED.ticker,
                    name = COALESCE(NULLIF(EXCLUDED.name, ''), symbols.name)
                RETURNING id
                """,
                (tick, nm),
            )
        else:
            cur.execute(
                """
                INSERT INTO symbols (ticker) VALUES (%s)
                ON CONFLICT (ticker) DO UPDATE SET ticker = EXCLUDED.ticker
                RETURNING id
                """,
                (tick,),
            )
        row = cur.fetchone()
        if row is None:
            cur.execute("SELECT id FROM symbols WHERE ticker = %s", (tick,))
            row = cur.fetchone()
        out[tick] = int(row[0])
    return out
