"""SEC reference data and the Alpaca tradability flag (``shunya-timescale sync-reference``).

One-time job, re-runnable for new tickers: ``company_tickers.json`` gives ticker and CIK, the
per-CIK ``submissions`` JSON gives SIC / owner org (``filings`` ignored), and Alpaca
``/v2/assets`` sets ``symbols.is_alpaca_tradable``. Backtests and order cycles read the result
from the DB only (:func:`tradable_symbols`, view ``symbol_reference``).
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
from collections.abc import Callable, Iterable, Mapping, Sequence

from sqlalchemy import Connection, Engine, Text, case, func, literal, or_, select, update
from sqlalchemy.dialects.postgresql import ARRAY, insert

from shunya.db.models import SecCompany as Company, SicCode, Symbol, SymbolClassification

from .alpaca_fetch import NY, SIP_HISTORY_START, raw_us_equity_assets
from .alpaca_ingest import add_inactive_assets, alpaca_inactive_assets

COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
# SEC fair-access limit is 10 requests/second.
SEC_MIN_INTERVAL_S = 0.11


@dataclass(frozen=True)
class SecTicker:
    """One ``company_tickers.json`` entry, ticker normalized to Alpaca form."""

    ticker: str
    cik: str
    title: str


@dataclass(frozen=True)
class SecCompany:
    """Profile fields from a ``submissions`` document (``filings`` ignored)."""

    cik: str
    name: str | None
    entity_type: str | None
    sic: str | None
    sic_description: str | None
    owner_org: str | None
    category: str | None
    fiscal_year_end: str | None
    state_of_incorporation: str | None
    ein: str | None
    exchanges: list[str]


def pad_cik(cik: Any) -> str:
    """``1045810`` → ``"0001045810"``."""
    return f"{int(cik):010d}"


def normalize_sec_ticker(ticker: str) -> str:
    """SEC class-share separator ``-`` → Alpaca ``.`` (``BRK-B`` → ``BRK.B``)."""
    return str(ticker).strip().upper().replace("-", ".")


def _blank_to_none(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def parse_company_tickers(doc: Mapping[str, Any]) -> list[SecTicker]:
    """Parse ``{"0": {"cik_str": .., "ticker": .., "title": ..}, ...}``; first entry wins per ticker."""
    out: dict[str, SecTicker] = {}
    for row in doc.values():
        t = normalize_sec_ticker(row["ticker"])
        if t and t not in out:
            out[t] = SecTicker(ticker=t, cik=pad_cik(row["cik_str"]), title=str(row.get("title") or "").strip())
    return list(out.values())


def parse_submissions(doc: Mapping[str, Any]) -> SecCompany:
    """Profile and classification from one ``CIK##########.json`` document."""
    return SecCompany(
        cik=pad_cik(doc["cik"]),
        name=_blank_to_none(doc.get("name")),
        entity_type=_blank_to_none(doc.get("entityType")),
        sic=_blank_to_none(doc.get("sic")),
        sic_description=_blank_to_none(doc.get("sicDescription")),
        owner_org=_blank_to_none(doc.get("ownerOrg")),
        category=_blank_to_none(doc.get("category")),
        fiscal_year_end=_blank_to_none(doc.get("fiscalYearEnd")),
        state_of_incorporation=_blank_to_none(doc.get("stateOfIncorporation")),
        ein=_blank_to_none(doc.get("ein")),
        exchanges=[str(x) for x in (doc.get("exchanges") or []) if x],
    )


def sec_user_agent() -> str:
    """``SHUNYA_SEC_USER_AGENT`` (SEC rejects requests without a contact User-Agent)."""
    ua = (os.environ.get("SHUNYA_SEC_USER_AGENT") or "").strip()
    if not ua:
        raise RuntimeError('set SHUNYA_SEC_USER_AGENT, e.g. "Shunya research you@example.com" (required by SEC)')
    return ua


class SecClient:
    """Throttled JSON GETs against sec.gov."""

    def __init__(self, user_agent: str | None = None, *, min_interval_s: float = SEC_MIN_INTERVAL_S) -> None:
        self._ua = user_agent or sec_user_agent()
        self._min_interval = float(min_interval_s)
        self._last = 0.0

    def get_bytes(self, url: str, *, accept: str = "*/*", timeout: float = 30) -> bytes:
        """GET ``url`` as raw bytes, keeping under SEC's request rate."""
        wait = self._last + self._min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, headers={"User-Agent": self._ua, "Accept": accept})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        finally:
            self._last = time.monotonic()

    def get_json(self, url: str) -> Any:
        """GET ``url`` and decode JSON, keeping under SEC's request rate."""
        return json.loads(self.get_bytes(url, accept="application/json", timeout=30))

    def company_tickers(self) -> list[SecTicker]:
        """Download and parse ``company_tickers.json``."""
        return parse_company_tickers(self.get_json(COMPANY_TICKERS_URL))

    def submissions(self, cik: str) -> SecCompany:
        """Download and parse one company's ``submissions`` document."""
        return parse_submissions(self.get_json(SUBMISSIONS_URL.format(cik=pad_cik(cik))))


def alpaca_tradable_assets(trading_client: Any) -> dict[str, str]:
    """``symbol -> asset id`` for active, tradable US equities."""
    assets = raw_us_equity_assets(trading_client, "active")
    return {str(a["symbol"]).upper(): str(a["id"]) for a in assets if a.get("tradable")}


# --- DB writes -------------------------------------------------------------------------------


def upsert_sec_tickers(conn: Connection, rows: Sequence[SecTicker]) -> int:
    """Upsert companies (CIK + title) and symbols; mark symbols absent from the file as delisted."""
    if not rows:
        return 0
    conn.execute(
        insert(Company).on_conflict_do_nothing(index_elements=[Company.cik]),
        [{"cik": r.cik, "name": r.title or None} for r in rows],
    )
    stmt = insert(Symbol)
    stmt = stmt.on_conflict_do_update(
        index_elements=[Symbol.ticker],
        set_={
            "cik": stmt.excluded.cik,
            "in_sec_tickers": True,
            # A ticker that moved to another registrant takes the new name.
            "name": case(
                (Symbol.cik != stmt.excluded.cik, stmt.excluded.name),
                else_=func.coalesce(Symbol.name, stmt.excluded.name),
            ),
        },
    )
    conn.execute(stmt, [{"ticker": r.ticker, "name": r.title or None, "cik": r.cik, "in_sec_tickers": True} for r in rows])
    # Kept (bars stay joinable), only flagged.
    conn.execute(
        update(Symbol)
        .where(Symbol.in_sec_tickers, Symbol.ticker.not_in([r.ticker for r in rows]))
        .values(in_sec_tickers=False)
    )
    return len(rows)


def ciks_needing_submissions(conn: Connection, *, refresh: bool, limit: int | None = None) -> list[str]:
    """CIKs never fetched (or all with ``refresh``), tradable symbols' CIKs first."""
    stmt = (
        select(Company.cik)
        .outerjoin(Symbol, (Symbol.cik == Company.cik) & Symbol.is_alpaca_tradable)
        .group_by(Company.cik)
        .order_by(func.bool_or(Symbol.id.is_not(None)).desc(), Company.cik)
    )
    if not refresh:
        stmt = stmt.where(Company.fetched_at.is_(None))
    if limit is not None:
        stmt = stmt.limit(int(limit))
    return [str(c) for c in conn.execute(stmt).scalars()]


def upsert_sec_company(conn: Connection, c: SecCompany) -> None:
    """Write ``sic_codes`` (when present) and the ``sec_companies`` profile row."""
    if c.sic:
        sic = insert(SicCode).values(sic=c.sic, description=c.sic_description, owner_org=c.owner_org)
        conn.execute(
            sic.on_conflict_do_update(
                index_elements=[SicCode.sic],
                set_={
                    "description": func.coalesce(sic.excluded.description, SicCode.description),
                    "owner_org": func.coalesce(sic.excluded.owner_org, SicCode.owner_org),
                },
            )
        )
    fields = ("entity_type", "sic", "category", "fiscal_year_end", "state_of_incorporation", "ein", "exchanges")
    stmt = insert(Company).values(
        cik=c.cik, name=c.name, fetched_at=func.now(), **{f: getattr(c, f) for f in fields}
    )
    conn.execute(
        stmt.on_conflict_do_update(
            index_elements=[Company.cik],
            set_={
                "name": func.coalesce(stmt.excluded.name, Company.name),
                **{f: stmt.excluded[f] for f in fields},
                "fetched_at": func.now(),
            },
        )
    )


def apply_alpaca_tradable(conn: Connection, assets: Mapping[str, str]) -> int:
    """Set ``is_alpaca_tradable`` on every ``symbols`` row from the Alpaca asset map; return tradable count."""
    syms = list(assets.keys())
    a = (
        func.unnest(literal(syms, ARRAY(Text)), literal([assets[s] for s in syms], ARRAY(Text)))
        .table_valued("symbol", "asset_id")
        .render_derived(name="a")
    )
    m = select(Symbol.id, a.c.asset_id).outerjoin(a, a.c.symbol == Symbol.ticker).subquery("m")
    conn.execute(
        update(Symbol)
        .where(Symbol.id == m.c.id)
        .values(is_alpaca_tradable=m.c.asset_id.is_not(None), alpaca_asset_id=m.c.asset_id, alpaca_checked_at=func.now())
    )
    return int(conn.execute(select(func.count()).select_from(Symbol).where(Symbol.is_alpaca_tradable)).scalar_one())


def record_classifications(conn: Connection, on: date) -> int:
    """Add a dated row for every symbol whose name or SIC code differs from its latest one; returns how many.

    A symbol's first row applies from :data:`SIP_HISTORY_START`: SEC only publishes the current classification.
    """
    H = SymbolClassification
    last = select(H).distinct(H.symbol_id).order_by(H.symbol_id, H.valid_from.desc()).subquery("last")
    changed = (
        select(
            Symbol.id,
            case((last.c.symbol_id.is_(None), literal(SIP_HISTORY_START)), else_=literal(on)),
            Symbol.name,
            Company.sic,
        )
        .outerjoin(Company, Company.cik == Symbol.cik)
        .outerjoin(last, last.c.symbol_id == Symbol.id)
        .where(
            or_(
                last.c.symbol_id.is_(None),
                Symbol.name.is_distinct_from(last.c.name),
                Company.sic.is_distinct_from(last.c.sic),
            )
        )
    )
    stmt = insert(H).from_select(["symbol_id", "valid_from", "name", "sic"], changed)
    stmt = stmt.on_conflict_do_update(
        index_elements=[H.symbol_id, H.valid_from], set_={"name": stmt.excluded.name, "sic": stmt.excluded.sic}
    )
    return len(conn.execute(stmt.returning(H.symbol_id)).all())


# --- DB reads (the only path backtests / order cycles use) ------------------------------------


def tradable_symbols(conn: Connection, tickers: Iterable[str] | None = None) -> list[str]:
    """Sorted tickers flagged ``is_alpaca_tradable`` (optionally restricted to ``tickers``)."""
    stmt = select(Symbol.ticker).where(Symbol.is_alpaca_tradable).order_by(Symbol.ticker)
    if tickers is not None:
        stmt = stmt.where(Symbol.ticker.in_(sorted({str(t) for t in tickers})))
    return [str(t) for t in conn.execute(stmt).scalars()]


def sync_reference(  # noqa: PLR0913
    engine: Engine,
    *,
    sec: SecClient | None = None,
    trading_client: Any = None,
    skip_submissions: bool = False,
    skip_alpaca: bool = False,
    refresh: bool = False,
    limit: int | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Run the three passes: SEC tickers → Alpaca flag → SEC submissions (missing CIKs only).

    The Alpaca pass runs before submissions so tradable companies are fetched first.
    Each submissions row commits on its own, so an interrupted run resumes where it stopped.
    """
    sec = sec or SecClient()
    stats: dict[str, int] = {}
    with engine.begin() as conn:
        stats["sec_tickers"] = upsert_sec_tickers(conn, sec.company_tickers())
    log(f"sec tickers: {stats['sec_tickers']}")

    if not skip_alpaca:
        if trading_client is None:
            from shunya.integration.alpaca_settings import build_trading_client, load_alpaca_settings_from_env

            trading_client = build_trading_client(load_alpaca_settings_from_env())
        with engine.begin() as conn:
            stats["alpaca_tradable"] = apply_alpaca_tradable(conn, alpaca_tradable_assets(trading_client))
            # After the flag pass, which clears alpaca_asset_id on rows not in the active map.
            stats["alpaca_inactive"] = add_inactive_assets(conn, alpaca_inactive_assets(trading_client))
        log(f"alpaca tradable: {stats['alpaca_tradable']}, inactive added: {stats['alpaca_inactive']}")

    stats["submissions"] = 0
    stats["submissions_failed"] = 0
    if not skip_submissions:
        with engine.begin() as conn:
            ciks = ciks_needing_submissions(conn, refresh=refresh, limit=limit)
        log(f"submissions to fetch: {len(ciks)}")
        for i, cik in enumerate(ciks, 1):
            try:
                company = sec.submissions(cik)
            except Exception as exc:  # noqa: BLE001 — one bad CIK must not stop a 10k-company run
                stats["submissions_failed"] += 1
                log(f"submissions {cik} failed: {exc}")
                continue
            with engine.begin() as conn:
                upsert_sec_company(conn, company)
            stats["submissions"] += 1
            if i % 500 == 0:
                log(f"submissions: {i}/{len(ciks)}")
    with engine.begin() as conn:
        stats["classification_changes"] = record_classifications(conn, datetime.now(NY).date())
    return stats
