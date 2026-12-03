"""Ingest SEC XBRL companyfacts into ``sec_facts`` (``shunya-timescale ingest-companyfacts``).

Source shape: ``facts.{us-gaap|dei}.{Concept}.units.{USD|shares|…}[]`` with
``start?, end, val, accn, fy, fp, form, filed``. Reuses :class:`SecClient` throttle/UA.
Backtests and live read the DB only — this module is for the ingest job.
"""

from __future__ import annotations

import io
import json
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

from .reference_sync import SecClient, pad_cik

COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
COMPANYFACTS_ZIP_URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"

# Curated US-GAAP / dei concepts used to build fun.* (see companyfacts_derive).
SEC_CONCEPT_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("us-gaap", "Revenues"),
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("us-gaap", "SalesRevenueNet"),
        ("us-gaap", "NetIncomeLoss"),
        ("us-gaap", "ProfitLoss"),
        ("us-gaap", "EarningsPerShareDiluted"),
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
        ("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"),
        ("us-gaap", "Assets"),
        ("us-gaap", "AssetsCurrent"),
        ("us-gaap", "LiabilitiesCurrent"),
        ("us-gaap", "StockholdersEquity"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
        ("us-gaap", "LongTermDebt"),
        ("us-gaap", "LongTermDebtNoncurrent"),
        ("us-gaap", "ShortTermBorrowings"),
        ("us-gaap", "LongTermDebtCurrent"),
        ("us-gaap", "GrossProfit"),
        ("us-gaap", "OperatingIncomeLoss"),
        ("dei", "EntityCommonStockSharesOutstanding"),
    }
)

_UPSERT_SQL = """
INSERT INTO sec_facts (
    cik, taxonomy, concept, unit, period_start, period_end, val, fy, fp, form, filed, accn
) VALUES (
    %(cik)s, %(taxonomy)s, %(concept)s, %(unit)s, %(period_start)s, %(period_end)s,
    %(val)s, %(fy)s, %(fp)s, %(form)s, %(filed)s, %(accn)s
)
ON CONFLICT (cik, taxonomy, concept, unit, period_start_key, period_end, accn) DO UPDATE SET
    val = EXCLUDED.val,
    fy = EXCLUDED.fy,
    fp = EXCLUDED.fp,
    form = EXCLUDED.form,
    filed = EXCLUDED.filed,
    ingested_at = now()
"""


@dataclass(frozen=True)
class SecFactRow:
    """One companyfacts unit entry ready for ``sec_facts``."""

    cik: str
    taxonomy: str
    concept: str
    unit: str
    period_start: Optional[date]
    period_end: date
    val: float
    fy: Optional[int]
    fp: Optional[str]
    form: Optional[str]
    filed: date
    accn: str

    def as_params(self) -> dict[str, Any]:
        """Keyword args for the ``sec_facts`` upsert SQL."""
        return {
            "cik": self.cik,
            "taxonomy": self.taxonomy,
            "concept": self.concept,
            "unit": self.unit,
            "period_start": self.period_start,
            "period_end": self.period_end,
            "val": self.val,
            "fy": self.fy,
            "fp": self.fp,
            "form": self.form,
            "filed": self.filed,
            "accn": self.accn,
        }


def _parse_date(value: Any) -> Optional[date]:
    if value is None or value == "":
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    return date.fromisoformat(str(value)[:10])


def parse_companyfacts(
    doc: Mapping[str, Any],
    *,
    allowlist: frozenset[tuple[str, str]] = SEC_CONCEPT_ALLOWLIST,
) -> list[SecFactRow]:
    """Flatten one companyfacts document into ``SecFactRow``s (allow-listed concepts only)."""
    if doc.get("cik") is None or str(doc.get("cik")).strip() == "":
        raise ValueError("companyfacts document missing cik")
    cik = pad_cik(doc["cik"])

    facts = doc.get("facts") or {}
    out: list[SecFactRow] = []
    for taxonomy, concepts in facts.items():
        if not isinstance(concepts, Mapping):
            continue
        tax = str(taxonomy)
        for concept, body in concepts.items():
            if (tax, str(concept)) not in allowlist:
                continue
            units = (body or {}).get("units") or {}
            if not isinstance(units, Mapping):
                continue
            for unit, entries in units.items():
                if not isinstance(entries, Sequence):
                    continue
                for entry in entries:
                    if not isinstance(entry, Mapping):
                        continue
                    end = _parse_date(entry.get("end"))
                    filed = _parse_date(entry.get("filed"))
                    accn = str(entry.get("accn") or "").strip()
                    if end is None or filed is None or not accn:
                        continue
                    try:
                        val = float(entry["val"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    fy_raw = entry.get("fy")
                    try:
                        fy = int(fy_raw) if fy_raw is not None and str(fy_raw).strip() != "" else None
                    except (TypeError, ValueError):
                        fy = None
                    out.append(
                        SecFactRow(
                            cik=cik,
                            taxonomy=tax,
                            concept=str(concept),
                            unit=str(unit),
                            period_start=_parse_date(entry.get("start")),
                            period_end=end,
                            val=val,
                            fy=fy,
                            fp=(str(entry["fp"]).strip() if entry.get("fp") else None) or None,
                            form=(str(entry["form"]).strip() if entry.get("form") else None) or None,
                            filed=filed,
                            accn=accn,
                        )
                    )
    return out


def upsert_sec_facts(cur: Any, rows: Sequence[SecFactRow]) -> int:
    """Upsert fact rows; return count of rows submitted."""
    if not rows:
        return 0
    cur.executemany(_UPSERT_SQL, [r.as_params() for r in rows])
    return len(rows)


def tradable_ciks(cur: Any, *, limit: Optional[int] = None) -> list[str]:
    """Distinct CIKs for Alpaca-tradable symbols that have a CIK."""
    sql = """
        SELECT DISTINCT s.cik
        FROM symbols s
        WHERE s.is_alpaca_tradable AND s.cik IS NOT NULL
        ORDER BY s.cik
    """
    if limit is not None:
        sql += " LIMIT %s"
        cur.execute(sql, (int(limit),))
    else:
        cur.execute(sql)
    return [str(r[0]) for r in cur.fetchall()]


def fetch_companyfacts_doc(sec: SecClient, cik: str) -> Mapping[str, Any]:
    """GET one per-CIK companyfacts JSON document."""
    return sec.get_json(COMPANYFACTS_URL.format(cik=pad_cik(cik)))


def iter_companyfacts_zip(path_or_bytes: Path | bytes | str) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """Yield ``(cik, doc)`` from a local ``companyfacts.zip`` (SEC bulk dump)."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        zf = zipfile.ZipFile(io.BytesIO(path_or_bytes))
    else:
        zf = zipfile.ZipFile(str(path_or_bytes))
    with zf:
        for name in zf.namelist():
            if not name.lower().endswith(".json"):
                continue
            # Files are typically CIK##########.json
            stem = Path(name).stem.upper()
            cik = pad_cik(stem.replace("CIK", "")) if stem.replace("CIK", "").isdigit() else None
            with zf.open(name) as fh:
                doc = json.load(fh)
            if cik is None:
                cik = pad_cik(doc.get("cik"))
            yield cik, doc


def download_companyfacts_zip(sec: SecClient, *, dest: Optional[Path] = None) -> Path:
    """Download the bulk zip (throttled via SecClient); return local path.

    ``needs-paper-verification``: full-universe load against live SEC.
    """
    data = sec.get_bytes(COMPANYFACTS_ZIP_URL, accept="application/zip", timeout=600)
    if dest is None:
        dest = Path(tempfile.gettempdir()) / "companyfacts.zip"
    dest.write_bytes(data)
    return dest


def ingest_companyfacts_for_ciks(
    conn: Any,
    ciks: Sequence[str],
    *,
    sec: Optional[SecClient] = None,
    allowlist: frozenset[tuple[str, str]] = SEC_CONCEPT_ALLOWLIST,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Incremental per-CIK refresh; one commit per CIK so a run can resume."""
    sec = sec or SecClient()
    stats = {"ciks": 0, "rows": 0, "failed": 0}
    for i, cik in enumerate(ciks, 1):
        try:
            doc = fetch_companyfacts_doc(sec, cik)
            rows = parse_companyfacts(doc, allowlist=allowlist)
        except Exception as exc:  # one bad CIK must not stop the batch
            stats["failed"] += 1
            log(f"companyfacts {cik} failed: {exc}")
            continue
        with conn.cursor() as cur:
            n = upsert_sec_facts(cur, rows)
        conn.commit()
        stats["ciks"] += 1
        stats["rows"] += n
        if i % 100 == 0:
            log(f"companyfacts: {i}/{len(ciks)}")
    return stats


def ingest_companyfacts_zip(
    conn: Any,
    zip_path: Path | str,
    *,
    ciks: Optional[Iterable[str]] = None,
    allowlist: frozenset[tuple[str, str]] = SEC_CONCEPT_ALLOWLIST,
    log: Callable[[str], None] = print,
    batch_size: int = 5000,
) -> dict[str, int]:
    """Load from a local bulk zip, optionally restricted to ``ciks``."""
    wanted = {pad_cik(c) for c in ciks} if ciks is not None else None
    stats = {"docs": 0, "rows": 0, "skipped": 0}
    batch: list[SecFactRow] = []
    for cik, doc in iter_companyfacts_zip(zip_path):
        if wanted is not None and pad_cik(cik) not in wanted:
            stats["skipped"] += 1
            continue
        rows = parse_companyfacts(doc, allowlist=allowlist)
        batch.extend(rows)
        stats["docs"] += 1
        if len(batch) >= batch_size:
            with conn.cursor() as cur:
                stats["rows"] += upsert_sec_facts(cur, batch)
            conn.commit()
            batch.clear()
            if stats["docs"] % 500 == 0:
                log(f"companyfacts zip: docs={stats['docs']} rows={stats['rows']}")
    if batch:
        with conn.cursor() as cur:
            stats["rows"] += upsert_sec_facts(cur, batch)
        conn.commit()
    return stats
