"""``PostgresLiveStore`` statements compiled against a fake connection (no database)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from uuid import UUID

import pytest

from shunya.enums import RunStatus
from shunya.live import store as store_mod
from tests.sa_fake import FakeConnection

BOOK = "00000000-0000-0000-0000-0000000000b1"
RUN = "00000000-0000-0000-0000-0000000000a1"


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> FakeConnection:
    fake = FakeConnection(
        {
            "INSERT INTO live_runs": [{"id": UUID(RUN)}],
            "FROM live_books": [
                {"id": UUID(BOOK), "name": "b", "status": "active", "capital_fraction": 0.5,
                 "risk_config": None, "hwm_equity": None, "last_equity": 100.0}
            ],
        }
    )

    @contextmanager
    def _connect(url: str | None = None):
        yield fake

    monkeypatch.setattr(store_mod.base, "connect", _connect)
    monkeypatch.setattr(store_mod.ledger, "connect", _connect)
    return fake


def test_claim_run_reclaims_failed_or_stale_rows(conn: FakeConnection) -> None:
    s = store_mod.PostgresLiveStore("postgresql://unused")
    assert s.claim_run(book_id=BOOK, session_date=date(2024, 1, 2), signal_date=date(2024, 1, 1)) == RUN
    (_, sql, params), = conn.calls("INSERT INTO live_runs")
    assert "ON CONFLICT (book_id, session_date, mode) DO UPDATE" in sql
    assert "live_runs.detail || jsonb_build_object" in sql and "RETURNING live_runs.id" in sql
    assert params["book_id"] == UUID(BOOK) and params["detail"] == {"attempts": 1}


def test_update_run_merges_detail_and_keeps_error_when_none(conn: FakeConnection) -> None:
    store_mod.PostgresLiveStore("postgresql://unused").update_run(RUN, status=RunStatus.SUBMITTED, detail={"n": 2})
    (_, sql, params), = conn.calls("UPDATE live_runs")
    assert "detail=(live_runs.detail || " in sql and "error=" not in sql
    assert {"n": 2} in params.values() and params["id_1"] == UUID(RUN)


def test_book_rows_map_to_dataclass(conn: FakeConnection) -> None:
    (book,) = store_mod.PostgresLiveStore("postgresql://unused").list_books(active_only=True)
    assert book.id == BOOK and book.risk_config == {} and book.last_equity == 100.0
    (_, sql, _), = conn.calls("SELECT live_books.id")
    assert "WHERE live_books.status = " in sql
