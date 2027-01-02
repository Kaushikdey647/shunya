"""Books, sleeves and strategy versions aggregate."""

from __future__ import annotations

from typing import Any, cast
from collections.abc import Mapping, Sequence

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert

from shunya.db.models import LiveBook, LiveSleeve, LiveStrategyVersion as V
from shunya.enums import BookStatus, SleeveStatus

from .base import LiveStoreBase
from .types import Book, Sleeve, VersionMeta, as_uuid, book_from_row, version_from_row

_SLEEVE_SELECT = select(
    LiveSleeve.id,
    LiveSleeve.book_id,
    LiveSleeve.weight,
    LiveSleeve.status,
    LiveSleeve.ramp_days,
    LiveSleeve.runs_completed,
    V.id.label("v_id"),
    V.name.label("v_name"),
    V.alpha_source,
    V.finstrat_config,
    V.constraints,
    V.tickers,
    V.lookback_days,
).join(V, V.id == LiveSleeve.version_id)


class BooksStoreMixin(LiveStoreBase):
    """Strategy versions, books and sleeves."""

    def create_version(  # noqa: PLR0913
        self,
        *,
        name: str,
        alpha_source: str,
        finstrat_config: Mapping[str, Any],
        tickers: Sequence[str],
        lookback_days: int,
        constraints: Mapping[str, Any] | None = None,
    ) -> str:
        """Insert a frozen strategy snapshot; return its id."""
        stmt = insert(V).values(
            name=name,
            alpha_source=alpha_source,
            finstrat_config=dict(finstrat_config),
            constraints=dict(constraints or {}),
            tickers=list(tickers),
            lookback_days=lookback_days,
        )
        return str(self._execute(stmt.returning(V.id))[0]["id"])

    def list_versions(self) -> list[VersionMeta]:
        """Version metadata (no source) newest first."""
        stmt = select(
            V.id,
            V.name,
            V.finstrat_config,
            V.constraints,
            func.cardinality(V.tickers).label("n_tickers"),
            V.lookback_days,
            V.created_at,
        ).order_by(V.created_at.desc())
        return cast(list[VersionMeta], [dict(r, id=str(r["id"])) for r in self._execute(stmt)])

    def create_book(
        self, *, name: str, capital_fraction: float, risk_config: Mapping[str, Any], status: BookStatus = BookStatus.ACTIVE
    ) -> str:
        """Insert a book; return its id."""
        stmt = insert(LiveBook).values(
            name=name, capital_fraction=capital_fraction, risk_config=dict(risk_config), status=status
        )
        return str(self._execute(stmt.returning(LiveBook.id))[0]["id"])

    def update_book(self, book_id: str, **fields: Any) -> None:
        """Patch ``status``, ``capital_fraction``, ``risk_config``, ``name``."""
        allowed = {"status", "capital_fraction", "risk_config", "name"}
        values = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if values:
            self._execute(
                update(LiveBook).where(LiveBook.id == as_uuid(book_id)).values(**values, updated_at=func.now())
            )

    def update_book_equity(self, book_id: str, *, equity: float, hwm: float) -> None:
        """Store latest equity and high-water mark."""
        self._execute(
            update(LiveBook)
            .where(LiveBook.id == as_uuid(book_id))
            .values(last_equity=equity, hwm_equity=hwm, updated_at=func.now())
        )

    def list_books(self, *, active_only: bool = False) -> list[Book]:
        """All books (or only active)."""
        stmt = select(LiveBook.__table__).order_by(LiveBook.created_at)
        if active_only:
            stmt = stmt.where(LiveBook.status == BookStatus.ACTIVE)
        return [book_from_row(r) for r in self._execute(stmt)]

    def get_book(self, book_id: str) -> Book | None:
        """One book or ``None``."""
        r = self._first(select(LiveBook.__table__).where(LiveBook.id == as_uuid(book_id)))
        return book_from_row(r) if r else None

    def create_sleeve(self, *, book_id: str, version_id: str, weight: float, ramp_days: int = 1) -> str:
        """Attach a strategy version to a book; return sleeve id."""
        stmt = insert(LiveSleeve).values(
            book_id=as_uuid(book_id), version_id=as_uuid(version_id), weight=weight, ramp_days=ramp_days
        )
        return str(self._execute(stmt.returning(LiveSleeve.id))[0]["id"])

    def update_sleeve(self, sleeve_id: str, **fields: Any) -> None:
        """Patch ``weight``, ``status``, ``ramp_days``."""
        allowed = {"weight", "status", "ramp_days"}
        values = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if values:
            self._execute(
                update(LiveSleeve).where(LiveSleeve.id == as_uuid(sleeve_id)).values(**values, updated_at=func.now())
            )

    def increment_sleeve_runs(self, sleeve_ids: Sequence[str]) -> None:
        """Bump ramp counters after a submitted run."""
        if not sleeve_ids:
            return
        self._execute(
            update(LiveSleeve)
            .where(LiveSleeve.id.in_([as_uuid(s) for s in sleeve_ids]))
            .values(runs_completed=LiveSleeve.runs_completed + 1)
        )

    def list_sleeves(self, book_id: str) -> list[Sleeve]:
        """Sleeves of a book (excluding retired)."""
        stmt = _SLEEVE_SELECT.where(
            LiveSleeve.book_id == as_uuid(book_id), LiveSleeve.status != SleeveStatus.RETIRED
        ).order_by(LiveSleeve.created_at)
        return [
            Sleeve(
                id=str(r["id"]),
                book_id=str(r["book_id"]),
                version=version_from_row(r),
                weight=float(r["weight"]),
                status=r["status"],
                ramp_days=int(r["ramp_days"]),
                runs_completed=int(r["runs_completed"]),
            )
            for r in self._execute(stmt)
        ]
